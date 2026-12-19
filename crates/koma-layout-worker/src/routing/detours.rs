//! Choose interruptions and anchor pairs before building a path cost field.
use crate::evidence::bands::{
    spans, Span, Support, MIN_BACKGROUND_FRACTION, MIN_FRAME_SUPPORT, MIN_GUTTER_SUPPORT, WEAK_EDGE,
};
use ndarray::{ArrayView1, ArrayView2};

fn clusters(n: usize, pad: usize, blocked: impl Fn(usize) -> bool) -> Vec<Span> {
    let mut groups: Vec<Span> = Vec::new();
    for (lo, hi) in spans(n, blocked) {
        if let Some(last) = groups.last_mut() {
            if lo - last.1 <= pad.saturating_mul(2) {
                last.1 = hi;
                continue;
            }
        }
        groups.push((lo, hi));
    }
    groups
}

#[derive(Debug, PartialEq)]
pub struct Window {
    pub left: usize,
    pub right: usize,
    pub width: usize,
    pub terminal: bool,
}

pub struct Ridge<'a> {
    pub edge: ArrayView1<'a, f32>,
    pub ink: ArrayView1<'a, bool>,
}

impl Ridge<'_> {
    fn paper(&self, i: usize) -> bool {
        !self.ink[i] && self.edge[i] >= MIN_FRAME_SUPPORT as f32
    }

    /// A bridge needs ink inside an interruption and strong anchors on both sides.
    fn bridge(&self, pad: usize, min_ink: usize, reach: usize) -> Option<Span> {
        let n = self.edge.len();
        let mut found = None;
        for (lo, hi) in clusters(n, pad, |i| self.edge[i] < WEAK_EDGE) {
            if lo < pad
                || n - hi < pad
                || hi - lo < pad
                || (lo..hi).filter(|&i| self.ink[i]).count() < min_ink
            {
                continue;
            }
            let strong = |i: usize| self.edge[i] >= MIN_FRAME_SUPPORT as f32;
            if (lo - pad..lo).any(strong) && (hi..hi + pad).any(strong) {
                found.get_or_insert((lo.saturating_sub(reach), hi)).1 =
                    hi.saturating_add(reach).min(n);
            }
        }
        found
    }
}

/// A terminal interruption is optional only on a model ridge. All internal
/// windows must succeed, including the anchors around the last obstruction.
pub fn windows(
    blocked: ArrayView1<bool>,
    pad: usize,
    bounds: (isize, isize),
    ridge: Option<Ridge>,
) -> Result<Option<Vec<Window>>, &'static str> {
    let n = blocked.len();
    if pad == 0
        || ridge
            .as_ref()
            .is_some_and(|r| r.edge.len() != n || r.ink.len() != n)
    {
        return Err("invalid window padding or ridge width");
    }
    let mut result = Vec::new();
    for (mut lo, mut hi) in clusters(n, pad, |i| blocked[i]) {
        let terminal = lo == 0 || hi == n;
        if terminal {
            let Some(r) = &ridge else { return Ok(None) };
            let mut marks = (lo..hi).filter(|&i| r.ink[i]);
            let Some(first) = marks.next() else { continue };
            lo = first;
            hi = marks.next_back().unwrap_or(lo) + 1;
            if lo == 0 || hi == n {
                continue;
            }
        }
        if ridge.is_some() && hi - lo < pad {
            continue;
        }
        let mut left = lo - pad.min(lo.div_ceil(2));
        let mut right = hi - 1 + pad.min((n - hi).div_ceil(2));
        if let Some(r) = &ridge {
            if !terminal {
                let a = (left.saturating_sub(pad)..=left).rfind(|&i| r.paper(i));
                let b = (right..=right.saturating_add(pad).min(n - 1)).find(|&i| r.paper(i));
                if let (Some(a), Some(b)) = (a, b) {
                    left = a;
                    right = b;
                }
                if left == 0
                    || right == n - 1
                    || r.edge[left].min(r.edge[right]) < MIN_FRAME_SUPPORT as f32
                {
                    return Ok(None);
                }
            }
        } else {
            left = left.max(bounds.0.max(0) as usize).min(lo - 1);
            right = right.min(bounds.1.max(0) as usize).max(hi);
        }
        result.push(Window {
            left,
            right,
            width: hi - lo,
            terminal,
        });
    }
    Ok(Some(result))
}

pub struct Interruption {
    pub row: usize,
    pub bridge: Option<(usize, Span)>,
}

/// Use the undilated profile, retaining the first maximum on ties. The raw
/// model ridge and the clearest paper row may have different offsets.
pub fn interruption(
    edge: ArrayView2<f32>,
    visible: ArrayView2<bool>,
    ink: ArrayView2<bool>,
    means: ArrayView1<f32>,
    radius: usize,
    min_ink: usize,
    reach: usize,
) -> Result<Option<Interruption>, &'static str> {
    if edge.dim() != visible.dim()
        || edge.dim() != ink.dim()
        || means.len() != edge.nrows()
        || radius == 0
        || edge.is_empty()
    {
        return Err("invalid interruption strip");
    }
    let pad = radius.saturating_mul(2);
    let n = edge.ncols();
    let row = (0..means.len())
        .reduce(|a, b| if means[b] > means[a] { b } else { a })
        .unwrap();
    if means[row] < MIN_GUTTER_SUPPORT as f32
        || !visible.row(row).iter().all(|&v| v)
        || !spans(n, |i| edge[[row, i]] < WEAK_EDGE).any(|(a, b)| a > 0 && b < n && b - a >= pad)
    {
        return Ok(None);
    }
    let bridge = (0..means.len())
        .filter(|&i| means[i] >= MIN_FRAME_SUPPORT as f32 && visible.row(i).iter().all(|&v| v))
        .map(|i| (i, ink.row(i).iter().filter(|&&v| v).count()))
        .min_by_key(|&(_, count)| count)
        .filter(|&(_, count)| count as f64 <= n as f64 * (1. - MIN_BACKGROUND_FRACTION))
        .and_then(|(i, _)| {
            Ridge {
                edge: edge.row(i),
                ink: ink.row(i),
            }
            .bridge(pad, min_ink, reach)
            .map(|span| (i, span))
        });
    Ok(Some(Interruption { row, bridge }))
}

/// A hidden piece may be discounted only if both local arms are supported.
pub fn visible_support(
    edge: ArrayView1<f32>,
    visible: ArrayView1<bool>,
    free: ArrayView1<bool>,
    radius: usize,
) -> Result<Option<f64>, &'static str> {
    let n = edge.len();
    if visible.len() != n || free.len() != n || radius == 0 {
        return Err("invalid visibility strip");
    }
    let mut support = Support::default();
    let (mut before, mut after) = (0, 0);
    for i in 0..n {
        if visible[i] {
            before += 1;
            if free[i] {
                after += 1;
                support.add(edge[i]);
            }
        }
    }
    if after * 2 < before {
        return Ok(None);
    }
    let Some(value) = support.strength() else {
        return Ok(None);
    };
    for (lo, hi) in spans(n, |i| !free[i]) {
        for arm in [
            lo.saturating_sub(radius)..lo,
            hi..hi.saturating_add(radius).min(n),
        ] {
            if arm.len() < radius
                || !arm.clone().all(|i| visible[i] && free[i])
                || arm.map(|i| f64::from(edge[i])).sum::<f64>()
                    < radius as f64 * f64::from(WEAK_EDGE)
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{s, Array1, Array2};

    #[test]
    fn a_terminal_mask_invalidates_previous_windows() {
        let mut blocked = Array1::from_elem(50, false);
        blocked.slice_mut(s![10..15]).fill(true);
        blocked.slice_mut(s![19..24]).fill(true);
        let windows_for = |b: &Array1<bool>| windows(b.view(), 3, (9, 30), None).unwrap();
        assert_eq!(
            windows_for(&blocked),
            Some(vec![Window {
                left: 9,
                right: 26,
                width: 14,
                terminal: false
            }])
        );
        blocked[49] = true;
        assert!(windows_for(&blocked).is_none());
    }

    #[test]
    fn a_real_ridge_in_one_row_cannot_supply_a_missing_arm_in_another() {
        let mut edge = Array2::<f32>::ones((2, 80));
        edge.slice_mut(s![.., 25..35]).fill(0.);
        edge.slice_mut(s![0, 35..39]).fill(0.4);
        let mut ink = Array2::from_elem(edge.dim(), false);
        ink[[0, 30]] = true;
        ink.slice_mut(s![1, 25..35]).fill(true);
        let visible = Array2::from_elem(edge.dim(), true);
        let means = edge.mean_axis(ndarray::Axis(1)).unwrap();
        let mark = interruption(
            edge.view(),
            visible.view(),
            ink.view(),
            means.view(),
            2,
            1,
            8,
        )
        .unwrap()
        .unwrap();
        assert_eq!(mark.row, 1);
        assert_eq!(mark.bridge, None);
    }
}
