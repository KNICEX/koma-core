//! Ownership of foreground strokes and protrusions across an oriented divider.
use crate::evidence::bands::{spans, Span, MAX_GUTTER_INK, MIN_RULE_INK, WEAK_EDGE};
use crate::evidence::strips::median;
use ndarray::{Array2, ArrayView1, ArrayView2};

/// Contacts are measured only on the centerline, using the full vertical
/// extent of each connected component. Keep label order for reproducible vetoes.
pub struct Contacts {
    pub bounds: Vec<(usize, usize, usize)>,
    // Inclusive first and last contact columns.
    extent: Option<(usize, usize)>,
    pub height: usize,
}

impl Contacts {
    pub fn measure(labels: ArrayView2<i32>, stats: ArrayView2<i32>) -> Result<Self, &'static str> {
        if labels.is_empty() || stats.ncols() < 4 {
            return Err("invalid component labels or bounds");
        }
        let height = labels.nrows();
        let mut seen = vec![false; stats.nrows()];
        let mut extent = None;
        for (x, &label) in labels.row(height / 2).iter().enumerate() {
            if label == 0 {
                continue;
            }
            *seen
                .get_mut(label as usize)
                .ok_or("missing component bounds")? = true;
            extent.get_or_insert((x, x)).1 = x;
        }
        let mut bounds = Vec::new();
        for (i, _) in seen.iter().enumerate().filter(|&(_, &found)| found) {
            let top = stats[[i, 1]];
            let size = stats[[i, 3]];
            if top < 0 || size <= 0 || top as usize + size as usize > height {
                return Err("invalid component extent");
            }
            let bottom = top as usize + size as usize - 1;
            if top as usize > height / 2 || bottom < height / 2 {
                return Err("component does not touch the centerline");
            }
            bounds.push((i, top as usize, bottom));
        }
        Ok(Self {
            bounds,
            extent,
            height,
        })
    }

    pub fn ownership(
        &self,
        support: ArrayView1<f32>,
        start: usize,
        sx: f64,
        sy: f64,
        span: Span,
    ) -> Result<bool, &'static str> {
        let Some((first, last)) = self.extent else {
            return Ok(false);
        };
        let mid = self.height / 2;
        let mut detour = false;
        for &(_, top, bottom) in &self.bounds {
            let (above, below) = (top == 0, bottom + 1 == self.height);
            if above == below {
                return Err(if above { "bridge" } else { "unowned_ink" });
            }
            let reach = if above { bottom - mid } else { mid - top };
            detour |= reach as f64 > sy.round_ties_even();
        }
        // Even grazing contact needs two supported arms. A detached page
        // title must not be mistaken for an extension of the panel.
        let col = |x| ((start as f64 + x as f64) / sx).round_ties_even() as usize;
        let strong = |x: usize| support[x] >= WEAK_EDGE;
        if !(span.0..col(first).min(support.len())).any(strong)
            || !(col(last).saturating_add(1)..span.1.min(support.len())).any(strong)
        {
            return Err("unanchored_path");
        }
        Ok(detour)
    }
}

pub fn compact(ink: ArrayView2<bool>) -> bool {
    if ink.is_empty() {
        return false;
    }
    let mid = ink.nrows() / 2;
    let row = ink.row(mid);
    let mut hits = (0..ink.ncols()).filter(|&i| row[i]);
    let Some(first) = hits.next() else {
        return false;
    };
    let width = hits.next_back().unwrap_or(first) + 1 - first;
    let rim =
        |y| ink.row(y).iter().filter(|&&v| v).count() as f64 >= MIN_RULE_INK * ink.ncols() as f64;
    (width as f64) < MAX_GUTTER_INK * ink.ncols() as f64
        && (0..mid).any(rim)
        && (mid + 1..ink.nrows()).any(rim)
}

/// Cross detached printing only when a full-height clear column separates
/// all marks from the panel and the baseline belongs to a run of glyphs.
pub fn margin_print(
    image: ArrayView2<u8>,
    mid: usize,
    span: Span,
    depth: usize,
    gap: f64,
    tone: u8,
    tolerance: u8,
) -> bool {
    let (h, w) = image.dim();
    if mid >= h || span.0 >= span.1 {
        return false;
    }
    let printed = |y, x| image[[y, x]].abs_diff(tone) > tolerance;
    let mut hits = (span.0..span.1.min(w)).filter(|&x| printed(mid, x));
    let Some(first) = hits.next() else {
        return false;
    };
    let reverse = first >= depth;
    let last = if reverse {
        w - 1 - first
    } else {
        hits.next_back().unwrap_or(first)
    };
    if last >= depth {
        return false;
    }
    let col = |x| if reverse { w - 1 - x } else { x };
    let Some(stop) = (last + 1..depth.min(w)).rfind(|&x| !(0..h).any(|y| printed(y, col(x))))
    else {
        return false;
    };
    let (mut start, mut end, mut count) = (0, 0, 0);
    for (a, b) in spans(h, |y| (0..stop).any(|x| printed(y, col(x)))) {
        if count == 0 || (a - end) as f64 > gap {
            start = a;
            count = 0;
        }
        end = b;
        count += 1;
        if count >= 3 && start <= mid && mid < end {
            return true;
        }
    }
    false
}

/// Estimate both sides of a stroke from the uninterrupted run normal to the
/// baseline. Do not classify isolated dots or a nearly symmetric crossing.
fn stroke_profiles(tone: &Array2<bool>, weak: &[bool], radius: usize) -> [Vec<usize>; 2] {
    let (depth, width) = (tone.nrows() / 2, tone.ncols());
    let mut profiles = [vec![0; width], vec![0; width]];
    for (a, b) in spans(width, |x| tone[[depth, x]]) {
        if a == 0 || b == width || b - a < radius / 2 || !weak[a..b].contains(&true) {
            continue;
        }
        let lengths = |up: bool| {
            (a..b)
                .map(|x| {
                    (0..=depth)
                        .take_while(|&d| tone[[if up { depth - d } else { depth + d }, x]])
                        .count() as i32
                })
                .collect::<Vec<_>>()
        };
        let up = lengths(true);
        let down = lengths(false);
        let (u, d) = (median(&mut up.clone()), median(&mut down.clone()));
        let (inside, outside) = (u.max(d), u.min(d));
        if inside < 1.75 * radius as f64 || outside < radius as f64 / 2. || outside * 1.4 >= inside
        {
            continue;
        }
        let near = if u > d { down } else { up };
        for (slot, v) in profiles[usize::from(u > d)][a..b].iter_mut().zip(near) {
            *slot = (v as usize).min(depth - 1);
        }
    }
    profiles
}

// Centered flat kernel, with a zero exterior for horizontal closing.
fn filter(row: &[usize], size: usize, dilate: bool) -> Vec<usize> {
    let left = size / 2;
    (0..row.len())
        .map(|i| {
            let end = i + size - left;
            let values = &row[i.saturating_sub(left)..end.min(row.len())];
            if dilate {
                *values.iter().max().unwrap()
            } else if i < left || end > row.len() {
                0
            } else {
                *values.iter().min().unwrap()
            }
        })
        .collect()
}

/// For a binary column closing fills interior holes shorter than the
/// kernel. The anchor for an even kernel is the right middle element.
fn closed_reach(column: impl Iterator<Item = bool>, size: usize) -> usize {
    let values = column.map(usize::from).collect::<Vec<_>>();
    let expanded = filter(&values, size, true);
    (0..values.len())
        .take_while(|&i| {
            let a = i.saturating_sub(size / 2);
            let b = (i + size - size / 2).min(values.len());
            !expanded[a..b].contains(&0)
        })
        .count()
}

fn smooth(tips: &[usize], radius: usize) -> Vec<usize> {
    let half = radius / 2;
    let mut window = vec![0; 2 * half + 1];
    (0..tips.len())
        .map(|i| {
            for (j, cell) in window.iter_mut().enumerate() {
                *cell = tips[(i + j).saturating_sub(half).min(tips.len() - 1)];
            }
            *window.select_nth_unstable(half).1
        })
        .collect()
}

pub struct Protrusion<'a> {
    pub gray: ArrayView2<'a, u8>,
    pub edge: ArrayView1<'a, f32>,
    pub visible: ArrayView2<'a, bool>,
    pub known: Option<ArrayView2<'a, u8>>,
    pub x: usize,
    pub y: usize,
    pub radius: usize,
    pub rim: usize,
}

impl Protrusion<'_> {
    pub fn mask(&self) -> Result<Option<Array2<u8>>, &'static str> {
        let (height, width) = self.visible.dim();
        let (r, depth) = (self.radius, height / 2);
        if r == 0
            || height % 2 == 0
            || depth != r.saturating_mul(4)
            || self.edge.len() != width
            || self.x.saturating_add(width) > self.gray.ncols()
            || self.y < depth
            || self.y.saturating_add(depth) >= self.gray.nrows()
            || self.known.is_some_and(|k| k.dim() != self.gray.dim())
        {
            return Err("invalid protrusion strip");
        }
        let weak = (0..width)
            .map(|i| self.edge[i] < WEAK_EDGE && self.visible[[depth, i]])
            .collect::<Vec<_>>();
        if weak.iter().filter(|&&v| v).count() < 2 * r {
            return Ok(None);
        }
        let mut result = None;
        for light in [true, false] {
            let tone = Array2::from_shape_fn(self.visible.dim(), |(i, j)| {
                let v = self.gray[[self.y - depth + i, self.x + j]];
                self.visible[[i, j]] && if light { v > 210 } else { v < 120 }
            });
            for (side, profile) in stroke_profiles(&tone, &weak, r).iter().enumerate() {
                if profile.iter().filter(|&&v| v > 0).count() < 2 * r {
                    continue;
                }
                let outer = filter(
                    &filter(&filter(profile, r + 1, true), 4 * r + 1, true),
                    4 * r + 1,
                    false,
                );
                for (a, b) in spans(width, |i| outer[i] > 0) {
                    if a == 0 || b == width || weak[a..b].iter().filter(|&&v| v).count() < r {
                        continue;
                    }
                    if self.known.is_some_and(|mask| {
                        (self.x + a..self.x + b).any(|x| mask.column(x).iter().any(|&v| v != 0))
                    }) {
                        continue;
                    }
                    let mut tips = outer[a..b].to_vec();
                    for (i, tip) in tips.iter_mut().enumerate() {
                        let reach = closed_reach(
                            (0..=depth).map(|d| {
                                tone[[if side == 0 { depth - d } else { depth + d }, a + i]]
                            }),
                            r / 2 + 1,
                        );
                        if reach < depth && reach <= *tip + 2 * r {
                            *tip = (*tip).max(reach);
                        }
                    }
                    let tips = smooth(&tips, r);
                    if 2 * tips.iter().max().unwrap() > b - a {
                        continue;
                    }
                    let mask = result.get_or_insert_with(|| Array2::zeros(self.gray.dim()));
                    for (j, tip) in tips.into_iter().enumerate() {
                        let extent = tip.saturating_add(self.rim);
                        let range = if side == 0 {
                            self.y.saturating_sub(extent)..mask.nrows()
                        } else {
                            0..self
                                .y
                                .saturating_add(extent)
                                .saturating_add(1)
                                .min(mask.nrows())
                        };
                        for y in range {
                            mask[[y, self.x + a + j]] = 1;
                        }
                    }
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{s, Array1};

    #[test]
    fn contact_bounds_must_include_the_center_and_stay_inside_the_strip() {
        let labels = Array2::from_elem((9, 6), 1);
        let mut stats = Array2::zeros((2, 5));
        for (top, height) in [(5, 2), (0, 4), (4, 6), (-1, 7)] {
            stats[[1, 1]] = top;
            stats[[1, 3]] = height;
            assert!(Contacts::measure(labels.view(), stats.view()).is_err());
        }
    }

    #[test]
    fn protrusion_stays_with_the_deeper_side_unless_already_owned() {
        let mut gray = Array2::from_elem((81, 120), 170);
        gray.slice_mut(s![34..76, 30..90]).fill(255);
        let edge = Array1::zeros(120);
        let visible = Array2::from_elem((65, 120), true);
        let strip = Protrusion {
            gray: gray.view(),
            edge: edge.view(),
            visible: visible.view(),
            known: None,
            x: 0,
            y: 40,
            radius: 8,
            rim: 2,
        };
        let mask = strip.mask().unwrap().unwrap();
        assert_eq!(mask[[80, 60]], 1);
        assert_eq!(mask[[20, 60]], 0);
        let mut known = Array2::zeros(gray.dim());
        known[[0, 60]] = 1;
        assert!(Protrusion {
            known: Some(known.view()),
            ..strip
        }
        .mask()
        .unwrap()
        .is_none());
    }
}
