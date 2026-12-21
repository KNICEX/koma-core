//! Row-first traversal. The decoder's depth-first leaf indices are also the
//! indices of the projected panels. Reading order never changes that array.
mod polygons;
#[cfg(test)]
mod tests;
use crate::R;
use serde::Serialize;

/// Zero-based permutations of the original panel array.
#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct ReadingOrder {
    pub rtl: Vec<usize>,
    pub ltr: Vec<usize>,
}

impl ReadingOrder {
    fn one(i: usize) -> Self {
        Self {
            rtl: vec![i],
            ltr: vec![i],
        }
    }

    fn append(&mut self, below: Self) {
        self.rtl.extend(below.rtl);
        self.ltr.extend(below.ltr);
    }

    fn beside(mut left: Self, mut right: Self) -> Self {
        left.ltr.extend(right.ltr);
        right.rtl.extend(left.rtl);
        Self {
            rtl: right.rtl,
            ltr: left.ltr,
        }
    }
}

pub(crate) enum Tree {
    Empty,
    Leaf,
    Rows([f64; 2], Box<[Tree; 2]>),
    Columns(Box<[Tree; 2]>),
}

// A horizontal separator's baseline at the left and right sides of the
// region. Local detours around text do not change the row it belongs to.
struct Band {
    bottom: Option<[f64; 2]>,
    order: ReadingOrder,
}

impl Tree {
    pub(crate) fn reading_order(self) -> ReadingOrder {
        let mut result = ReadingOrder::default();
        for band in self.bands(&mut 0) {
            result.append(band.order);
        }
        result
    }

    fn bands(self, next: &mut usize) -> Vec<Band> {
        match self {
            Self::Empty => vec![],
            Self::Leaf => {
                let order = ReadingOrder::one(*next);
                *next += 1;
                vec![Band {
                    bottom: None,
                    order,
                }]
            }
            Self::Rows(seam, children) => {
                let [above, below] = *children;
                let mut bands = above.bands(next);
                bands.last_mut().unwrap().bottom = Some(seam);
                bands.extend(below.bands(next));
                bands
            }
            columns @ Self::Columns(_) => {
                let mut stacks = vec![];
                columns.collect_columns(next, &mut stacks);
                combine_columns(stacks)
            }
        }
    }

    fn collect_columns(self, next: &mut usize, stacks: &mut Vec<Vec<Band>>) {
        if let Self::Columns(children) = self {
            for child in *children {
                child.collect_columns(next, stacks);
            }
        } else {
            stacks.push(self.bands(next));
        }
    }
}

// Allow one routing radius of localization error on each side of a junction.
const ALIGNMENT: f64 = 2. * R as f64;

// Vertical cuts can be committed in any order. Join aligned neighbors
// before a tall panel hides the grid alongside it.
fn combine_columns(mut stacks: Vec<Vec<Band>>) -> Vec<Band> {
    while stacks.len() > 1 {
        let i = if stacks.len() == 2 {
            0
        } else {
            (0..stacks.len() - 1)
                .max_by_key(|&i| shared_rows(&stacks[i], &stacks[i + 1]).count())
                .unwrap()
        };
        let right = stacks.remove(i + 1);
        let left = std::mem::take(&mut stacks[i]);
        let mut bands = vec![];
        let (mut l, mut r) = (0, 0);
        for (a, b) in shared_rows(&left, &right).chain([(left.len() - 1, right.len() - 1)]) {
            let bottom = left[a]
                .bottom
                .zip(right[b].bottom)
                .map(|([lo, _], [_, hi])| [lo, hi]);
            let order = ReadingOrder::beside(stack(&left[l..=a]), stack(&right[r..=b]));
            bands.push(Band { bottom, order });
            (l, r) = (a + 1, b + 1);
        }
        stacks[i] = bands;
    }
    stacks.pop().unwrap()
}

fn stack(bands: &[Band]) -> ReadingOrder {
    let mut result = ReadingOrder::default();
    for band in bands {
        result.ltr.extend_from_slice(&band.order.ltr);
        result.rtl.extend_from_slice(&band.order.rtl);
    }
    result
}

// Each boundary can match at most once, at its end facing the other stack.
fn shared_rows<'a>(
    left: &'a [Band],
    right: &'a [Band],
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let mut other = right.iter().enumerate().peekable();
    left.iter().enumerate().filter_map(move |(i, band)| {
        let [_, y] = band.bottom?;
        while let Some((j, b)) = other.peek().copied() {
            let [z, _] = b.bottom?;
            if z > y + ALIGNMENT {
                break;
            }
            other.next();
            if z >= y - ALIGNMENT {
                return Some((i, j));
            }
        }
        None
    })
}
