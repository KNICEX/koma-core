//! Reconstruct groups after edits, when the accepted cuts are unavailable.
use super::ReadingOrder;
use crate::Panel;
use anyhow::{ensure, Result};

#[derive(Clone, Copy)]
struct Bounds {
    index: usize,
    x: [f64; 2],
    y: [f64; 2],
}

impl ReadingOrder {
    /// Recompute both orders from edited polygons, without an image or model.
    /// Decoder predictions should use their own order, which also knows the
    /// original separators. Each input polygon must have nonzero area.
    pub fn from_panels(panels: &[Panel]) -> Result<Self> {
        let mut boxes = Vec::with_capacity(panels.len());
        for (index, panel) in panels.iter().enumerate() {
            let points = &panel.points;
            ensure!(
                points.len() >= 3,
                "panel {index} needs at least three points"
            );
            let mut x = [points[0].x as f64; 2];
            let mut y = [points[0].y as f64; 2];
            let mut area = 0i128;
            let mut prev = points.last().unwrap();
            for p in points {
                x = [x[0].min(p.x as f64), x[1].max(p.x as f64)];
                y = [y[0].min(p.y as f64), y[1].max(p.y as f64)];
                area += prev.x as i128 * p.y as i128 - prev.y as i128 * p.x as i128;
                prev = p;
            }
            ensure!(area != 0, "panel {index} has zero area");
            boxes.push(Bounds { index, x, y });
        }
        Ok(group(&mut boxes, 0))
    }
}

// Shared edges are valid separators. Inset each projected interval slightly
// to tolerate small overlaps from slanted edges or hand-edited vertices.
fn split(boxes: &mut [Bounds], vertical: bool) -> Option<usize> {
    let interval = |b: &Bounds| {
        let [lo, hi] = if vertical { b.x } else { b.y };
        let inset = (hi - lo) * 0.04;
        [lo + inset, hi - inset]
    };
    boxes.sort_by(|a, b| interval(a)[0].total_cmp(&interval(b)[0]));
    let mut end = interval(&boxes[0])[1];
    let mut cuts = vec![0];
    for (i, b) in boxes.iter().enumerate().skip(1) {
        let [lo, hi] = interval(b);
        if lo >= end {
            cuts.push(i);
        }
        end = end.max(hi);
    }
    cuts.push(boxes.len());
    // Isolate a single spanning panel before subdividing the adjacent grid.
    // For equally good cuts prefer a balanced partition.
    cuts.windows(3)
        .min_by_key(|w| {
            let spans = vertical && (w[1] - w[0] == 1 || w[2] - w[1] == 1);
            (!spans, (2 * w[1]).abs_diff(boxes.len()))
        })
        .map(|w| w[1])
}

fn group(boxes: &mut [Bounds], depth: usize) -> ReadingOrder {
    match boxes {
        [] => return ReadingOrder::default(),
        [b] => return ReadingOrder::one(b.index),
        _ => {}
    }
    // Bound recursion even for adversarial, deeply nested edits.
    if depth < 64 {
        for vertical in [false, true] {
            if let Some(i) = split(boxes, vertical) {
                let (first, second) = boxes.split_at_mut(i);
                let mut a = group(first, depth + 1);
                let b = group(second, depth + 1);
                if vertical {
                    return ReadingOrder::beside(a, b);
                }
                a.append(b);
                return a;
            }
        }
    }
    // Overlapping groups have no clear separator. Anchor each row once so
    // that pairwise overlap comparisons cannot create a sorting cycle.
    boxes.sort_by(|a, b| a.y[0].total_cmp(&b.y[0]).then(a.index.cmp(&b.index)));
    let mut remaining = boxes;
    let mut order = ReadingOrder::default();
    while let Some(anchor) = remaining.first().copied() {
        let height = anchor.y[1] - anchor.y[0];
        let count = remaining
            .iter()
            .take_while(|b| b.y[0] - anchor.y[0] <= 0.35 * height.min(b.y[1] - b.y[0]))
            .count();
        let (row, rest) = remaining.split_at_mut(count);
        row.sort_by(|a, b| {
            (a.x[0] + a.x[1])
                .total_cmp(&(b.x[0] + b.x[1]))
                .then(a.index.cmp(&b.index))
        });
        order.ltr.extend(row.iter().map(|b| b.index));
        order.rtl.extend(row.iter().rev().map(|b| b.index));
        remaining = rest;
    }
    order
}
