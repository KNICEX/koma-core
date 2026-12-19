//! Eight-connected A* across an oriented separator band, in row-major order.
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::SQRT_2;

#[derive(PartialEq)]
struct Visit {
    estimate: f64,
    distance: f64,
    index: usize,
}

// The heap pops the largest item. Reverse the full Python priority tuple
// (estimate, distance, row, column) so ties select the same shared boundary.
impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .estimate
            .total_cmp(&self.estimate)
            .then_with(|| other.distance.total_cmp(&self.distance))
            .then_with(|| other.index.cmp(&self.index))
    }
}

impl Eq for Visit {}

impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Return (x, y) points from the left anchor to the right one. A positive
/// infinity blocks a cell. A disconnected band has no path.
pub fn shortest_path(
    cost: &[f64],
    width: usize,
    row: usize,
) -> Result<Option<Vec<[i32; 2]>>, &'static str> {
    if width == 0 || !cost.len().is_multiple_of(width) || row >= cost.len() / width {
        return Err("expected a nonempty cost grid and an anchor row inside it");
    }
    let height = cost.len() / width;
    if height > i32::MAX as usize || width > i32::MAX as usize {
        return Err("grid coordinates exceed int32");
    }
    // Every remaining column must be visited. Keep the same summation
    // order as the reference so nearly equal paths get the same priority.
    let mut remaining = vec![f64::INFINITY; width];
    for cells in cost.chunks_exact(width) {
        for (minimum, &value) in remaining.iter_mut().zip(cells) {
            if value.is_nan() || value < 0.0 {
                return Err("cost must be nonnegative or positive infinity");
            }
            *minimum = minimum.min(value);
        }
    }
    let start = row * width;
    let goal = start + width - 1;
    if !cost[start].is_finite() || !cost[goal].is_finite() {
        return Ok(None);
    }
    let mut sum = 0.0;
    for value in remaining.iter_mut().rev() {
        if value.is_infinite() {
            return Ok(None);
        }
        sum += *value;
        *value = sum - *value;
    }

    let mut best = vec![f64::INFINITY; cost.len()];
    let mut previous = vec![0; cost.len()];
    best[start] = 0.0;
    let mut queue = BinaryHeap::from([Visit {
        estimate: 0.0,
        distance: 0.0,
        index: start,
    }]);
    while let Some(Visit {
        distance,
        mut index,
        ..
    }) = queue.pop()
    {
        if distance > best[index] {
            continue;
        }
        if index == goal {
            let mut path = Vec::with_capacity(width);
            loop {
                path.push([(index % width) as i32, (index / width) as i32]);
                if index == start {
                    path.reverse();
                    return Ok(Some(path));
                }
                index = previous[index];
            }
        }
        let (x, y) = (index % width, index / width);
        let left = x.saturating_sub(1);
        let columns = &remaining[left..(x + 2).min(width)];
        for v in y.saturating_sub(1)..=(y + 1).min(height - 1) {
            for (offset, &heuristic) in columns.iter().enumerate() {
                let u = left + offset;
                let next = v * width + u;
                if best[next] <= distance {
                    continue;
                }
                let step = if x != u && y != v { SQRT_2 } else { 1.0 };
                let score = distance + step * cost[next];
                if score < best[next] {
                    best[next] = score;
                    previous[next] = index;
                    queue.push(Visit {
                        estimate: score + heuristic,
                        distance: score,
                        index: next,
                    });
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    const WALL: f64 = f64::INFINITY;

    #[test]
    fn symmetric_detour_prefers_the_upper_route() {
        let mut cost = [1.0; 9];
        cost[4] = WALL;
        assert_eq!(
            shortest_path(&cost, 3, 1),
            Ok(Some(vec![[0, 1], [1, 0], [2, 1]]))
        );
    }

    #[test]
    fn a_longer_path_can_cost_less_than_the_straight_line() {
        let cost = [1., 2., 1., 1., 7., 1., 1., 1., 1.];
        assert_eq!(
            shortest_path(&cost, 3, 1),
            Ok(Some(vec![[0, 1], [1, 2], [2, 1]]))
        );
    }

    #[test]
    fn respects_disconnected_regions_and_blocked_anchors() {
        let cost = [1., WALL, 1., WALL, WALL, 1., WALL, 1., 1.];
        assert_eq!(shortest_path(&cost, 3, 0), Ok(None));
        assert_eq!(shortest_path(&[WALL, 1., 1., 1.], 2, 0), Ok(None));
        assert_eq!(shortest_path(&[1., WALL, 1., 1.], 2, 0), Ok(None));
        assert_eq!(shortest_path(&[1., WALL, 1.], 3, 0), Ok(None));
    }

    #[test]
    fn checks_input_before_searching() {
        assert!(shortest_path(&[], 0, 0).is_err());
        assert!(shortest_path(&[1.], 1, 1).is_err());
        assert!(shortest_path(&[-1.], 1, 0).is_err());
        assert!(shortest_path(&[f64::NAN], 1, 0).is_err());
        assert_eq!(shortest_path(&[1.], 1, 0), Ok(Some(vec![[0, 0]])));
    }
}
