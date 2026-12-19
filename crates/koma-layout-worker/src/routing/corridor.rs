//! Cost field for a local crossing. Only the final polyline leaves Rust.
use super::path::shortest_path;
use ndarray::ArrayView2;

pub struct Corridor<'a> {
    pub allowed: ArrayView2<'a, bool>,
    pub edge: ArrayView2<'a, f32>,
    pub ink: ArrayView2<'a, bool>,
    pub core: Option<ArrayView2<'a, bool>>,
    // Present only when a continuous route through clear paper exists.
    pub clearance: Option<ArrayView2<'a, f32>>,
    pub foreground_distance: Option<ArrayView2<'a, f32>>,
}

impl Corridor<'_> {
    fn costs(&self, row: usize, scale: f64) -> Result<Vec<f64>, &'static str> {
        let shape = self.allowed.dim();
        if shape != self.edge.dim()
            || shape != self.ink.dim()
            || self.core.is_some_and(|a| a.dim() != shape)
            || self.clearance.is_some_and(|a| a.dim() != shape)
            || self.foreground_distance.is_some_and(|a| a.dim() != shape)
        {
            return Err("corridor layers must have matching shapes");
        }
        if row >= shape.0 || shape.1 == 0 || !scale.is_finite() || scale < 1.0 {
            return Err("invalid corridor anchor or scale");
        }
        let mut costs = Vec::with_capacity(self.allowed.len());
        for y in 0..shape.0 {
            let distance = y.abs_diff(row) as f64 / scale;
            for x in 0..shape.1 {
                let p = [y, x];
                if !self.allowed[p] {
                    costs.push(f64::INFINITY);
                    continue;
                }
                // Model samples are float32. Accumulate geometry in float64.
                let weak = 1.0 - self.edge[p];
                let ink = u8::from(self.ink[p]) as f32;
                let mut cost = (1.0 + 8.0 * (weak * weak + ink)) as f64 + 0.02 * distance;
                if self.core.is_some_and(|core| core[p]) {
                    cost += 2.0;
                }
                if let Some(clearance) = self.clearance {
                    cost += (2.0 * (-clearance[p] / scale as f32).exp()) as f64 + 0.08 * distance;
                }
                if let Some(foreground) = self.foreground_distance {
                    // Track the silhouette only where it blocks the baseline.
                    let target = if foreground[[row, x]] == 0.0 {
                        f64::from(foreground[p])
                    } else {
                        distance
                    };
                    cost += target;
                    if self.clearance.is_none() {
                        cost += 4.0 * target.min(2.0);
                    }
                }
                costs.push(cost);
            }
        }
        Ok(costs)
    }

    pub fn route(&self, row: usize, scale: f64) -> Result<Option<Vec<[i32; 2]>>, &'static str> {
        shortest_path(&self.costs(row, scale)?, self.allowed.ncols(), row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn silhouette_attraction_stops_at_the_end_of_the_obstacle() {
        let allowed = array![[true, true, true], [true, false, true]];
        let edge = array![[1., 1., 1.], [1., 1., 1.]];
        let ink = array![[false, false, true], [false, true, false]];
        let distance = array![[4., 2., 4.], [3., 0., 3.]];
        let corridor = Corridor {
            allowed: allowed.view(),
            edge: edge.view(),
            ink: ink.view(),
            core: Some(ink.view()),
            clearance: None,
            foreground_distance: Some(distance.view()),
        };
        let cost = corridor.costs(1, 1.).unwrap();
        assert_eq!(cost, [6.02, 11.02, 16.02, 1., f64::INFINITY, 1.]);
        assert!(corridor.route(2, 1.).is_err());
    }

    #[test]
    fn clear_paper_rewards_clearance_and_penalizes_deviation() {
        let allowed = array![[true, true], [true, true]];
        let edge = array![[1., 1.], [1., 1.]];
        let ink = !&allowed;
        let clearance = array![[0., 2.], [0., 2.]];
        let corridor = Corridor {
            allowed: allowed.view(),
            edge: edge.view(),
            ink: ink.view(),
            core: None,
            clearance: Some(clearance.view()),
            foreground_distance: None,
        };
        let cost = corridor.costs(0, 2.).unwrap();
        assert_eq!(cost[0], 3.);
        assert!(cost[1] < cost[0]);
        assert!((cost[3] - cost[1] - 0.05).abs() < 1e-12);
    }
}
