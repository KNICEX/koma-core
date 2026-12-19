//! Progressive probabilistic Hough voting on the page grid.
//! Segment endpoints only propose directions for later support checks.
const ANGLES: usize = 360;

// Float spacing around this value is exactly one. Shifting a signed distance
// into that interval rounds it to nearest-even in one operation, even on
// targets without a native rounding instruction. The grid bounds below
// keep all projected distances in the same exponent interval.
#[inline]
fn distance_bin(distance: f32, center: i32) -> usize {
    const BIAS: f32 = 1.5 * (1 << 23) as f32;
    let rounded = (distance + BIAS).to_bits() as i32 - BIAS.to_bits() as i32;
    (center + rounded) as usize
}

type Point = [i32; 2];

struct Voter {
    stride: usize,
    votes: Vec<i32>,
    normals: Vec<[f32; 2]>,
}

impl Voter {
    fn new(width: usize, height: usize) -> Self {
        let stride = 2 * (width + height) + 1;
        let step = (std::f64::consts::PI / ANGLES as f64) as f32;
        let normals = (0..ANGLES)
            .map(|i| {
                let angle = i as f64 * step as f64;
                [angle.cos() as f32, angle.sin() as f32]
            })
            .collect();
        Self {
            stride,
            votes: vec![0; stride * ANGLES],
            normals,
        }
    }

    fn vote(&mut self, [x, y]: Point, threshold: i32) -> Option<[f32; 2]> {
        let mut peak = threshold - 1;
        let mut direction = None;
        let center = (self.stride / 2) as i32;
        for (bins, &[c, s]) in self.votes.chunks_exact_mut(self.stride).zip(&self.normals) {
            let bin = &mut bins[distance_bin(x as f32 * c + y as f32 * s, center)];
            *bin += 1;
            if *bin > peak {
                peak = *bin;
                direction = Some([-s, c]);
            }
        }
        direction
    }

    // Retire a whole segment one angle at a time to keep writes local.
    fn retire(&mut self, points: &[[f32; 2]]) {
        let center = (self.stride / 2) as i32;
        for (bins, &[c, s]) in self.votes.chunks_exact_mut(self.stride).zip(&self.normals) {
            for &[x, y] in points {
                bins[distance_bin(x * c + y * s, center)] -= 1;
            }
        }
    }
}

// Walk both rays in 16.16 fixed point. Consume each live pixel once,
// including the seed shared by the two rays.
fn trace(
    mask: &mut [u8],
    width: usize,
    origin: Point,
    [dx, dy]: [f32; 2],
    gap: usize,
    points: &mut Vec<[f32; 2]>,
) -> [i32; 4] {
    let height = mask.len() / width;
    const ONE: i64 = 1 << 16;
    let scale = dx.abs().max(dy.abs());
    let step = [
        (dx * ONE as f32 / scale).round_ties_even() as i64,
        (dy * ONE as f32 / scale).round_ties_even() as i64,
    ];
    let [x, y] = origin.map(|v| v as i64 * ONE + ONE / 2);
    let mut ends = [0; 4];
    points.clear();
    for (end, sign) in ends.as_chunks_mut::<2>().0.iter_mut().zip([1, -1]) {
        let (mut u, mut v) = (x, y);
        let mut last = origin;
        let mut missed = 0;
        while u >= 0 && v >= 0 && (u >> 16) < width as i64 && (v >> 16) < height as i64 {
            let (col, row) = ((u >> 16) as usize, (v >> 16) as usize);
            let cell = &mut mask[row * width + col];
            if *cell != 0 {
                *cell = 0;
                last = [col as i32, row as i32];
                points.push(last.map(|p| p as f32));
                missed = 0;
            } else if (u, v) != (x, y) {
                missed += 1;
                if missed > gap {
                    break;
                }
            }
            u += sign * step[0];
            v += sign * step[1];
        }
        end.copy_from_slice(&last);
    }
    ends
}

pub fn segments(
    mut mask: Vec<u8>,
    width: usize,
    threshold: i32,
    length: i32,
    gap: usize,
) -> Result<Vec<[i32; 4]>, &'static str> {
    if width == 0
        || mask.is_empty()
        || !mask.len().is_multiple_of(width)
        || threshold <= 0
        || length <= 0
    {
        return Err("expected a nonempty page grid and positive vote and length limits");
    }
    if width + mask.len() / width >= 1 << 22 {
        return Err("page grid exceeds exact Hough bin range");
    }
    let mut samples: Vec<_> = mask
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0)
        .map(|(i, _)| [(i % width) as i32, (i / width) as i32])
        .collect();
    if samples.len() < threshold as usize {
        return Ok(Vec::new());
    }
    let mut voter = Voter::new(width, mask.len() / width);
    let mut rng = u64::MAX;
    let mut lines = Vec::new();
    let mut points = Vec::new();
    while !samples.is_empty() {
        // Fixed multiply-with-carry sequence. Sampling order affects which
        // live pixels are available to later lines.
        rng = u64::from(rng as u32) * 4_164_903_690 + (rng >> 32);
        let p = samples.swap_remove(rng as u32 as usize % samples.len());
        if mask[p[1] as usize * width + p[0] as usize] == 0 {
            continue;
        }
        if let Some(direction) = voter.vote(p, threshold) {
            let line = trace(&mut mask, width, p, direction, gap, &mut points);
            if (line[0] - line[2]).abs().max((line[1] - line[3]).abs()) >= length {
                voter.retire(&points);
                lines.push(line);
            }
        }
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bins_round_half_pixels_to_even_on_both_sides() {
        for i in -4096..4096 {
            let d = i as f32 * 0.25;
            assert_eq!(
                distance_bin(d, 2048),
                (2048 + d.round_ties_even() as i32) as usize
            );
        }
    }

    #[test]
    fn gap_counts_only_missing_pixels() {
        let mut mask = vec![0; 128 * 64];
        for x in (0..60).chain(68..128) {
            mask[128 * 32 + x] = 1;
        }
        assert_eq!(
            segments(mask.clone(), 128, 35, 80, 8).unwrap(),
            [[0, 32, 127, 32]]
        );
        assert!(segments(mask, 128, 35, 80, 7).unwrap().is_empty());
    }
}
