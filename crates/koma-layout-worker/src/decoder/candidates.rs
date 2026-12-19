//! Ordered sources of candidate separators for each search phase.
use super::*;
#[derive(Clone, Copy)]
pub(super) enum Stage {
    Paper,
    Frames,
    Original,
    CenterBands,
    CenterChannels,
}
impl Phase {
    pub(super) fn stages(self) -> &'static [Stage] {
        use Stage::*;
        match self {
            Phase::Raw | Phase::Nearby => &[Paper, Frames, Original],
            Phase::Center => &[CenterBands, CenterChannels],
        }
    }
}
impl Axis<'_> {
    pub(super) fn propose(&self, r: &Region, phase: Phase, stage: Stage) -> Result<Vec<Line>> {
        let p = r.page;
        let near = phase == Phase::Nearby;
        let response = if near {
            p.nearby[self.v as usize].slice(s![self.y..self.y + self.h, self.x..self.x + self.w])
        } else {
            self.edge
        };
        let profile = if near {
            profiles::edge_profile(response, self.visible.view()).map_err(anyhow::Error::msg)?
        } else {
            self.raw.clone()
        };
        let grid = Grid::new(response, self.visible.view()).map_err(anyhow::Error::msg)?;
        let mut group = vec![];
        match stage {
            Stage::Paper => {
                for (i, t, s) in self.bands.blanks(&profile, DEPTH, 4) {
                    group.push(Line::row(Blank, i, s, Some(t)))
                }
            }
            Stage::Frames => {
                if !near {
                    group.extend_from_slice(&self.passages)
                }
                let mut local = vec![];
                let frames = self
                    .bands
                    .axial(&grid, &profile, DEPTH, if near { 0 } else { R });
                for (i, t, broken) in frames.lines {
                    if t.is_none() && self.blocks(i) {
                        continue;
                    }
                    if t.is_none() && !near {
                        local.extend(directions::ridge(self.edge, self.visible.view(), i));
                    }
                    group.push(Line::row(
                        if t.is_some() {
                            Interrupted
                        } else if broken {
                            Broken
                        } else {
                            Frame
                        },
                        i,
                        profile[i],
                        t,
                    ));
                }
                let mut protected = self.reserved.clone();
                protected.extend(
                    frames
                        .gutters
                        .into_iter()
                        .map(|(a, b)| (a as isize, b as isize)),
                );
                if !self.visible.iter().all(|&p| p)
                    || response
                        .columns()
                        .into_iter()
                        .map(|col| col.iter().copied().fold(0., f32::max) as f64)
                        .sum::<f64>()
                        >= MIN_FRAME_SUPPORT * self.w as f64
                {
                    let global = &p.directions[self.v as usize];
                    let fits = grid.tilted(&local, (0, 0), &protected, DEPTH);
                    let segments = grid.tilted(global, (self.x, self.y), &protected, DEPTH);
                    for (support, slope, offset) in fits.into_iter().chain(segments) {
                        group.push(Line {
                            kind: Frame,
                            support,
                            slope,
                            offset,
                            tone: None,
                        })
                    }
                }
            }
            Stage::Original => {
                let (left, right) = self.columns(true);
                if left < right {
                    let src = Source {
                        pixels: self.src.pixels.slice(s![.., left..right]),
                        y: self.y,
                        sy: self.src.sy,
                        margin: p.margin,
                        min_width: self.src.width,
                        tolerance: 45,
                    };
                    for (i, off, t) in src.gutters(&grid, &profile, DEPTH) {
                        group.push(Line {
                            offset: off,
                            ..Line::row(SourceGap, i, profile[i], Some(t))
                        })
                    }
                }
            }
            Stage::CenterBands => {
                for (i, t) in self
                    .bands
                    .centers(&grid, &self.gaps()?, DEPTH, &self.reserved)
                {
                    group.push(Line::row(Center, i, profile[i], Some(t)))
                }
            }
            Stage::CenterChannels => {
                if self.visible.iter().all(|&p| p) {
                    let gap = self.gaps()?;
                    for (lo, hi) in runs(self.h, |i| gap[i]) {
                        let i = (lo + hi) / 2;
                        if (DEPTH..self.h - DEPTH).contains(&i) {
                            group.push(Line::row(Channel, i, profile[i], None))
                        }
                    }
                }
            }
        }
        Ok(group)
    }
}
