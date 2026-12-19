//! Compete across axes within each stage, then try calibrated alternatives.
use super::*;
#[derive(Clone, Copy)]
struct Proposal {
    axis: usize,
    line: Line,
}

impl Proposal {
    fn depth(self, axes: &[Axis]) -> f64 {
        let a = &axes[self.axis];
        let mid = self.line.at((a.w as f64 - 1.) / 2.);
        mid.min(a.h as f64 - mid) / a.h as f64
    }
    fn priority(self, other: Self, axes: &[Axis]) -> std::cmp::Ordering {
        self.line
            .support
            .total_cmp(&other.line.support)
            .then_with(|| self.line.directional().cmp(&other.line.directional()))
            .then_with(|| axes[self.axis].w.cmp(&axes[other.axis].w))
            .then_with(|| self.depth(axes).total_cmp(&other.depth(axes)))
    }
    fn same_frame(self, other: Self, axes: &[Axis]) -> bool {
        if self.axis != other.axis || !self.line.directional() || !other.line.directional() {
            return false;
        }
        let start = self.line.offset - other.line.offset;
        let end = start + (self.line.slope - other.line.slope) * (axes[self.axis].w as f64 - 1.);
        start.abs().max(end.abs()) <= 2. * R as f64
    }
}
impl Region<'_> {
    pub(super) fn select(
        &self,
        axes: &[Axis],
        phase: Phase,
        path: &str,
        events: &Trace,
    ) -> Result<Option<Cut>> {
        for &stage in phase.stages() {
            let mut group = vec![];
            for (k, a) in axes.iter().enumerate() {
                for l in a.propose(self, phase, stage)? {
                    group.push(Proposal { axis: k, line: l })
                }
            }
            if let Some(c) = self.rank(axes, group, path, events)? {
                return Ok(Some(c));
            }
        }
        if phase == Phase::Nearby && self.page.curve.is_none() {
            let mut short = vec![];
            let mut group = vec![];
            for (k, a) in axes.iter().enumerate() {
                let (lo, hi) = a.src.span(self.page, a.v);
                let x = lo.max(a.x);
                let end = hi.min(a.x + a.w);
                if end < x + DEPTH || end - x == a.w {
                    continue;
                }
                let b = Axis::new(self, a.v, x, a.y, end - x, a.h)?;
                for (row, tone, support) in b.bands.blanks(&b.raw, DEPTH, 4) {
                    if !a.blocks(row)
                        && b.visible.row(row).iter().any(|&p| p)
                        && a.foreground(Some(tone)).row(row).iter().any(|&p| p)
                    {
                        group.push(Proposal {
                            axis: short.len(),
                            line: Line::row(Margin, row, support, Some(tone)),
                        });
                    }
                }
                short.push((k, b))
            }
            let (indices, views): (Vec<_>, Vec<_>) = short.into_iter().unzip();
            if let Some(mut c) = self.rank(&views, group, path, events)? {
                c.axis = indices[c.axis];
                return Ok(Some(c));
            }
        }
        Ok(None)
    }

    /// Only validated directions compete for alignment. A calibrated
    /// or non-directional result is final as soon as it is accepted.
    fn rank(
        &self,
        axes: &[Axis],
        mut group: Vec<Proposal>,
        path: &str,
        events: &Trace,
    ) -> Result<Option<Cut>> {
        group.sort_by(|a, b| b.priority(*a, axes));
        let mut anchor: Option<Proposal> = None;
        let mut options = Vec::new();
        for proposal in group {
            if anchor.is_some_and(|a| !a.same_frame(proposal, axes)) {
                continue;
            }
            let Some(cut) = self.resolve(axes, proposal, path, events)? else {
                continue;
            };
            if !cut.line.directional() {
                return Ok(Some(cut));
            }
            let first = anchor.get_or_insert(proposal);
            // A thin stroke may break a tie, but cannot displace a much stronger frame.
            let thin =
                (first.line.support - proposal.line.support) * axes[first.axis].w as f64 <= 2.;
            options.push((cut, thin));
        }
        if options.len() < 2 {
            return Ok(options.pop().map(|(cut, _)| cut));
        }
        let mut winner = None;
        let mut score = f64::NEG_INFINITY;
        for (cut, thin) in options {
            let value = axes[cut.axis].alignment(cut.line, thin);
            if value > score {
                winner = Some(cut);
                score = value;
            }
        }
        Ok(winner)
    }
    fn resolve(
        &self,
        axes: &[Axis],
        proposal: Proposal,
        path: &str,
        events: &Trace,
    ) -> Result<Option<Cut>> {
        let Proposal { axis: i, line: l } = proposal;
        let a = &axes[i];
        let (cut, fit) = self.validate(a, i, l, path, events)?;
        if l.directional() && (fit || cut.as_ref().is_some_and(|c| c.points.len() == 2)) {
            let mut fits = a.calibrations(l)?;
            if l.slope != 0. {
                for (_, f) in a.fits(l, false, true)? {
                    let direction = Line {
                        kind: Fitted,
                        offset: f.offset,
                        slope: f.slope,
                        ..l
                    };
                    if !f.blocked {
                        fits.push(direction);
                        break;
                    }
                    if a.aligned(direction)
                        && self.boxes.iter().any(|t| a.crosses(t, direction, true))
                    {
                        events.tilted_text(path);
                        return Ok(None);
                    }
                }
            }
            for line in fits {
                if let Some(c) = self.validate(a, i, line, path, events)?.0 {
                    return Ok(Some(c));
                }
            }
        }

        Ok(cut)
    }
}
