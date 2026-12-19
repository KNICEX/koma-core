//! Transactional binary subdivision. Each attempt owns a complete subtree.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Phase {
    Raw,
    Nearby,
    Center,
}

/// Each attempt must either commit the complete subtree or discard it.
/// A failed confident cut still permits a nearby retry, never a center fallback.
pub fn subdivide<T, R, E>(
    centers: bool,
    mut select: impl FnMut(Phase) -> Result<Option<(f64, T)>, E>,
    mut attempt: impl FnMut(T) -> Result<Option<R>, E>,
) -> Result<Option<R>, E> {
    let mut pending = Vec::new();
    let mut rolled_back = false;
    for phase in [Phase::Raw, Phase::Nearby] {
        let Some((quality, cut)) = select(phase)? else {
            continue;
        };
        if quality >= 0.70 {
            if let Some(panels) = attempt(cut)? {
                return Ok(Some(panels));
            }
            rolled_back = true;
        } else {
            pending.push((quality, cut));
        }
    }
    if centers && !rolled_back && pending.iter().all(|(q, _)| *q < 0.50) {
        if let Some(center) = select(Phase::Center)? {
            pending.push(center);
        }
    }
    pending.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, cut) in pending {
        if let Some(panels) = attempt(cut)? {
            return Ok(Some(panels));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Phase::*;

    #[test]
    fn confident_rollback_permits_one_nearby_retry() {
        for raw in [false, true] {
            for nearby in [false, true] {
                let mut phases = Vec::new();
                let mut attempts = Vec::new();
                let result: Result<Option<()>, ()> = subdivide(
                    true,
                    |phase| {
                        phases.push(phase);
                        Ok(match phase {
                            Raw if raw => Some((0.9, Raw)),
                            Nearby if nearby => Some((0.9, Nearby)),
                            _ => None,
                        })
                    },
                    |p| {
                        attempts.push(p);
                        Ok(None)
                    },
                );
                assert_eq!(result, Ok(None));
                assert_eq!(
                    phases,
                    if raw || nearby {
                        vec![Raw, Nearby]
                    } else {
                        vec![Raw, Nearby, Center]
                    }
                );
                assert_eq!(attempts.len(), raw as usize + nearby as usize);
            }
        }
    }

    #[test]
    fn pending_winners_compete_stably_before_recursion() {
        for (scores, expected) in [
            ([0.39, 0.42, 0.61], vec![Center, Nearby, Raw]),
            ([0.55, 0.68, 0.99], vec![Nearby, Raw]),
            ([0.66, 0.66, 0.99], vec![Raw, Nearby]),
        ] {
            let mut attempts = Vec::new();
            let result: Result<Option<()>, ()> = subdivide(
                true,
                |p| Ok(Some((scores[p as usize], p))),
                |p| {
                    attempts.push(p);
                    Ok(None)
                },
            );
            assert_eq!(result, Ok(None));
            assert_eq!(attempts, expected);
        }
    }

    #[test]
    fn successful_commit_is_lazy_and_errors_do_not_retry() {
        for result in [Ok(Some(7)), Err("failed")] {
            let actual = subdivide(
                true,
                |phase| {
                    assert_eq!(phase, Raw);
                    Ok(Some((0.70, ())))
                },
                |_| result,
            );
            assert_eq!(actual, result);
        }
    }
}
