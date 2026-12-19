//! Optional audit trail. Failed subtrees stay visible and are marked as rolled back.
use super::{validation::Rejection, Cut, Region, Route};
use serde_json::{json, Value};
use std::cell::RefCell;
pub(crate) struct Trace {
    log: Option<RefCell<Vec<Value>>>,
    detailed: bool,
}
impl Trace {
    pub fn new(enabled: bool, detailed: bool) -> Self {
        Self {
            log: enabled.then(RefCell::default),
            detailed,
        }
    }
    pub fn finish(self) -> Option<Vec<Value>> {
        self.log.map(RefCell::into_inner)
    }
    fn record(&self, event: impl FnOnce() -> Value) -> usize {
        let Some(log) = &self.log else { return 0 };
        let mut log = log.borrow_mut();
        let mark = log.len();
        log.push(event());
        mark
    }
    pub(super) fn begin(&self, path: &str, r: &Region) -> anyhow::Result<()> {
        if self.log.is_some() {
            let mut event = json!({"region":path,"reason":"begin","bounds":r.bounds,"text_boxes":r.boxes.len()});
            if self.detailed {
                event["polygon"] = json!(super::vertices(r.shape)?);
            }
            self.record(|| event);
        }
        Ok(())
    }
    pub(super) fn selected(&self, path: &str, cut: &Cut, vertical: bool) -> usize {
        self.record(|| {
            json!({
               "region":path,"reason":"selected","vertical":vertical,
               "kind":format!("{:?}",cut.line.kind),"points":cut.points,"quality":cut.quality
            })
        })
    }
    pub(super) fn tilted_text(&self, path: &str) {
        self.record(|| json!({"region":path,"reason":"tilted_text"}));
    }
    pub(super) fn blocked(&self, path: &str, vertical: bool, offset: f64) {
        self.record(
            || json!({"region":path,"reason":"blocked_path","vertical":vertical,"offset":offset}),
        );
    }
    pub(super) fn candidate(
        &self,
        path: &str,
        rejection: Option<Rejection>,
        vertical: bool,
        route: &Route,
    ) {
        self.record(|| {
            let reason = rejection.map_or_else(|| json!("valid"), |r| json!(r));
            json!({
               "region":path,"reason":reason,"vertical":vertical,
               "offset":route.line.offset,"slope":route.line.slope,"points":route.points
            })
        });
    }
    pub(super) fn rollback(&self, path: &str, mark: usize) {
        if let Some(log) = &self.log {
            let mut log = log.borrow_mut();
            for e in &mut log[mark..] {
                e["rolled_back"] = json!(true);
            }
            log.push(json!({"region":path,"reason":"projection","rollback":true}));
        }
    }
}

#[test]
fn rollback_marks_only_the_discarded_subtree() {
    let trace = Trace::new(true, false);
    trace.blocked("R", true, 120.);
    let mark = trace.record(|| json!({"reason":"selected","region":"R"}));
    trace.tilted_text("R.1");
    trace.rollback("R", mark);
    trace.blocked("R", false, 135.);
    let log = trace.finish().unwrap();
    assert_eq!(log.len(), 5);
    assert_eq!(log[3]["rollback"], true);
    for (i, event) in log.iter().enumerate() {
        assert_eq!(event.get("rolled_back").is_some(), i == 1 || i == 2);
    }
}
