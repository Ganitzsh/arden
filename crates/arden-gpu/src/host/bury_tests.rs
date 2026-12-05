use super::{RETIRED, Retired, bury, bury_lag};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

struct Flag(Arc<AtomicBool>);
impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn bury_drops_retired_objects_asynchronously() {
    let dropped = Arc::new(AtomicBool::new(false));
    RETIRED[0]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((0, Retired::Any(Box::new(Flag(dropped.clone())))));
    bury(bury_lag());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !dropped.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "retired object was not dropped by bury");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
