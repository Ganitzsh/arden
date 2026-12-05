use super::*;

#[test]
fn adjacent_cpu_copies_stay_pending_across_lists() {
    let mut batch = Batch::default();
    assert!(!batch.join_copy((100, 200, 16)));
    batch.copy = Some((100, 200, 16));
    assert!(batch.join_copy((116, 216, 32)));
    assert_eq!(batch.copy, Some((100, 200, 48)));
}

#[test]
fn a_gap_keeps_the_previous_copy_pending() {
    let mut batch = Batch { copy: Some((100, 200, 16)), ..Default::default() };
    assert!(!batch.join_copy((120, 220, 16)));
    assert_eq!(batch.copy, Some((100, 200, 16)));
}
