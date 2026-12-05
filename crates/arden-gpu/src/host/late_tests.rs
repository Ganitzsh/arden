use super::{continues, helper_handles_landing, join_ranges, touches};

#[test]
fn helper_handles_landing_requires_relay_and_live_helper_unless_split() {
    assert!(helper_handles_landing(true, false, false, false));
    assert!(helper_handles_landing(false, true, true, true));
    assert!(!helper_handles_landing(false, true, true, false));
    assert!(!helper_handles_landing(false, true, false, true));
    assert!(!helper_handles_landing(false, false, true, true));
}

#[test]
fn joining_flight_ranges_reuses_storage_and_keeps_covering_later_ranges() {
    let mut ranges = Vec::with_capacity(16);
    ranges.extend([(10, 40), (60, 70), (80, 110)]);
    let storage = ranges.as_ptr();
    join_ranges(&mut ranges, [(35, 64), (86, 90), (40, 42), (69, 80), (0, 0), (100, 90), (120, 130)]);
    assert_eq!(ranges, [(10, 110), (120, 130)]);
    assert_eq!(ranges.as_ptr(), storage);
}

#[test]
fn only_pending_refreshes_of_the_same_copy_join_across_lists() {
    use super::{Step, pending_refresh_spans};
    use crate::shadow::Shadow;
    use std::sync::Arc;

    let Some(host) = super::host() else { return };
    let first = host.new_list().unwrap();
    let second = host.new_list().unwrap();
    let start = 0x1_0000_0000;
    let a = Shadow::unbacked(start, std::ptr::null_mut(), 4096, true);
    let b = Shadow::unbacked(start, std::ptr::null_mut(), 4096, true);
    let clean = Shadow::unbacked(start, std::ptr::null_mut(), 4096, true);
    let start = start as usize;
    a.writing(start, 256);
    b.writing(start, 256);
    first.deferred().copies.extend([
        Step::Refresh(clean.clone(), start, 256),
        Step::Refresh(b.clone(), start + 32, 16),
        Step::Refresh(a.clone(), start + 96, 32),
    ]);
    second.deferred().copies.extend([
        Step::Refresh(a.clone(), start + 8, 16),
        Step::Refresh(clean, start, 4096),
        Step::Refresh(b.clone(), start + 64, 8),
    ]);
    let spans = pending_refresh_spans(&[&first, &second]);
    assert_eq!(spans.len(), 2);
    assert!(Arc::ptr_eq(&spans[0].0, &b));
    assert_eq!((spans[0].1, spans[0].2), (start + 32, start + 72));
    assert!(Arc::ptr_eq(&spans[1].0, &a));
    assert_eq!((spans[1].1, spans[1].2), (start + 8, start + 128));
}

/// The copies made ahead in the line ([`crate::askline::copy_line`]) are the list's refreshes
/// as asked, each its own, in order, empty ones and copies with a side on the card left out;
/// and nothing while the list's steps are held.
#[test]
fn copies_ahead_are_the_lists_refreshes_as_asked() {
    use super::{Step, copy_ahead_spans};
    use crate::shadow::Shadow;
    use std::sync::Arc;

    let Some(host) = super::host() else { return };
    let list = host.new_list().unwrap();
    let start = 0x1_0000_0000;
    let a = Shadow::unbacked(start, std::ptr::null_mut(), 4096, false);
    let b = Shadow::unbacked(start, std::ptr::null_mut(), 4096, false);
    let carded = Shadow::unbacked(start, std::ptr::null_mut(), 4096, true);
    let start = start as usize;
    list.deferred().copies.extend([
        Step::Refresh(a.clone(), start + 8, 16),
        Step::Refresh(carded, start, 64),
        Step::Refresh(b.clone(), start, 0),
        Step::Refresh(b.clone(), start + 64, 32),
        Step::Refresh(a.clone(), start + 8, 16),
    ]);
    let mut out = Vec::new();
    assert!(copy_ahead_spans(&list, &mut out));
    let got: Vec<(bool, usize, usize)> = out.iter().map(|(s, at, len)| (Arc::ptr_eq(s, &a), *at, *len)).collect();
    assert_eq!(got, [(true, start + 8, 16), (false, start + 64, 32), (true, start + 8, 16)]);
    let held = list.deferred();
    let mut none = Vec::new();
    assert!(!copy_ahead_spans(&list, &mut none));
    drop(held);
    assert!(none.is_empty());
}

/// Copies join only when both ends continue and the whole does not
/// overlap itself.
#[test]
fn copies_join_only_end_to_end_and_apart() {
    // (destination, source, bytes)
    assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
    assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
    // A gap, or only one side continues.
    assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
    assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
    assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
    // Together they would overlap: the second reads what the first wrote.
    assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
    assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
    // They touch without overlapping.
    assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
    assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
}

/// Ranges are found by what they hold, not by where they start, and a
/// range that only touches another's end does not touch it.
#[test]
fn ranges_touch_where_they_overlap() {
    let mut ranges = Vec::new();
    join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
    assert_eq!(ranges, [(10, 25), (40, 60)]);
    join_ranges(&mut ranges, [(25, 40)]);
    assert_eq!(ranges, [(10, 60)]);
    let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
    for (from, to, hit) in [
        (0, 10, false),
        (0, 11, true),
        (24, 25, true),
        (25, 40, false),
        (25, 41, true),
        (59, 200, true),
        (60, 100, false),
        (100, 101, true),
        (101, 500, false),
        (30, 30, false),
        (50, 50, false),
    ] {
        assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
    }
    assert!(!touches(&[], 0, usize::MAX));
}
