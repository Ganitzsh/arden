use super::{CaptureRing, first_flight, flagged_pieces, landable};

/// One flight at a time (`ARDEN_LAND_ONE_FLIGHT`): what is ahead of the
/// first flight, the flight and what is behind it; never the next flight;
/// and landing the rest in such steps takes the same things in order.
#[test]
fn one_flight_at_a_time_keeps_the_order() {
    let line = [Some(5), None, None, Some(6), None, Some(7)];
    let n = landable(&line, 100);
    assert_eq!(n, 6);
    assert_eq!(first_flight(&line[..n]), 3);
    assert_eq!(first_flight(&line[3..n]), 2);
    assert_eq!(first_flight(&line[5..n]), 1);
    assert_eq!(first_flight(&[None, None, Some(1), None, Some(2)]), 4);
    assert_eq!(first_flight(&[None, None]), 2);
    assert_eq!(first_flight(&[]), 0);
    let n = landable(&line, 5);
    assert_eq!(first_flight(&line[..n]), 3);
}

/// Two flights and what follows each: nothing of the second lands
/// before the card has run it, and nothing behind a flight lands
/// before the flight.
#[test]
fn flights_land_in_the_order_they_were_sent() {
    // Flight (fence 5), its write, a signal, flight (fence 6), its write.
    let line = [Some(5), None, None, Some(6), None];
    assert_eq!(landable(&line, 4), 0);
    assert_eq!(landable(&line, 5), 3);
    assert_eq!(landable(&line, 6), 5);
    assert_eq!(landable(&line, u64::MAX), 0);
    assert_eq!(landable(&[None, None], u64::MAX), 0);
    // Signals with no flight ahead land at once; behind one they wait.
    assert_eq!(landable(&[None, None], 0), 2);
    assert_eq!(landable(&[None, Some(9), None], 8), 1);
    assert_eq!(landable(&[], 3), 0);
    // After the first three landed, the rest when its turn comes.
    assert_eq!(landable(&line[3..], 5), 0);
    assert_eq!(landable(&line[3..], 6), 2);
}

/// The capture's slots are held in runs, oldest first: what is free is
/// taken from the head on, or from 0 when that holds more, and never
/// what a plan still out holds.
#[test]
fn capture_slots_are_never_taken_twice() {
    let mut ring = CaptureRing::default();
    assert_eq!(ring.take(0, 10), None);
    assert_eq!(ring.take(4, 10), Some((0, 4)));
    assert_eq!(ring.take(4, 10), Some((4, 4)));
    // Two left at the end: as many as there are.
    assert_eq!(ring.take(4, 10), Some((8, 2)));
    // Full.
    assert_eq!(ring.take(1, 10), None);
    ring.give_back((0, 4));
    // From 0, up to the oldest held.
    assert_eq!(ring.take(5, 10), Some((0, 4)));
    assert_eq!(ring.take(1, 10), None);
    ring.give_back((4, 4));
    ring.give_back((8, 2));
    // Held: 0..4. Free: 4..10.
    assert_eq!(ring.take(3, 10), Some((4, 3)));
    ring.give_back((0, 4));
    // Held: 4..7. The end (3) holds as much as asked: taken there.
    assert_eq!(ring.take(3, 10), Some((7, 3)));
    // Then from 0, up to 4.
    assert_eq!(ring.take(9, 10), Some((0, 4)));
    ring.give_back((4, 3));
    ring.give_back((7, 3));
    ring.give_back((0, 4));
    // Empty: from 0 again, the whole ring.
    assert_eq!(ring.take(20, 10), Some((0, 10)));
    // Random runs, given back oldest first, never overlap one held.
    let mut ring = CaptureRing::default();
    let mut held: std::collections::VecDeque<(u32, u32)> = Default::default();
    let mut seed = 0x2545_f491_u32;
    for _ in 0..10_000 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        if seed.is_multiple_of(3) && !held.is_empty() {
            ring.give_back(held.pop_front().unwrap());
            continue;
        }
        if let Some((at, n)) = ring.take(1 + seed % 40, 100) {
            assert!(at + n <= 100);
            for &(a, m) in &held {
                assert!(at + n <= a || a + m <= at, "{at}+{n} over {a}+{m}");
            }
            held.push_back((at, n));
        }
    }
}

/// A piece flagged under one range of a plan is fetched under every
/// range that holds a part of it; pieces of other copies are not.
#[test]
fn a_piece_flagged_under_one_range_is_fetched_under_all() {
    let (a, b) = (0x1000usize, 0x2000usize);
    // Copy a: piece 3 under two ranges, flagged under the first only;
    // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
    let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
    let fetch = flagged_pieces(&flags);
    assert!(fetch.contains(&(a, 3)));
    assert!(!fetch.contains(&(a, 4)));
    assert!(!fetch.contains(&(b, 3)));
    assert!(fetch.contains(&(b, 9)));
    assert_eq!(fetch.len(), 2);
}

#[test]
fn collect_flagged_range_and_slice_lookup_match_flagged_pieces() {
    let (a, b) = (0x1000usize, 0x2000usize);
    let differs = [0u32, 1, 0, 3, 2, 1, 0];
    let mut collected = Vec::new();
    super::collect_flagged_range(
        &mut collected,
        super::FlaggedSpan { copy: a, id: 1, first: 10, pieces: 4, at: 0, compared: true },
        &differs,
        None,
    );
    super::collect_flagged_range(
        &mut collected,
        super::FlaggedSpan { copy: a, id: 1, first: 11, pieces: 3, at: 4, compared: true },
        &differs,
        None,
    );
    super::collect_flagged_range(
        &mut collected,
        super::FlaggedSpan { copy: b, id: 2, first: 0, pieces: 2, at: 99, compared: false },
        &differs,
        None,
    );
    collected.sort_unstable();
    collected.dedup();
    assert_eq!(collected, vec![(a, 11), (a, 12), (a, 13), (b, 0), (b, 1)]);
    assert_eq!(super::flagged_in_range(&collected, a, 10, 3), &[(a, 11), (a, 12)]);
    assert_eq!(super::flagged_in_range(&collected, a, 14, 5), &[]);
    assert_eq!(super::flagged_in_range(&collected, b, 0, 2), &[(b, 0), (b, 1)]);
}
