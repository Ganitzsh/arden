use super::{Spare, make_or_free_and_retry};

/// Refused for want of memory, a buffer is asked again once memory was
/// given back; not when none was, nor after another refusal.
#[test]
fn an_out_of_memory_refusal_is_tried_again_once_memory_is_given_back() {
    use std::cell::Cell;
    use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
    use windows::core::{Error, HRESULT};
    let tries = Cell::new(0);
    // Refused, then made once 4 MiB went.
    let refused_once = || {
        tries.set(tries.get() + 1);
        if tries.get() == 1 { Err(Error::from(E_OUTOFMEMORY)) } else { Ok(7) }
    };
    let (made, freed) = make_or_free_and_retry(refused_once, || 4 << 20);
    assert_eq!((made.ok(), freed, tries.get()), (Some(7), 4 << 20, 2));
    // Refused, with nothing to give back: tried once.
    let refused = |code: HRESULT| {
        tries.set(tries.get() + 1);
        Err::<u32, _>(Error::from(code))
    };
    tries.set(0);
    let (made, freed) = make_or_free_and_retry(|| refused(E_OUTOFMEMORY), || 0);
    assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_OUTOFMEMORY), 0, 1));
    // Another refusal: nothing is freed for it, and it is tried once.
    let asked_to_free = Cell::new(false);
    tries.set(0);
    let (made, freed) = make_or_free_and_retry(
        || refused(E_INVALIDARG),
        || {
            asked_to_free.set(true);
            1
        },
    );
    assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_INVALIDARG), 0, 1));
    assert!(!asked_to_free.get());
}

fn legacy<T>(pool: &mut super::Spare<T>, most: u64) -> Vec<(T, u64)> {
    let mut out = Vec::new();
    while pool.bytes > most {
        let entry = pool.kept.remove(0);
        pool.bytes -= entry.1;
        out.push(entry);
    }
    pool.low = pool.low.min(pool.bytes);
    out
}

#[test]
fn pressure_trim_preserves_eviction_order_and_low_watermark() {
    for n in 0..24 {
        for most in 0..80 {
            let make = || {
                let mut p = super::Spare::new();
                for i in 0..n { p.give(i, 1 << (i % 4), u64::MAX); }
                p.low = p.bytes / 2;
                p
            };
            let (mut a, mut b) = (make(), make());
            assert_eq!(legacy(&mut a, most), b.trim_to(most));
            assert_eq!((a.bytes, a.low, a.kept), (b.bytes, b.low, b.kept));
        }
    }
}

#[test]
#[ignore = "timing comparison of pressure-sweep bookkeeping, not driver release"]
fn time_pressure_sweep() {
    for n in [64, 1024, 8192] {
        for most in [0, (n/4) << 16] {
            for optimized in [false, true] {
                let mut timings = Vec::new();
                for _ in 0..17 {
                    let mut p = super::Spare::new();
                    for i in 0..n { p.give([i;2], 1<<16, u64::MAX); }
                    let now = std::time::Instant::now();
                    let freed = if optimized {p.trim_to(most)} else {legacy(&mut p,most)};
                    std::hint::black_box((&freed,&p));
                    timings.push(now.elapsed().as_nanos());
                }
                timings.sort_unstable();
                eprintln!("n={n} keep={most} optimized={optimized} median_ns={}", timings[8]);
            }
        }
    }
}


/// Kept things come back by size, the last given first, and nothing is
/// kept past the limit.
#[test]
fn kept_things_come_back_by_size_within_the_limit() {
    let mut spare: Spare<u32> = Spare::new();
    assert_eq!(spare.take(4), None);
    assert_eq!(spare.give(1, 4, 10), None);
    assert_eq!(spare.give(2, 1, 10), None);
    assert_eq!(spare.give(3, 4, 10), None);
    assert_eq!(spare.bytes, 9);
    // Past the limit: handed back, nothing changes.
    assert_eq!(spare.give(4, 4, 10), Some(4));
    assert_eq!(spare.bytes, 9);
    assert_eq!(spare.take(2), None, "no thing of that size");
    assert_eq!(spare.take(4), Some(3));
    assert_eq!(spare.take(4), Some(1));
    assert_eq!(spare.take(4), None);
    assert_eq!(spare.take(1), Some(2));
    assert_eq!(spare.bytes, 0);
    assert!(spare.kept.is_empty());
}

/// A trim frees only what stayed kept through the whole window since the
/// last one (memory stack by skornuta, skornuta's fork
/// 57fb136, GPL-3.0).
#[test]
fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
    let mut spare: Spare<u32> = Spare::new();
    for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
        assert_eq!(spare.give(thing, size, 100), None);
    }
    // The first trim knows no window yet: nothing goes.
    assert!(spare.trim().is_empty());
    assert_eq!(spare.bytes, 12);
    // One taken and given back: 8 bytes stayed kept all the while.
    assert_eq!(spare.take(4), Some(3));
    assert_eq!(spare.give(3, 4, 100), None);
    let gone = spare.trim();
    assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
    assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
    assert_eq!(spare.bytes, 4);
    assert_eq!(spare.take(4), Some(3));
}

/// A list's small first chunk takes a kept 4 MiB one of the same memory
/// when none of its own size is kept (`ARDEN_SCRATCH_ANY_SIZE`), and
/// says so by its size; a kept small one comes first, other sizes take
/// only their own, and a chunk of the other memory is never taken.
#[test]
fn a_small_first_chunk_takes_a_kept_4_mib_one() {
    use super::{SCRATCH_CHUNK, SCRATCH_FIRST, take_kept};
    let any = |_: &u32| true;
    let mut spare: Spare<u32> = Spare::new();
    assert_eq!(spare.give(1, SCRATCH_CHUNK, u64::MAX), None);
    assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, false, any), None, "switched off: its own size only");
    assert_eq!(take_kept(&mut spare, 8 << 20, true, any), None, "only the small first chunk");
    assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, |&c| c != 1), None, "not a chunk of the other memory");
    assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((1, SCRATCH_CHUNK)));
    assert_eq!(spare.bytes, 0);
    // A kept small one is taken before a 4 MiB one.
    assert_eq!(spare.give(2, SCRATCH_CHUNK, u64::MAX), None);
    assert_eq!(spare.give(3, SCRATCH_FIRST, u64::MAX), None);
    assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((3, SCRATCH_FIRST)));
    assert_eq!(take_kept(&mut spare, SCRATCH_CHUNK, true, any), Some((2, SCRATCH_CHUNK)));
    assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), None);
}
