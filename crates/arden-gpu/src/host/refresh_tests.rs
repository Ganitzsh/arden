use super::Batch;
use crate::shadow::Shadow;
use std::sync::Arc;
use crate::memcalls::sys::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
    VirtualAlloc,
};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Title memory for the tests (never given back: copies of it stay in
/// the guards): write-watched, or a view of a section.
fn title(len: usize, view: bool) -> usize {
    // SAFETY: plain allocations.
    let at = unsafe {
        if view {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            // As the runtime tells of it.
            crate::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::title_memory_view(at, len, section as usize, 0);
            at
        } else {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
        }
    };
    assert_ne!(at, 0);
    at
}

/// Title memory of `blocks` pages in a placeholder, one view to a page,
/// and every fourth page not there: as a title that streams has it.
fn with_holes(blocks: usize) -> usize {
    use crate::memcalls::sys::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
        VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a placeholder and a section of our own.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            blocks * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(at, 0);
        let len = blocks * PAGE;
        let section =
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
        for block in (0..blocks).filter(|b| b % 4 != 3) {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            crate::title_memory_remapped(to, PAGE);
        }
        at
    }
}

fn memory(len: usize) -> *mut u8 {
    // SAFETY: a plain allocation.
    unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// One submission's asking at a time in this test process, as in the
/// layer (one thread prepares them): taken by [`submission`] and by the
/// tests that ask as a submission does themselves. (Without it, one
/// test's asking ended another's while a third thread of that one was
/// refreshing: 4 of 40 runs of these tests with `watch::`'s left a copy
/// behind, with every hold of pages, 1 of 40 holding all memory; none
/// in 60 of the test alone.)
fn one_submission() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Prepares as a submission does: one asking for all the ranges, the
/// refreshes in several flushes, the asking's end.
fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
    let _one = one_submission();
    let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
    crate::watch::ask_once(&asked);
    let mut batch = Batch::default();
    for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
        for (shadow, at, len) in part {
            batch.add(shadow, *at, *len);
        }
        batch.flush();
    }
    crate::watch::ask_once_end();
}

/// Time write-watched CPU refreshes on the host's submission path. The
/// wide case has 512 candidates per flush, of which one in eight changes.
/// The small case exercises the serial filter as a control.
#[test]
#[ignore = "benchmark; run in its own process"]
fn write_watched_submission_throughput() {
    const SPANS: usize = 4096;
    const WARM: usize = 8;
    const SAMPLES: usize = 64;
    let source = title(SPANS * PAGE, false);
    let copy = memory(SPANS * PAGE);
    assert!(!copy.is_null());
    let ranges: Vec<_> = (0..SPANS)
        .map(|i| {
            let start = source + i * PAGE;
            // SAFETY: this lies in the test's own host copy.
            let data = unsafe { copy.add(i * PAGE) };
            (Shadow::unbacked(start as u64, data, PAGE as u64, false), start, PAGE)
        })
        .collect();

    for (label, flushes) in [("wide", 8), ("small", 64)] {
        let mut samples = Vec::with_capacity(SAMPLES);
        for round in 0..WARM + SAMPLES {
            for (_, at, _) in ranges.iter().skip(round % 8).step_by(8) {
                // SAFETY: the test owns these bytes and all refresh workers
                // from the preceding submission have finished.
                unsafe { (*at as *mut u8).write_volatile((round + 1) as u8) };
            }
            let began = std::time::Instant::now();
            submission(&ranges, flushes);
            let took = began.elapsed().as_secs_f64() * 1000.0;
            if round >= WARM {
                samples.push(took);
            }
            for (i, &(_, at, _)) in ranges.iter().enumerate() {
                // SAFETY: both allocations are live and no worker is writing.
                unsafe { assert_eq!(copy.add(i * PAGE).read_volatile(), (at as *const u8).read_volatile()) };
            }
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{label}: {SPANS} spans, {flushes} flushes, {SAMPLES} submissions, median {:.3} ms, p95 {:.3} ms",
            samples[SAMPLES / 2],
            samples[(SAMPLES * 95).div_ceil(100) - 1]
        );
    }
}

/// A title write among a submission's steps ([`Batch::title_wrote`]): the
/// pending refresh of the copy it writes is done before it (that copy
/// holds the bytes of before the write), the pending refresh of another
/// copy is left for the next flush and gets the same bytes there, and a
/// refresh after the write gets what the write put.
#[test]
fn a_title_write_flushes_only_the_copies_it_writes() {
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    const LEN: usize = 4 * PAGE;
    let region = title(2 * LEN, false);
    let (a_at, b_at) = (region, region + LEN);
    let (a_data, b_data) = (memory(LEN), memory(LEN));
    let a = Shadow::unbacked(a_at as u64, a_data, LEN as u64, false);
    let b = Shadow::unbacked(b_at as u64, b_data, LEN as u64, false);
    // SAFETY (all blocks): the test's own title memory and copies; the
    // threads that refresh are done when a flush returns.
    let fill = |at: usize, byte: u8| unsafe { std::ptr::write_bytes(at as *mut u8, byte, LEN) };
    let held = |data: *mut u8| unsafe { std::slice::from_raw_parts(data, LEN).to_vec() };
    let title_bytes = |at: usize| unsafe { std::slice::from_raw_parts(at as *const u8, LEN).to_vec() };
    fill(a_at, 1);
    fill(b_at, 2);
    a.update(a_at, LEN);
    b.update(b_at, LEN);
    // The title writes both before it submits.
    fill(a_at, 3);
    fill(b_at, 4);
    crate::watch::ask_once(&[(a_at, a_at + LEN), (b_at, b_at + LEN)]);
    let mut batch = Batch::default();
    batch.add(&a, a_at, LEN);
    batch.add(&b, b_at, LEN);
    // A title buffer copy of the submission writes into `a`.
    let (dst, n) = (a_at + PAGE + 64, 256);
    batch.title_wrote(dst, n);
    assert_eq!(held(a_data), vec![3; LEN], "the refresh of the copy written is done before the write");
    if super::scoped_writes() {
        assert_eq!(held(b_data), vec![2; LEN], "the refresh of another copy stays pending");
        assert_eq!(batch.refreshes.len(), 1);
        assert_eq!(batch.index.get(&(Arc::as_ptr(&b) as usize)), Some(&0));
    }
    // The copy, as `Batch::flush_copy` makes it.
    unsafe { std::ptr::write_bytes(dst as *mut u8, 5, n) };
    crate::watch::wrote(dst, n);
    // A list after it reads `a`; the submission's last flush.
    batch.add(&a, a_at, LEN);
    batch.flush();
    crate::watch::ask_once_end();
    assert!(batch.refreshes.is_empty() && batch.index.is_empty());
    let mut a_now = vec![3; LEN];
    a_now[PAGE + 64..PAGE + 64 + n].fill(5);
    assert_eq!(title_bytes(a_at), a_now);
    assert_eq!(held(a_data), a_now, "the refresh after the write has what it put");
    assert_eq!(held(b_data), vec![4; LEN], "the pending refresh got the title's bytes at the last flush");
}

/// The same physical pages shown at two addresses: a title write through
/// one has the pending refresh of a copy of the other done before it
/// (else that refresh, left for later, read the write's bytes through the
/// other view).
#[test]
fn a_title_write_flushes_copies_of_its_pages_at_other_addresses() {
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    const LEN: usize = 4 * PAGE;
    // SAFETY: a section of the test's own, seen twice.
    let (first, second) = unsafe {
        let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, LEN as u32, std::ptr::null());
        let first = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
        let second = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
        assert!(first != 0 && second != 0);
        crate::title_memory_section(section as usize, LEN as u64, true);
        for at in [first, second] {
            crate::title_memory_remapped(at, LEN);
            crate::title_memory_view(at, LEN, section as usize, 0);
        }
        (first, second)
    };
    let (dst, n) = (first + PAGE + 64, 256);
    assert!(
        crate::watch::elsewhere_blocks(dst, n).contains(&(second + PAGE)),
        "the runtime's views name the written block at the other address"
    );
    let (a_data, b_data) = (memory(LEN), memory(LEN));
    let a = Shadow::unbacked(first as u64, a_data, LEN as u64, false);
    let b = Shadow::unbacked(second as u64, b_data, LEN as u64, false);
    // SAFETY (all blocks): the test's own views and copies.
    let held = |data: *mut u8| unsafe { std::slice::from_raw_parts(data, LEN).to_vec() };
    unsafe { std::ptr::write_bytes(first as *mut u8, 1, LEN) };
    a.update(first, LEN);
    b.update(second, LEN);
    unsafe { std::ptr::write_bytes(first as *mut u8, 3, LEN) };
    crate::watch::ask_once(&[(first, first + LEN), (second, second + LEN)]);
    let mut batch = Batch::default();
    batch.add(&a, first, LEN);
    batch.add(&b, second, LEN);
    batch.title_wrote_as(true, dst, n);
    assert!(batch.refreshes.is_empty(), "both copies show the written page");
    unsafe { std::ptr::write_bytes(dst as *mut u8, 5, n) };
    crate::watch::wrote(dst, n);
    batch.flush();
    crate::watch::ask_once_end();
    assert_eq!(held(a_data), vec![3; LEN]);
    assert_eq!(held(b_data), vec![3; LEN], "the copy of the other view holds the bytes of before the write");
    // (Both views stay, as the tests' title memory does: copies of it
    // stay in the guards.)
}

/// Random steps of submissions, each run twice from the same title bytes
/// on copies of their own: with every title write flushing all that is
/// pending and forgetting all ([`Batch::title_written`], as before), and
/// with [`Batch::title_wrote`]'s scoped flush and invalidation. Copies
/// refreshed ahead (`Batch::ahead`) stand in for a submission's refreshes
/// in front of its steps. Both end with the same bytes in every copy.
#[test]
fn scoped_title_writes_end_as_writes_that_flush_everything() {
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    const LEN: usize = 16 * PAGE;
    let region = title(LEN, false);
    // (Copies of parts of the region, some over one another.)
    let spans = [(0, 4 * PAGE), (4 * PAGE, 3 * PAGE + 100), (8 * PAGE + 50, 2 * PAGE), (10 * PAGE, 6 * PAGE), (2 * PAGE, 9 * PAGE)];
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    // SAFETY (all blocks): the test's own title memory and copies.
    let set = |at: usize, bytes: &[u8]| unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    let get = |at: usize, n: usize| unsafe { std::slice::from_raw_parts(at as *const u8, n).to_vec() };
    for round in 0..24 {
        // The steps of one submission: (refresh of copy, from, len) or
        // (title write at, bytes), and which copies stand refreshed ahead.
        enum S {
            Refresh(usize, usize, usize),
            Write(usize, Vec<u8>),
        }
        let start: Vec<u8> = (0..LEN).map(|_| random.below(256) as u8).collect();
        let ahead: Vec<bool> = spans.iter().map(|_| random.below(2) == 0).collect();
        let steps: Vec<S> = (0..24)
            .map(|_| {
                if random.below(3) == 0 {
                    let n = 1 + random.below(3000);
                    let at = random.below(LEN - n);
                    S::Write(at, (0..n).map(|_| random.below(256) as u8).collect())
                } else {
                    let c = random.below(spans.len());
                    let from = random.below(spans[c].1);
                    S::Refresh(c, from, 1 + random.below(spans[c].1 - from))
                }
            })
            .collect();
        let mut ends = Vec::new();
        for scoped in [false, true] {
            set(region, &start);
            let copies: Vec<(Arc<Shadow>, *mut u8)> = spans
                .iter()
                .map(|&(at, n)| {
                    let data = memory(n);
                    let shadow = Shadow::unbacked((region + at) as u64, data, n as u64, false);
                    shadow.update(region + at, n);
                    (shadow, data)
                })
                .collect();
            // What the title wrote before it submitted.
            for k in 0..4 {
                let at = region + random_at(round * 8 + k, LEN - 64);
                set(at, &[round as u8 ^ 0x5a; 64]);
            }
            crate::watch::ask_once(&[(region, region + LEN)]);
            let mut batch = Batch::default();
            for (c, (shadow, _)) in copies.iter().enumerate() {
                if ahead[c] {
                    let (at, n) = spans[c];
                    shadow.update(region + at, n);
                    batch.ahead.insert(Arc::as_ptr(shadow) as usize, (region + at, region + at + n));
                }
            }
            for step in &steps {
                match step {
                    S::Refresh(c, from, n) => batch.add(&copies[*c].0, region + spans[*c].0 + from, *n),
                    S::Write(at, bytes) => {
                        batch.title_wrote_as(scoped, region + at, bytes.len());
                        set(region + at, bytes);
                        crate::watch::wrote(region + at, bytes.len());
                    }
                }
            }
            batch.flush();
            crate::watch::ask_once_end();
            ends.push(copies.iter().zip(spans).map(|((_, data), (_, n))| get(*data as usize, n)).collect::<Vec<_>>());
        }
        assert!(ends[0] == ends[1], "round {round}: the copies differ");
    }
}

/// A place in `0..below` picked from `seed` alone (the same in both runs
/// of a round of [`scoped_title_writes_end_as_writes_that_flush_everything`]).
fn random_at(seed: usize, below: usize) -> usize {
    Random((seed as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) | 1).below(below)
}

/// Whatever is written where, by the title or by us, and whichever
/// copies (of both kinds of memory, over one another, none on a page
/// line) are refreshed in which ranges: a refreshed range holds what
/// title memory holds.
#[test]
fn refreshed_ranges_hold_title_memory() {
    // SAFETY (all blocks): title memory and copies of the test's own,
    // written by this thread and, in `Batch::flush`, by the threads that
    // refresh, which are done when it returns.
    let mut random = Random(0x1234_5678_9ABC_DEF1);
    const LEN: usize = 24 * PAGE;
    let regions = [title(LEN, false), title(LEN, true)];
    let mut copies = Vec::new();
    for &region in &regions {
        for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
            let data = memory(to - from);
            copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
        }
    }
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    for round in 0..600 {
        for _ in 0..random.below(4) {
            let at = regions[random.below(2)] + random.below(LEN - 64);
            let n = 1 + random.below(60);
            if random.below(3) == 0 {
                // What shaders wrote.
                let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                Shadow::put(at, &was, &now);
                assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                continue;
            }
            for i in 0..n {
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
        let mut ranges = Vec::new();
        for (shadow, _) in &copies {
            if random.below(3) == 0 {
                continue;
            }
            let (start, len) = shadow.span();
            let (start, len) = (start as usize, len as usize);
            // Often the range of the time before, as a list's is.
            let from = if random.below(2) == 0 { 0 } else { random.below(len) };
            let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
            ranges.push((shadow.clone(), start + from, n));
        }
        if ranges.is_empty() {
            continue;
        }
        let flushes = 1 + random.below(3);
        submission(&ranges, flushes);
        for (shadow, at, n) in &ranges {
            let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
            let start = shadow.span().0 as usize;
            let same = unsafe {
                std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
            };
            assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
        }
    }
}

/// A submission's asking beside other threads' askings, as the heaps'
/// thread and the helpers' texture refreshes ask while one is prepared:
/// copies of the same title memory refreshed by a submission on one
/// thread and one range at a time on another, while a third asks about
/// other memory without end. Whatever was written before a round, every
/// copy holds what title memory holds after it (an asking that forgot
/// pages another had not yet noted would leave one of them behind).
#[test]
fn askings_of_other_threads_beside_a_submission() {
    const LEN: usize = 32 * PAGE;
    let mut random = Random(0x2468_1357_ACE0_BDF9);
    let regions = [title(LEN, false), title(LEN, true)];
    let elsewhere = title(LEN, false);
    // SAFETY: the test's own memory.
    unsafe {
        for r in regions.into_iter().chain([elsewhere]) {
            std::ptr::write_bytes(r as *mut u8, 1, LEN);
        }
    }
    // The submission's copies, and the other thread's over the same
    // memory, cut elsewhere.
    let cut = |spans: &[(usize, usize)]| -> Vec<(Arc<Shadow>, *mut u8, usize, usize)> {
        regions
            .iter()
            .flat_map(|&region| {
                spans.iter().map(move |&(from, to)| {
                    let data = memory(to - from);
                    (Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data, region + from, to - from)
                })
            })
            .collect()
    };
    let ours = cut(&(0..8).map(|i| (i * 4 * PAGE, (i + 1) * 4 * PAGE)).collect::<Vec<_>>());
    let theirs = cut(&[(100, 6 * PAGE + 9), (6 * PAGE + 9, 19 * PAGE), (19 * PAGE, LEN - 3), (3 * PAGE, 4 * PAGE + 1)]);
    let ranges: Vec<(Arc<Shadow>, usize, usize)> = ours.iter().map(|c| (c.0.clone(), c.2, c.3)).collect();
    let same = |c: &(Arc<Shadow>, *mut u8, usize, usize)| unsafe {
        std::slice::from_raw_parts(c.2 as *const u8, c.3) == std::slice::from_raw_parts(c.1, c.3)
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    // Told to stop however the rounds end (a failed one too: the scope
    // would wait for it without end).
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    const ROUNDS: usize = 300;
    // (Raw pointers are the test's own memory, used by one thread at a time.)
    struct Sent<T>(T);
    unsafe impl<T> Send for Sent<T> {}
    unsafe impl<T> Sync for Sent<T> {}
    let theirs = Sent(theirs);
    std::thread::scope(|s| {
        // Without end, about memory no copy here holds.
        s.spawn(|| {
            let mut n = 0usize;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let at = elsewhere + (n * 7 % 31) * PAGE;
                // SAFETY: the test's own memory.
                unsafe { (at as *mut u8).write_volatile(n as u8) };
                let _ = crate::watch::writes(at, at + PAGE, false);
                n += 1;
            }
        });
        let _stop = Stop(&stop);
        for round in 0..ROUNDS {
            for _ in 0..1 + random.below(8) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                for i in 0..1 + random.below(60) {
                    // SAFETY: the test's own memory.
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            // One range at a time on another thread, beside the submission.
            std::thread::scope(|s| {
                let theirs = &theirs;
                s.spawn(move || {
                    for c in &theirs.0 {
                        c.0.update(c.2, c.3);
                    }
                });
                submission(&ranges, 1 + random.below(3));
            });
            for c in &ours {
                assert!(same(c), "round {round}: a copy the submission refreshed at {:#x}+{:#x} differs", c.2, c.3);
            }
            for c in &theirs.0 {
                assert!(same(c), "round {round}: a copy refreshed beside it at {:#x}+{:#x} differs", c.2, c.3);
            }
        }
    });
}

/// A copy in the card's memory, with the card's side and the sends to it
/// played by the test.
struct Carded {
    shadow: Arc<Shadow>,
    data: usize,
    start: usize,
    len: usize,
    /// The last send, the last send every fetch to come is behind, and
    /// the card's bytes: the queue's order is the order it is locked in.
    card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
    /// Whether a flight that writes it has not landed.
    flying: std::sync::atomic::AtomicBool,
    /// The dword of each eight its shaders write.
    class: usize,
}

impl Carded {
    fn new(start: usize, len: usize, class: usize) -> Carded {
        let data = memory(len);
        Carded {
            shadow: Shadow::unbacked(start as u64, data, len as u64, true),
            data: data as usize,
            start,
            len,
            card: std::sync::Mutex::new((0, 0, vec![0; len])),
            flying: std::sync::atomic::AtomicBool::new(false),
            class,
        }
    }

    /// What changed on the CPU's side goes up.
    fn send(&self) {
        let mut card = self.card.lock().unwrap();
        card.0 += 1;
        let (number, merged) = (card.0, card.1);
        for (a, b) in self.shadow.send_up(number, merged) {
            // SAFETY: the copy's bytes; nothing writes those that are to
            // go up.
            unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
        }
    }
}

/// Everything at once: the title writes its memory on two threads, the
/// submitting thread puts its bytes in under shader writes
/// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
/// the card's memory, one not), sends up what changed and declares what
/// the next flight's shaders write, and what flights wrote is landed
/// meanwhile (`crate::land`, beside the guards). When all of it stands
/// still and the copies are refreshed once more, each of them, and the
/// card's side of those that have one, hold what title memory holds, and
/// title memory what was written last.
///
/// Into the first copy shaders write besides through a view nobody
/// declared, words the title does not write: nothing that goes up ever
/// puts an older value over those.
///
/// (It fails in the first rounds if `landed_beside` notes nothing, or
/// only takes the block out of the guards' clean ones and leaves its bit,
/// or if a fault leaves the bit; in some thousand rounds,
/// `ARDEN_TEST_ROUNDS`, if what is landed is noted before it is in.)
#[test]
fn landings_title_writes_and_light_refreshes_at_once() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    assert!(crate::safecopy::on());
    const LEN: usize = 24 * PAGE;
    let rounds: usize = std::env::var("ARDEN_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    let region = title(LEN, true);
    let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
    let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
    let plain = {
        let (start, len) = (region + 700, LEN - 9000);
        let data = memory(len);
        (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
    };
    // What was last written so, by offset.
    let mut undeclared = std::collections::HashMap::new();
    let exact = std::env::var_os("ARDEN_SEND_CHANGED").is_some_and(|v| v != "0");
    let stop = AtomicBool::new(false);
    // Also when an assertion fails on one of the threads.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    // Held shared by who writes title memory, alone while it is looked at.
    let still = std::sync::RwLock::new(());
    let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, still) = (&stop, &still);
            s.spawn(move || {
                let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                let mut value = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    {
                        let _moving = still.read().unwrap();
                        for _ in 0..3 {
                            value += 1;
                            // Of each eight dwords, one a thread.
                            let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                            dword(at).store(value, Ordering::Relaxed);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        // Lands flights.
        {
            let (carded, stop) = (&carded, &stop);
            s.spawn(move || {
                let _stop = Stop(stop);
                while let Ok((which, ranges, value)) = flights.recv() {
                    let c = &carded[which];
                    // Fetched: the card's bytes, behind every send so far.
                    let (after, now) = {
                        let card = c.card.lock().unwrap();
                        (card.0, card.2.clone())
                    };
                    // By piece: 64 KiB of title memory.
                    let mut pieces = Vec::new();
                    for &(from, to) in &ranges {
                        let mut at = from;
                        while at < to {
                            let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                            pieces.push((at, next, now.as_ptr() as usize + at));
                            at = next;
                        }
                    }
                    let parts: Vec<_> = pieces.chunks(3).collect();
                    crate::land::each(parts.len(), &|i| {
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; each piece once.
                        unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                        notes.flush();
                    });
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            // (The next fetch may have brought more.)
                            assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                        }
                    }
                    let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                    c.shadow.copy_back_done(&done);
                    c.card.lock().unwrap().1 = after;
                    c.flying.store(false, Ordering::Release);
                }
            });
        }
        let _stop = Stop(&stop);
        let mut random = Random(0xABCD_EF01_2345_6789);
        let check = |round: usize, random: &mut Random, quiet: bool| {
            for c in &carded {
                if c.shadow.writes_pending() {
                    let mut runs = usize::MAX;
                    assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                }
            }
            let mut ranges = Vec::new();
            for (shadow, start, len) in
                carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
            {
                // All of it, or a part; often the same part.
                let (from, n) = match random.below(3) {
                    _ if quiet => (0, len),
                    0 => (0, len),
                    1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                    _ => {
                        let from = random.below(len / 4) * 4;
                        (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                    }
                };
                ranges.push((shadow.clone(), start + from, n));
            }
            submission(&ranges, 1 + random.below(3));
            carded.iter().for_each(Carded::send);
        };
        let mut value = 1u32;
        for round in 0..rounds {
            check(round, &mut random, false);
            if exact {
                let c = &carded[0];
                let mut card = c.card.lock().unwrap();
                for _ in 0..40 {
                    value += 1;
                    let at = random.below(LEN / 32) * 32 + 4 * 6;
                    card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                    undeclared.insert(at, value);
                }
            }
            // The flight of this submission: its shaders' writes.
            for (which, c) in carded.iter().enumerate() {
                if c.flying.swap(true, Ordering::Acquire) {
                    continue;
                }
                value += 1;
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let first = random.below(6) * PAGE / 2;
                for k in 0..2 {
                    let from = first + k * 9 * PAGE + 4 * random.below(9000);
                    let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                    if from < to {
                        ranges.push((from, to));
                    }
                }
                for &(from, to) in &ranges {
                    c.shadow.writing(c.start + from, to - from);
                }
                {
                    let mut card = c.card.lock().unwrap();
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                fly.send((which, ranges, value)).unwrap();
            }
            if round % 20 != 19 {
                continue;
            }
            // Still: no flight in the air, no title write.
            let _still = still.write().unwrap();
            while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                std::thread::yield_now();
            }
            check(round, &mut random, true);
            // SAFETY: the test's own memory, written by nobody now.
            let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
            let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
            for c in &carded {
                let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                let card = c.card.lock().unwrap();
                let mut side = card.2.clone();
                if c.class == carded[0].class {
                    // (They may have been landed meanwhile, by a flight
                    // that declared their range, and may not.)
                    for (&at, &value) in &undeclared {
                        let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                        assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                        side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                    }
                }
                assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
            }
            assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
        }
        drop(fly);
    });
}

/// The title's bytes put in under shader writes, for a copy of its big view heap
/// whose shader writes were declared as 40 ranges that overlap, with 12
/// pages written since. Run with `--ignored --nocapture`, and with
/// `ARDEN_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn bytes_under_overlapping_ranges() {
    const BIG: usize = 174 << 20;
    let big = title(BIG, true);
    // SAFETY (both): the test's own memory.
    unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
    let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    copy.update(big, BIG);
    copy.take_dirty();
    for i in 0..40 {
        copy.writing(big + i * 5920, BIG - i * 5920);
    }
    let mut best = f64::MAX;
    for round in 0..30 {
        for i in 0..12 {
            unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
        }
        let started = std::time::Instant::now();
        let mut runs = usize::MAX;
        assert!(!copy.merge_under_writes(big, BIG, &mut runs));
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
        copy.take_dirty();
    }
    println!("ARDEN_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
}

/// A range nothing wrote is known to be as it was, at its ends too, and
/// is so no more once something wrote it.
#[test]
fn unchanged_ranges_are_known() {
    for view in [false, true] {
        let region = title(8 * PAGE, view);
        // (A page read for the first time counts as written.)
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
        let data = memory(8 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
        // Ends in the middle of pages.
        let (at, len) = (region + 500, 5 * PAGE);
        let look = |expected: bool, what: &str| {
            let _one = one_submission();
            // The submission's one asking, which takes two ranges. (Again
            // if a submission of another test ended it.)
            let mut known = false;
            for _ in 0..100 {
                crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                known = copy.nothing_new(at, len);
                if known || !expected {
                    break;
                }
            }
            assert_eq!(known, expected, "view {view}: {what}");
            let copied = copy.update(at, len);
            crate::watch::ask_once_end();
            copied
        };
        assert_eq!(look(false, "never taken"), len);
        assert_eq!(look(true, "taken"), 0);
        assert_eq!(look(true, "taken"), 0);
        // SAFETY: the test's own memory.
        unsafe { ((region + 600) as *mut u8).write_volatile(1) };
        // (The kernel names the 4 KiB, the guards only the block.)
        assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
        assert_eq!(look(true, "taken again"), 0);
        // Outside the range, on its last page.
        // SAFETY: as above.
        unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
        assert_eq!(look(false, "written on its last page"), 500);
        // A longer range was never taken whole.
        assert!(!copy.nothing_new(region, 6 * PAGE));
    }
}

/// Of a copy in the card's memory only the dwords title memory changed go
/// up, and none beside them, not even between two in 64 bytes; a page
/// never taken goes up whole.
#[test]
fn only_what_differs_goes_up() {
    let region = title(4 * PAGE, true);
    let data = memory(4 * PAGE);
    let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
    copy.update(region, 4 * PAGE);
    assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
    // What the relay does: shader writes into title memory, and into the
    // CPU's side.
    crate::watch::landing(region + PAGE + 640, 64);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
        std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
    }
    copy.update(region, 4 * PAGE);
    let again = copy.take_dirty();
    // SAFETY: as above.
    unsafe {
        ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
        ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
        ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
        // The value that was there.
        ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
    }
    copy.update(region, 4 * PAGE);
    let written = copy.take_dirty();
    if std::env::var_os("ARDEN_SEND_CHANGED").is_some_and(|v| v != "0") {
        assert_eq!(again, []);
        assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
    } else {
        assert_eq!(again, [(PAGE, 2 * PAGE)]);
        assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
    }
    // SAFETY: as above.
    assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
}

/// The refreshes of a frame as run record-1 had them: 30 submissions, the
/// first with a copy for each of 4,400 ranges, the others with 60 and a
/// big copy that 55 landed pieces and 9 title writes opened, while a
/// thread lands what shaders wrote. Run with `--ignored --nocapture`,
/// and with `ARDEN_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn frame_of_refreshes() {
    let mut random = Random(0x9876_5432_1234_5671);
    const EACH: usize = 224 << 10;
    const BIG: usize = 174 << 20;
    let watched = title(3000 * EACH, false);
    // `ARDEN_BENCH_HOLES=0`: views without holes.
    let holes = std::env::var_os("ARDEN_BENCH_HOLES").is_none_or(|v| v != "0");
    let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
    let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
    let big = title(BIG, true);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
        for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
            std::ptr::write_bytes(at as *mut u8, 1, PAGE);
        }
        std::ptr::write_bytes(big as *mut u8, 1, BIG);
    }
    let mut small = Vec::new();
    for i in 0..4400 {
        let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
        let data = memory(EACH);
        // The range views read, not all of the copy.
        small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
    }
    let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
    // The same memory, as another copy: what is landed is landed through
    // it, and the refreshes are of the first.
    let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
    let (mut sum, mut landing) = (0.0, 0.0);
    const FRAMES: usize = 12;
    for frame in 0..FRAMES {
        let mut took = [0f64; 2];
        for i in 0..30 {
            // The title's writes, and the relay's beside the submission.
            for _ in 0..9 {
                let at = views + random.below(1400 * EACH / 8) * 8;
                if there(at) {
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
            }
            for _ in 0..60 {
                let at = watched + random.below(3000 * EACH / 8) * 8;
                // SAFETY: the test's own memory.
                unsafe { (at as *mut u64).write_volatile(frame as u64) };
            }
            let first = random.below(BIG / PAGE - 60);
            let lands = lands.clone();
            let land = std::thread::spawn(move || {
                let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                let started = std::time::Instant::now();
                for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                    let pieces: Vec<_> =
                        pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                    let mut notes = crate::land::Notes::default();
                    // SAFETY: the bytes of `now`; nothing else lands here.
                    unsafe { lands.land_card(&pieces, 0, &mut notes) };
                    notes.flush();
                }
                started.elapsed().as_secs_f64() * 1e3
            });
            let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                small.iter().cloned().chain([heap.clone()]).collect()
            } else {
                (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
            };
            let started = std::time::Instant::now();
            submission(&ranges, 3);
            took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
            let put = land.join().unwrap();
            if frame >= 2 {
                landing += put;
            }
            heap.0.take_dirty();
        }
        if frame >= 2 {
            sum += took[0] + took[1];
            for k in 0..2 {
                best[k] = best[k].min(took[k]);
                asking[k] += took[k];
            }
        }
    }
    println!(
        "ARDEN_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
         others {:.2} (best {:.2}); the landing thread's puts {:.2}",
        crate::watch::light(),
        sum / (FRAMES - 2) as f64,
        asking[0] / (FRAMES - 2) as f64,
        best[0],
        asking[1] / (FRAMES - 2) as f64,
        best[1],
        landing / (FRAMES - 2) as f64,
    );
    #[cfg(feature = "diagnostics")]
    println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
}

/// Snapshot-backed `Shadow::nothing_new_with`, `sift_spans`, and large
/// `Batch::flush` (`> 256` chunked path) agree with `Shadow::nothing_new`
/// across mixed watched, guarded, dirty, partial-page (`ranged`),
/// never-updated, and empty-clamped buffers, while reusing `Batch`
/// storage capacity.
#[test]
fn chunked_nothing_new_with_matches_individual() {
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    const STRIDE: usize = 3 * PAGE;
    let watched = title(4 * STRIDE, false);
    let views = title(4 * STRIDE, true);
    // SAFETY: fresh committed test allocations of 4 * STRIDE bytes each.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 0x11, 4 * STRIDE);
        std::ptr::write_bytes(views as *mut u8, 0x22, 4 * STRIDE);
    }

    // 0: watched clean whole-page
    // 1: watched clean partial-page (exercises folded `ranged`)
    // 2: watched dirty
    // 3: watched never-updated (`watched == 0`)
    // 4: guarded clean whole-page (`published` bits)
    // 5: guarded clean partial-page (`published` + folded `ranged`)
    // 6: guarded dirty
    // 7: watched empty clamped range (`from >= to`)
    let make = |base: usize, slot: usize| {
        let start = base + slot * STRIDE;
        let data = memory(STRIDE);
        (Shadow::unbacked(start as u64, data, STRIDE as u64, false), start, data)
    };
    let (w_clean, w_clean_at, _) = make(watched, 0);
    let (w_part, w_part_at, _) = make(watched, 1);
    let (w_dirty, w_dirty_at, w_dirty_data) = make(watched, 2);
    let (w_fresh, w_fresh_at, _) = make(watched, 3);
    let (g_clean, g_clean_at, _) = make(views, 0);
    let (g_part, g_part_at, _) = make(views, 1);
    let (g_dirty, g_dirty_at, g_dirty_data) = make(views, 2);
    let (w_empty, w_empty_at, _) = make(watched, 0);

    let entries: Vec<(Arc<Shadow>, usize, usize)> = vec![
        (w_clean.clone(), w_clean_at, w_clean_at + 2 * PAGE),
        (w_part.clone(), w_part_at + 1234, w_part_at + 2 * PAGE + 567),
        (w_dirty.clone(), w_dirty_at, w_dirty_at + 2 * PAGE),
        (w_fresh.clone(), w_fresh_at, w_fresh_at + PAGE),
        (g_clean.clone(), g_clean_at, g_clean_at + 2 * PAGE),
        (g_part.clone(), g_part_at + 4000, g_part_at + 2 * PAGE + 123),
        (g_dirty.clone(), g_dirty_at, g_dirty_at + 2 * PAGE),
        (w_empty.clone(), w_empty_at + STRIDE, w_empty_at + STRIDE + 64),
    ];

    // Establish initial clean/partial/guarded states except `w_fresh`.
    for (i, (shadow, from, to)) in entries.iter().enumerate() {
        if i != 3 {
            shadow.update(*from, *to - *from);
        }
    }
    // Second pass on guarded copies so their pages are published after first guard.
    for &i in &[4, 5, 6] {
        let (shadow, from, to) = &entries[i];
        shadow.update(*from, *to - *from);
    }

    // Dirty one watched buffer and one guarded buffer after initial copy.
    // SAFETY: committed test memory owned by this test.
    unsafe {
        ((w_dirty_at + PAGE + 16) as *mut u32).write_volatile(0xCAFE_BABE);
        ((g_dirty_at + PAGE + 32) as *mut u32).write_volatile(0xDEAD_BEEF);
    }

    let ask_ranges: Vec<(usize, usize)> = entries.iter().map(|&(_, from, to)| (from, to)).collect();
    crate::watch::ask_once(&ask_ranges);

    let expected: Vec<bool> = entries.iter().map(|(s, from, to)| s.nothing_new(*from, *to - *from)).collect();
    assert_eq!(
        expected,
        [true, true, false, false, true, true, false, true],
        "unexpected baseline nothing_new classification: {expected:?}"
    );

    let mut ahead_snap = Vec::new();
    crate::watch::ahead_snapshot_into(&mut ahead_snap);
    let with_snap: Vec<bool> =
        entries.iter().map(|(s, from, to)| s.nothing_new_with(&ahead_snap, *from, *to - *from)).collect();
    assert_eq!(with_snap, expected, "nothing_new_with diverged from Shadow::nothing_new");

    // Verify `sift_spans` keeps the exact same dirty subset in order.
    let sifted = super::sift_spans(entries.clone(), &ahead_snap);
    let kept_ptrs: Vec<usize> = sifted.iter().map(|e| Arc::as_ptr(&e.0) as usize).collect();
    let expected_dirty_ptrs: Vec<usize> = entries
        .iter()
        .zip(&expected)
        .filter(|(_, same)| !**same)
        .map(|(e, _)| Arc::as_ptr(&e.0) as usize)
        .collect();
    assert_eq!(kept_ptrs, expected_dirty_ptrs);

    // Verify `Batch::flush` across > 256 items (64-item chunked path) updates
    // both dirty buffers cleanly and keeps `self.refreshes` capacity.
    let mut batch = Batch::default();
    for _ in 0..40 {
        batch.refreshes.extend(entries.iter().cloned());
    }
    assert!(batch.refreshes.len() > 256);
    let cap_before = batch.refreshes.capacity();
    batch.flush();
    assert!(batch.refreshes.is_empty());
    assert!(batch.refreshes.capacity() >= cap_before, "Batch::flush dropped refreshes capacity");

    // SAFETY: reading host copy memory allocated for this test.
    let got_watched = unsafe { (w_dirty_data.add(PAGE + 16) as *const u32).read() };
    let got_guarded = unsafe { (g_dirty_data.add(PAGE + 32) as *const u32).read() };
    assert_eq!(got_watched, 0xCAFE_BABE, "chunked flush did not update dirty watched copy");
    assert_eq!(got_guarded, 0xDEAD_BEEF, "chunked flush did not update dirty guarded copy");

    crate::watch::ask_once_end();
}

/// `Batch::refresh_front_spans` records every span in `self.ahead`, skips
/// clean spans without cloning `Arc<Shadow>`, reuses `front_dirty`
/// capacity, updates dirty watched/guarded buffers, and refreshes `due`
/// items alongside buffer copies (both empty and non-empty `due`).
#[test]
fn refresh_front_zero_arc_matches_and_runs_due() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    const STRIDE: usize = 2 * PAGE;
    let watched = title(4 * STRIDE, false);
    let views = title(4 * STRIDE, true);
    // SAFETY: fresh committed test allocations of 4 * STRIDE bytes each.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 0x33, 4 * STRIDE);
        std::ptr::write_bytes(views as *mut u8, 0x44, 4 * STRIDE);
    }

    let make = |base: usize, slot: usize| {
        let start = base + slot * STRIDE;
        let data = memory(STRIDE);
        let s = Shadow::unbacked(start as u64, data, STRIDE as u64, false);
        s.update(start, STRIDE);
        (s, start, start + STRIDE, data)
    };
    let mut copies = Vec::new();
    for slot in 0..4 {
        copies.push(make(watched, slot));
    }
    for slot in 0..4 {
        let entry = make(views, slot);
        // Second pass publishes guarded view pages.
        entry.0.update(entry.1, STRIDE);
        copies.push(entry);
    }

    let mut batch = Batch::default();
    for (i, (s, from, to, _)) in copies.iter().enumerate() {
        let key = Arc::as_ptr(s) as usize;
        batch.spans_at.insert(key, i);
        batch.spans.push((s.clone(), *from, *to));
    }

    // Dirty 1 watched copy (index 1) and 1 guarded copy (index 5).
    // SAFETY: committed test memory owned by this test.
    unsafe {
        ((copies[1].1 + 64) as *mut u32).write_volatile(0x1122_3344);
        ((copies[5].1 + 96) as *mut u32).write_volatile(0x5566_7788);
    }
    let ask_ranges: Vec<(usize, usize)> = copies.iter().map(|&(_, from, to, _)| (from, to)).collect();
    crate::watch::ask_once(&ask_ranges);

    // Verify `sift_indexed` keeps only the 2 dirty indices.
    let mut ahead_snap = Vec::new();
    crate::watch::ahead_snapshot_into(&mut ahead_snap);
    let mut indexed: Vec<(usize, usize, usize)> =
        copies.iter().enumerate().map(|(i, &(_, from, to, _))| (i, from, to)).collect();
    super::sift_indexed(&mut indexed, &batch.spans, &ahead_snap);
    let dirty_indices: Vec<usize> = indexed.iter().map(|&(i, _, _)| i).collect();
    assert_eq!(dirty_indices, [1, 5], "sift_indexed kept wrong dirty subset");

    // Pass 1: empty `due`, mixed clean + dirty spans.
    let counts_before: Vec<usize> = copies.iter().map(|(s, ..)| Arc::strong_count(s)).collect();
    for (s, from, to, _) in &copies {
        batch.front_spans.push((Arc::as_ptr(s) as usize, *from, *to));
    }
    batch.refresh_front_spans::<()>(&mut [], |_| 0, &|_| {});
    let counts_after: Vec<usize> = copies.iter().map(|(s, ..)| Arc::strong_count(s)).collect();
    assert_eq!(counts_after, counts_before, "refresh_front_spans leaked Arc<Shadow> references");
    assert_eq!(batch.ahead.len(), copies.len(), "self.ahead must record clean and dirty spans alike");
    assert_eq!(batch.front_dirty.len(), 2, "only dirty spans should enter front_dirty");
    let dirty_cap = batch.front_dirty.capacity();
    assert!(dirty_cap >= 2);
    // Subsequent `Batch::add` for any span covered by `self.ahead` must be skipped.
    for (s, from, to, _) in &copies {
        batch.add(s, *from, *to - *from);
    }
    assert!(batch.refreshes.is_empty(), "Batch::add did not skip spans recorded in self.ahead");

    // SAFETY: reading host copy memory owned by this test.
    assert_eq!(unsafe { (copies[1].3.add(64) as *const u32).read() }, 0x1122_3344);
    assert_eq!(unsafe { (copies[5].3.add(96) as *const u32).read() }, 0x5566_7788);
    crate::watch::ask_once_end();

    // Pass 2: non-empty `due` alongside dirty watched + guarded spans.
    // SAFETY: committed test memory owned by this test.
    unsafe {
        ((copies[2].1 + 128) as *mut u32).write_volatile(0xAABB_CCDD);
        ((copies[6].1 + 160) as *mut u32).write_volatile(0xEEFF_0011);
    }
    crate::watch::ask_once(&ask_ranges);
    batch.ahead.clear();
    for (s, from, to, _) in &copies {
        batch.front_spans.push((Arc::as_ptr(s) as usize, *from, *to));
    }
    let mut fake_due: Vec<(usize, AtomicUsize)> =
        (0..5).map(|i| ((i + 1) * 4096, AtomicUsize::new(0))).collect();
    batch.refresh_front_spans(&mut fake_due, |d| d.0, &|d| {
        d.1.fetch_add(1, Ordering::Relaxed);
    });
    assert!(batch.front_dirty.capacity() >= dirty_cap, "front_dirty capacity was not reused");
    for (i, (_, hits)) in fake_due.iter().enumerate() {
        assert_eq!(hits.load(Ordering::Relaxed), 1, "due item {i} was not refreshed exactly once");
    }
    // SAFETY: reading host copy memory owned by this test.
    assert_eq!(unsafe { (copies[2].3.add(128) as *const u32).read() }, 0xAABB_CCDD);
    assert_eq!(unsafe { (copies[6].3.add(160) as *const u32).read() }, 0xEEFF_0011);

    crate::watch::ask_once_end();
}

/// Synthetic `Batch::refresh_front_spans` microbenchmark: 30 submissions
/// per frame × 200 spans per submission (6,000 spans/frame), ~83% clean
/// no-op spans and ~17% dirty spans, across 40 frames (5 warmup + 35
/// measured).
#[test]
#[ignore]
fn frame_of_refresh_front() {
    let _view = crate::watch::one_view_test();
    let _one = one_submission();
    let mut random = Random(0x1357_2468_9ACE_BDF1);
    const TOTAL: usize = 1000;
    const WATCHED: usize = 600;
    const VIEWS: usize = TOTAL - WATCHED;
    const EACH: usize = PAGE;
    const SUBS: usize = 30;
    const SPANS_PER_SUB: usize = 200;
    const DIRTY_PER_SUB: usize = 34; // ~17% dirty, ~83% clean no-op
    const WARMUP: usize = 5;
    const FRAMES: usize = 40;

    let watched = title(WATCHED * EACH, false);
    let views = title(VIEWS * EACH, true);
    // SAFETY: fresh committed test memory owned by this test.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 0x11, WATCHED * EACH);
        std::ptr::write_bytes(views as *mut u8, 0x22, VIEWS * EACH);
    }

    let mut copies: Vec<(Arc<Shadow>, usize, usize)> = Vec::with_capacity(TOTAL);
    for i in 0..TOTAL {
        let at = if i < WATCHED { watched + i * EACH } else { views + (i - WATCHED) * EACH };
        let data = memory(EACH);
        let s = Shadow::unbacked(at as u64, data, EACH as u64, false);
        s.update(at, EACH);
        if i >= WATCHED {
            // Publish guarded view pages after initial guard.
            s.update(at, EACH);
        }
        copies.push((s, at, at + EACH));
    }

    let mut batch = Batch::default();
    for (i, (s, from, to)) in copies.iter().enumerate() {
        let key = Arc::as_ptr(s) as usize;
        batch.spans_at.insert(key, i);
        batch.spans.push((s.clone(), *from, *to));
    }
    let ask_ranges: Vec<(usize, usize)> = copies.iter().map(|&(_, from, to)| (from, to)).collect();

    let mut sum_ms = 0.0f64;
    let mut best_ms = f64::MAX;
    let mut clean_sum_ms = 0.0f64;
    for frame in 0..FRAMES {
        let mut frame_ms = 0.0f64;
        let mut clean_ms = 0.0f64;
        for sub in 0..SUBS {
            let base = (sub * 31 + frame * 17) % TOTAL;
            // Dirty ~17% of the submission's 200 spans.
            for d in 0..DIRTY_PER_SUB {
                let idx = (base + d * 5) % TOTAL;
                let at = copies[idx].1 + random.below(EACH / 8) * 8;
                // SAFETY: committed test memory owned by this test.
                unsafe { (at as *mut u64).write_volatile((frame * SUBS + sub) as u64) };
            }
            crate::watch::ask_once(&ask_ranges);
            batch.ahead.clear();
            batch.front_spans.clear();
            for k in 0..SPANS_PER_SUB {
                let idx = (base + k) % TOTAL;
                let (ref s, from, to) = copies[idx];
                batch.front_spans.push((Arc::as_ptr(s) as usize, from, to));
            }
            let t0 = std::time::Instant::now();
            batch.refresh_front_spans::<()>(&mut [], |_| 0, &|_| {});
            frame_ms += t0.elapsed().as_secs_f64() * 1e3;

            // Pure 100%-no-op pass (all 200 spans already clean under `ask_once`).
            batch.ahead.clear();
            batch.front_spans.clear();
            for k in 0..SPANS_PER_SUB {
                let idx = (base + k) % TOTAL;
                let (ref s, from, to) = copies[idx];
                batch.front_spans.push((Arc::as_ptr(s) as usize, from, to));
            }
            let t1 = std::time::Instant::now();
            batch.refresh_front_spans::<()>(&mut [], |_| 0, &|_| {});
            clean_ms += t1.elapsed().as_secs_f64() * 1e3;

            crate::watch::ask_once_end();
        }
        if frame >= WARMUP {
            sum_ms += frame_ms;
            best_ms = best_ms.min(frame_ms);
            clean_sum_ms += clean_ms;
        }
    }
    let measured = (FRAMES - WARMUP) as f64;
    println!(
        "refresh_front (6000 spans/frame, 83% noop): {:.3} ms/frame mean (best {:.3} ms); 100%-noop pass: {:.3} ms/frame",
        sum_ms / measured,
        best_ms,
        clean_sum_ms / measured,
    );
}
