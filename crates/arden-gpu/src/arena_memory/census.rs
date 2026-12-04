//! `ARDEN_ARENA_CENSUS=1` (off by default): what the old path does for the
//! title's memory a frame, by 64 KiB page, below and above 4 GiB. It counts
//! and logs; nothing is decided from it.
//!
//! Why: the next step of the arena (`ARENA-WORK.md`, workstream 2) is memory
//! above 4 GiB held by page and brought up to date once per submission,
//! where today every draw asks for the ranges it reads (`Shadow::refresh_as`)
//! and the submitting thread copies them (the refreshes: 4.2 ms a frame OFF
//! and 8.2 ON in the supervisor's runs of 12-03; root views alone are 21,000
//! binds a frame, `bind.roots` 67 ms over the list threads). Whether a page
//! copy can take their place depends on numbers no line gave: how many pages
//! the reads touch a frame, how many of them the refreshes copy into, and how
//! many bytes, against 64 KiB a page.
//!
//! Per frame, each of below and above 4 GiB:
//! - asked: pages and bytes refreshes were asked for (every `refresh_as`);
//! - copied: pages and bytes the flushes copied (`Shadow::update`);
//! - roots: pages root views were bound in (`draw.rs`).
//! - taken: pages and bytes the refreshes' copies really took, run by run
//!   (`Shadow::take`; copied above counts each refreshed range whole).
//!
//! Written every frame: pages taken in each of the last [`HOT_FRAMES`]
//! frames, which the title's CPU writes as often as there are frames. They
//! are what the next step would hold in place above 4 GiB (a view of the
//! page pool's section of ours, opened as a heap, as the port does below
//! 4 GiB), and what decides it: the supervisor's question of 12-03, how many
//! of the bytes refreshed above 4 GiB lie in them, and how much the card
//! reads of them a frame, because in place every such read crosses the bus
//! (the port's run on KyleS98's PC: 7.6 ms less submission, but 23 fps in
//! the world, the card reading over the bus; and on this PC the card is a
//! partial limit on the drive). The card's reads are not seen here; what
//! is: the bytes the draws ask to be refreshed over those pages (a draw
//! asks for the range it binds, so an upper bound of what it reads, before
//! the card's caches) and the root views bound in them. The line also
//! says which sections of the page pool hold them now, with the span of
//! section a view of ours would have to show (and lock while the heap
//! stands), and the pages in no view. And of the pages bound as root
//! views (arena-shader's census of 12-03: 7,150-8,041 a frame for the mesh
//! stage, all above 4 GiB and all in windows of loose memory, the title's
//! vertex and attribute streams), how many the copies took in the same
//! frame: how much of what the card reads by address the CPU rewrites.
//!
//! The pages are an atomic bit a page (64 GiB of title memory: 1,048,576
//! pages, 128 KiB a set); each frame they are counted and cleared by the
//! first call of the next frame. A set or a count racing with the clearing
//! moves a page by one frame: it is a census.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Pages of title memory the census follows (up to 64 GiB).
const PAGES: usize = 1 << 20;
/// The first page above 4 GiB.
const HIGH: usize = 1 << 16;
const WORDS: usize = PAGES / 64;

/// The kinds counted.
pub(crate) const ASKED: usize = 0;
pub(crate) const COPIED: usize = 1;
pub(crate) const ROOTS: usize = 2;
pub(crate) const TAKEN: usize = 3;
const KINDS: usize = 4;
const NAMES: [&str; KINDS] = ["asked to be refreshed", "copied by the refreshes", "bound as root views", "taken by the copies run by run"];

/// Frames running a page must be taken in to count as written every frame.
const HOT_FRAMES: u8 = 8;

struct Census {
    pages: Vec<[AtomicU64; KINDS]>,
    /// This frame's bytes (asked, copied) below and above 4 GiB, and calls.
    bytes: [[AtomicU64; 2]; KINDS],
    calls: [[AtomicU64; 2]; KINDS],
    /// This frame's nanoseconds in the asks, below and above 4 GiB (all
    /// threads; [`asked`]).
    nanos: [AtomicU64; 2],
    /// Pages written every frame as of the last frame's end: taken in each
    /// of the last [`HOT_FRAMES`] frames (a bit a page; set by [`Census::roll`]).
    hot: Vec<AtomicU64>,
    /// This frame's bytes and calls of each kind over pages in `hot` (bytes
    /// in the share of the range they hold).
    hot_bytes: [[AtomicU64; 2]; KINDS],
    hot_calls: [[AtomicU64; 2]; KINDS],
    /// This frame's bytes taken in views of the page pool.
    pool: [AtomicU64; 2],
    /// Frames running each page was taken in; the roll's alone.
    runs: std::sync::Mutex<Runs>,
    /// Sums over frames since the last line: pages, bytes, calls.
    sums: std::sync::Mutex<Sums>,
    frame: AtomicU64,
}

#[derive(Default)]
struct Sums {
    frames: u64,
    pages: [[u64; 2]; KINDS],
    bytes: [[u64; 2]; KINDS],
    calls: [[u64; 2]; KINDS],
    nanos: [u64; 2],
    /// Most pages in one frame.
    most: [[u64; 2]; KINDS],
    hot_pages: [u64; 2],
    hot_most: [u64; 2],
    hot_bytes: [[u64; 2]; KINDS],
    hot_calls: [[u64; 2]; KINDS],
    pool: [u64; 2],
    /// Pages bound as root views and taken by the copies in one frame.
    roots_taken: [u64; 2],
    from: u64,
}

struct Runs {
    /// By page: frames running it was taken in, up to 255.
    run: Vec<u8>,
    /// By word: pages whose run is not 0 (those taken last frame).
    live: Vec<u64>,
    /// By word: this frame's pages taken (a buffer kept between frames).
    taken: Vec<u64>,
}

fn census() -> Option<&'static Census> {
    static ON: OnceLock<Option<Census>> = OnceLock::new();
    ON.get_or_init(|| {
        if std::env::var_os("ARDEN_ARENA_CENSUS").is_none_or(|v| v != "1") {
            return None;
        }
        tracing::info!("arena census (ARDEN_ARENA_CENSUS=1): the old path's refreshes and root views by 64 KiB page, below and above 4 GiB, a line every 600 frames");
        Some(Census::new())
    })
    .as_ref()
}

/// Whether the census is on (a hook that times itself asks first).
pub(crate) fn on() -> bool {
    census().is_some()
}

/// An ask of `[address, address + len)` that began at `began` is over
/// (`Shadow::refresh_as`, timed whole, the forwarding to windows it took
/// the place of within it).
pub(crate) fn asked(address: u64, len: u64, began: std::time::Instant) {
    let Some(c) = census() else { return };
    let ns = began.elapsed().as_nanos() as u64;
    c.roll();
    c.mark(ASKED, address, len, len);
    c.nanos[usize::from(address >> 32 != 0)].fetch_add(ns, Relaxed);
}

/// `[address, address + len)` was `kind` (one of [`ASKED`], [`COPIED`],
/// [`ROOTS`]); `bytes`: what is counted of it (0 for root views).
pub(crate) fn note(kind: usize, address: u64, len: u64, bytes: u64) {
    let Some(c) = census() else { return };
    c.roll();
    c.mark(kind, address, len, bytes);
    if kind == TAKEN && crate::inplace::view_span(address as usize, true).is_some() {
        c.pool[usize::from(address >> 32 != 0)].fetch_add(bytes, Relaxed);
    }
}

impl Census {
    fn new() -> Census {
        Census {
            pages: (0..WORDS).map(|_| [const { AtomicU64::new(0) }; KINDS]).collect(),
            bytes: [const { [const { AtomicU64::new(0) }; 2] }; KINDS],
            calls: [const { [const { AtomicU64::new(0) }; 2] }; KINDS],
            nanos: [const { AtomicU64::new(0) }; 2],
            hot: (0..WORDS).map(|_| AtomicU64::new(0)).collect(),
            hot_bytes: [const { [const { AtomicU64::new(0) }; 2] }; KINDS],
            hot_calls: [const { [const { AtomicU64::new(0) }; 2] }; KINDS],
            pool: [const { AtomicU64::new(0) }; 2],
            runs: std::sync::Mutex::new(Runs { run: vec![0; PAGES], live: vec![0; WORDS], taken: vec![0; WORDS] }),
            sums: std::sync::Mutex::new(Sums::default()),
            frame: AtomicU64::new(u64::MAX),
        }
    }

    fn mark(&self, kind: usize, address: u64, len: u64, bytes: u64) {
        let first = (address >> 16) as usize;
        if first >= PAGES {
            return;
        }
        let last = (address.saturating_add(len.max(1) - 1) >> 16).min(PAGES as u64 - 1) as usize;
        let side = usize::from(first >= HIGH);
        self.bytes[kind][side].fetch_add(bytes, Relaxed);
        self.calls[kind][side].fetch_add(1, Relaxed);
        let mut hot = 0u64;
        let mut page = first;
        while page <= last {
            let (word, bit) = (page / 64, page % 64);
            let end = (word * 64 + 63).min(last);
            let mask = if end - page == 63 { u64::MAX } else { ((1u64 << (end - page + 1)) - 1) << bit };
            let w = &self.pages[word][kind];
            if w.load(Relaxed) & mask != mask {
                w.fetch_or(mask, Relaxed);
            }
            hot += u64::from((self.hot[word].load(Relaxed) & mask).count_ones());
            page = end + 1;
        }
        if hot != 0 {
            // The bytes of the range in hot pages: whole pages, less what of
            // the first and last lies before and after the range.
            let is_hot = |page: usize| self.hot[page / 64].load(Relaxed) >> (page % 64) & 1 == 1;
            let end = address.saturating_add(len.max(1)).min((PAGES as u64) << 16);
            let mut over = hot << 16;
            if is_hot(first) {
                over -= address & 0xffff;
            }
            if is_hot(last) {
                over -= ((last as u64 + 1) << 16) - end;
            }
            let len = end - address;
            let share = if bytes == len { over } else { (u128::from(bytes) * u128::from(over) / u128::from(len.max(1))) as u64 };
            self.hot_bytes[kind][side].fetch_add(share, Relaxed);
            self.hot_calls[kind][side].fetch_add(1, Relaxed);
        }
    }

    /// A frame's pages taken (`taken`, by word) age the runs; `hot` is set
    /// to the pages taken in each of the last [`HOT_FRAMES`] frames.
    /// Returns how many there are below and above 4 GiB.
    fn age(&self, runs: &mut Runs) -> [u64; 2] {
        let mut count = [0u64; 2];
        let Runs { run, live, taken } = runs;
        for (i, (&t, live)) in taken.iter().zip(live.iter_mut()).enumerate() {
            let mut bits = t | *live;
            if bits == 0 {
                continue;
            }
            let mut hot = 0u64;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let r = &mut run[i * 64 + bit];
                *r = if t >> bit & 1 == 1 { r.saturating_add(1) } else { 0 };
                if *r >= HOT_FRAMES {
                    hot |= 1 << bit;
                }
            }
            *live = t;
            self.hot[i].store(hot, Relaxed);
            count[usize::from(i * 64 >= HIGH)] += u64::from(hot.count_ones());
        }
        count
    }

    /// Of the pages written every frame above 4 GiB, by section of the page
    /// pool: pages, and the span of section offsets they lie in, most pages
    /// first; and the pages in no view of it.
    fn held_by_section(&self) -> (Vec<(usize, u64, u64, u64)>, u64) {
        let mut pages = Vec::new();
        for (i, w) in self.hot.iter().enumerate().skip(HIGH / 64) {
            let mut bits = w.load(Relaxed);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                pages.push((i * 64 + bit) << 16);
            }
        }
        let mut sections: std::collections::BTreeMap<usize, (u64, u64, u64)> = std::collections::BTreeMap::new();
        let mut none = 0;
        for at in crate::inplace::sections_at(&pages) {
            match at {
                Some((section, offset)) => {
                    let s = sections.entry(section).or_insert((0, u64::MAX, 0));
                    s.0 += 1;
                    s.1 = s.1.min(offset);
                    s.2 = s.2.max(offset + (1 << 16));
                }
                None => none += 1,
            }
        }
        let mut by: Vec<(usize, u64, u64, u64)> = sections.into_iter().map(|(s, (n, lo, hi))| (s, n, hi - lo, crate::inplace::section_bytes(s).unwrap_or(0))).collect();
        by.sort_by_key(|b| std::cmp::Reverse(b.1));
        (by, none)
    }

    /// The pages marked of each kind, below and above 4 GiB; cleared. The
    /// pages [`TAKEN`] are left in `taken`, by word.
    /// Also the pages bound as root views that were taken too.
    fn take_pages(&self, taken: &mut [u64]) -> ([[u64; 2]; KINDS], [u64; 2]) {
        let mut pages = [[0u64; 2]; KINDS];
        let mut roots_taken = [0u64; 2];
        for (i, words) in self.pages.iter().enumerate() {
            let side = usize::from(i * 64 >= HIGH);
            let mut got = [0u64; KINDS];
            for (kind, w) in words.iter().enumerate() {
                if w.load(Relaxed) != 0 {
                    got[kind] = w.swap(0, Relaxed);
                    pages[kind][side] += u64::from(got[kind].count_ones());
                }
            }
            taken[i] = got[TAKEN];
            roots_taken[side] += u64::from((got[ROOTS] & got[TAKEN]).count_ones());
        }
        (pages, roots_taken)
    }

    /// The first call of a new frame counts and clears the last one's.
    fn roll(&self) {
        let now = crate::frame::current();
        let was = self.frame.load(Relaxed);
        if was == now || self.frame.compare_exchange(was, now, Relaxed, Relaxed).is_err() {
            return;
        }
        if was == u64::MAX {
            return;
        }
        let (pages, roots_taken, hot) = {
            let mut runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
            let mut taken = std::mem::take(&mut runs.taken);
            let (pages, roots_taken) = self.take_pages(&mut taken);
            runs.taken = taken;
            (pages, roots_taken, self.age(&mut runs))
        };
        let mut s = self.sums.lock().unwrap_or_else(|e| e.into_inner());
        if s.frames == 0 {
            s.from = was;
        }
        s.frames += 1;
        for side in 0..2 {
            s.nanos[side] += self.nanos[side].swap(0, Relaxed);
            s.pool[side] += self.pool[side].swap(0, Relaxed);
            s.hot_pages[side] += hot[side];
            s.hot_most[side] = s.hot_most[side].max(hot[side]);
            s.roots_taken[side] += roots_taken[side];
        }
        for kind in 0..KINDS {
            for side in 0..2 {
                s.pages[kind][side] += pages[kind][side];
                s.most[kind][side] = s.most[kind][side].max(pages[kind][side]);
                s.bytes[kind][side] += self.bytes[kind][side].swap(0, Relaxed);
                s.calls[kind][side] += self.calls[kind][side].swap(0, Relaxed);
                s.hot_bytes[kind][side] += self.hot_bytes[kind][side].swap(0, Relaxed);
                s.hot_calls[kind][side] += self.hot_calls[kind][side].swap(0, Relaxed);
            }
        }
        if s.frames >= 600 {
            let mut line = s.line();
            line.push_str(&held_text(self.held_by_section()));
            *s = Sums::default();
            drop(s);
            tracing::info!("{line}");
        }
    }
}

impl Sums {
    fn line(&self) -> String {
        use std::fmt::Write;
        let f = self.frames.max(1) as f64;
        let mut line = format!(
            "arena census (ARDEN_ARENA_CENSUS=1), per frame over {} frames from {}: {:.2} ms in the asks below 4 GiB, {:.2} above (all threads);",
            self.frames,
            self.from,
            self.nanos[0] as f64 / f / 1e6,
            self.nanos[1] as f64 / f / 1e6,
        );
        for kind in 0..KINDS {
            for (side, name) in [(0, "below 4 GiB"), (1, "above")] {
                let _ = write!(
                    line,
                    " {} {name}: {:.0} calls, {:.0} pages ({:.1} MB as whole pages; most {} in a frame), {:.2} MB;",
                    NAMES[kind],
                    self.calls[kind][side] as f64 / f,
                    self.pages[kind][side] as f64 / f,
                    self.pages[kind][side] as f64 / f / 16.0,
                    self.most[kind][side],
                    self.bytes[kind][side] as f64 / f / f64::from(1 << 20),
                );
            }
        }
        let mb = |b: u64| b as f64 / f / f64::from(1 << 20);
        let _ = write!(
            line,
            " taken in views of the page pool: below 4 GiB {:.2} MB, above {:.2}; written every frame (taken in each of the last {HOT_FRAMES} frames) above 4 GiB: {:.0} pages ({:.1} MB; most {} in a frame), of them refreshed {:.2} MB as ranges and {:.2} MB taken ({:.0} copies), asked {:.2} MB in {:.0} asks (what the draws bind there: an upper bound of what the card reads), {:.0} root views bound; pages bound as root views and taken the same frame: below 4 GiB {:.0}, above {:.0};",
            mb(self.pool[0]),
            mb(self.pool[1]),
            self.hot_pages[1] as f64 / f,
            self.hot_pages[1] as f64 / f / 16.0,
            self.hot_most[1],
            mb(self.hot_bytes[COPIED][1]),
            mb(self.hot_bytes[TAKEN][1]),
            self.hot_calls[TAKEN][1] as f64 / f,
            mb(self.hot_bytes[ASKED][1]),
            self.hot_calls[ASKED][1] as f64 / f,
            self.hot_calls[ROOTS][1] as f64 / f,
            self.roots_taken[0] as f64 / f,
            self.roots_taken[1] as f64 / f,
        );
        line
    }
}

/// The sections holding the pages written every frame now, for the line.
fn held_text((by, none): (Vec<(usize, u64, u64, u64)>, u64)) -> String {
    use std::fmt::Write;
    let mut text = format!(" now held by section: {} sections, {} pages in no view of the page pool", by.len(), none);
    for &(section, pages, span, bytes) in by.iter().take(8) {
        let _ = write!(
            text,
            "; section {section:#x} ({:.0} MB): {pages} pages over {:.1} MB of it",
            bytes as f64 / f64::from(1 << 20),
            span as f64 / f64::from(1 << 20),
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages are counted once a frame however often they are marked, below
    /// and above 4 GiB, across words; then cleared.
    #[test]
    fn a_range_marks_its_pages_and_a_frame_counts_them_once() {
        let c = Census::new();
        c.mark(ASKED, 0x1_0000, 3 << 16, 100);
        c.mark(ASKED, 0x1_0000 + 5, 2 << 16, 100);
        // From 60 pages before a word's end over 130 pages: three words.
        c.mark(ASKED, (1 << 32) + (4 << 16), 130 << 16, 7);
        c.mark(COPIED, (1 << 32) + 1, 1, 1);
        let mut taken = vec![0; WORDS];
        let (pages, _) = c.take_pages(&mut taken);
        assert_eq!(pages[ASKED], [3, 130]);
        assert_eq!(pages[COPIED], [0, 1]);
        assert_eq!(pages[ROOTS], [0, 0]);
        assert_eq!(c.bytes[ASKED].each_ref().map(|b| b.load(Relaxed)), [200, 7]);
        assert_eq!(c.take_pages(&mut taken), ([[0; 2]; KINDS], [0; 2]), "cleared");
        // The last page there is.
        c.mark(ROOTS, ((PAGES as u64) << 16) - 1, 1 << 20, 0);
        c.mark(ROOTS, (PAGES as u64) << 16, 1, 0);
        c.mark(TAKEN, ((PAGES as u64) << 16) - 5, 1, 1);
        assert_eq!(c.take_pages(&mut taken), ([[0, 0], [0, 0], [0, 1], [0, 1]], [0, 1]), "a root view's page taken too");
    }

    /// A page taken in each of [`HOT_FRAMES`] frames running is hot, and
    /// leaves at the first frame it is not taken in; asks and copies over
    /// it count the bytes of theirs that lie in it.
    #[test]
    fn a_page_taken_every_frame_is_hot_and_counts_what_lies_in_it() {
        let c = Census::new();
        let mut runs = Runs { run: vec![0; PAGES], live: vec![0; WORDS], taken: vec![0; WORDS] };
        let high = 1u64 << 32;
        let frame = |c: &Census, runs: &mut Runs, pages: &[u64]| {
            for &p in pages {
                c.mark(TAKEN, high + (p << 16) + 16, 100, 100);
            }
            let mut taken = std::mem::take(&mut runs.taken);
            c.take_pages(&mut taken);
            runs.taken = taken;
            c.age(runs)
        };
        for n in 1..HOT_FRAMES {
            assert_eq!(frame(&c, &mut runs, &[3, 70]), [0, 0], "frame {n}");
        }
        assert_eq!(frame(&c, &mut runs, &[3, 70]), [0, 2]);
        // Page 70 is not taken this frame: it leaves; 3 stays.
        assert_eq!(frame(&c, &mut runs, &[3]), [0, 1]);
        for kind in 0..KINDS {
            for side in 0..2 {
                c.hot_bytes[kind][side].store(0, Relaxed);
                c.hot_calls[kind][side].store(0, Relaxed);
            }
        }
        // An ask from the middle of page 2 to the middle of page 4: the
        // whole of page 3 (hot) lies in it.
        c.mark(ASKED, high + (2 << 16) + 0x8000, 2 << 16, 2 << 16);
        // A copy of half page 3 and half page 4, 1,000 bytes counted: half.
        c.mark(COPIED, high + (3 << 16) + 0x8000, 1 << 16, 1000);
        // In page 70, no longer hot: nothing.
        c.mark(ASKED, high + (70 << 16), 100, 100);
        // Within page 3 alone.
        c.mark(ROOTS, high + (3 << 16) + 5, 1, 0);
        assert_eq!(c.hot_bytes[ASKED][1].load(Relaxed), 1 << 16);
        assert_eq!(c.hot_calls[ASKED][1].load(Relaxed), 1);
        assert_eq!(c.hot_bytes[COPIED][1].load(Relaxed), 500);
        assert_eq!(c.hot_calls[ROOTS][1].load(Relaxed), 1);
    }
}
