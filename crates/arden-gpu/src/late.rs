//! What the list threads wait for and make anew, told apart for frames that
//! run long: one line every 10 s in every build.
//!
//! Why: with the camera turning a quarter every 4 s at a busy street
//! (2026-12-01, RX 7900 XTX, 10,000 draws) some five frames at each turn
//! take over 50 ms. In the tail of those frames the list threads are at
//! work on 2.9 processors where they have 1.8 over the run, and 5.5 % of
//! their samples wait for the table of windows of title memory
//! (`RwLock::read_contended` under `shadow::loose`); the title's own threads
//! are at work too, so the frame waits for both. A frame with new things in
//! it meets records it has not seen and memory it has no window for: this
//! says how much of each, and what the waits come to.
//!
//! An event counts as a long frame's if the frame in the making was 40 ms
//! old or more when it ended (`crate::queue::frame_running_ms`). The line:
//!
//! "the tail of translation, per 10 s, ordinary frames | frames 40 ms old or
//! more: windows made N in T ms | ..; windows grown ..; the windows' table
//! held for writing ..; waits for the windows' table ..; records first seen
//! in their list ..; settles asked for a fence or for slots ..; waits for the heap's
//! views ..; records counted with the clock not read N | N; asks answered by a
//! stretch with no buffer the thread remembered N | N; asks whether the host
//! device is gone N | N"
//!
//! Each field is a count and the milliseconds they took together; the last three
//! are counts alone.
//!
//! What the counting itself costs (2026-12-01): a record first seen in its list
//! is met 440,000 to 770,000 times a second (this line's own count), and each
//! read the performance counter three times (to begin, to end, and for the
//! frame's age): 1.3 to 2.3 million reads a second, at some 25 ns each 33 to
//! 58 ms of every second on the list threads, which have 1.8 processors over a
//! run. (The sampling profile of overdue frames has `Instant::now` at 2.3 % of
//! their samples, but it is of a diagnostics build, which has timers of its own.)
//! With `ARDEN_COUNTS_QUIET` (on unless `=0`) a thread times one such event in
//! 64 and counts it 64 times ([`begin_often`]), and what it only counts it adds
//! up by itself and hands over 256 at a time ([`tally`]): a count every thread
//! adds to for every ask is a line of memory they pass between them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What is counted.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum What {
    /// A window of title memory made where none was (`shadow::made_window`).
    Made,
    /// One made in the place of a shorter one (`shadow::grown`).
    Grown,
    /// The windows' table held for writing by a thread that makes a window.
    Held,
    /// A thread waited for the windows' table (it was held for writing).
    Waited,
    /// A record of the title's met for the first time in its list's epoch
    /// (`light::place`): its copy looked for and asked for.
    Placed,
    /// A thread waited for the submissions in the air to land
    /// (`host::settle_for_fence`: for a fence of the title's, or a list thread
    /// that found no dynamic descriptor slot free).
    Settled,
    /// A list waited for the pass over the heap's views beside it
    /// (`HostList::take_coming`).
    Coming,
    /// (Counts alone from here on.) A record counted with [`What::Placed`] whose time was not
    /// taken: of 64 one is timed ([`begin_often`]).
    Untimed,
    /// An ask for memory outside buffers answered by a stretch with no buffer the thread
    /// remembered (`shadow::found_miss`): the buffers' table neither locked nor walked.
    Gap,
    /// The host was asked whether its device is gone (`descriptor::host::device_removed`,
    /// a kernel call): by the passes that make many views, to name the one that did it.
    Gone,
}

const KINDS: usize = What::Gone as usize + 1;
/// The kinds from this one on are counts alone.
const COUNTS_FROM: usize = What::Untimed as usize;
const NAMES: [&str; KINDS] = [
    "windows made",
    "windows grown",
    "the windows' table held for writing",
    "waits for the windows' table",
    "records first seen in their list",
    "settles asked for a fence or for slots",
    "waits for the heap's views",
    "records counted with the clock not read",
    "asks answered by a stretch with no buffer the thread remembered",
    "asks whether the host device is gone",
];

/// Counts and nanoseconds: ordinary frames, then long ones.
static COUNTED: [[[AtomicU64; 2]; KINDS]; 2] = [const { [const { [const { AtomicU64::new(0) }; 2] }; KINDS] }; 2];

/// `ARDEN_LATE_LINE=0`: nothing is counted and no line written.
fn on() -> bool {
    crate::toggled!("ARDEN_LATE_LINE")
}

/// The clock, for an event that [`took`] will count; `None` with the line off.
#[inline]
pub(crate) fn begin() -> Option<std::time::Instant> {
    on().then(std::time::Instant::now)
}

/// An event of kind `what` that began at `began` ends now.
pub(crate) fn took(what: What, began: Option<std::time::Instant>) {
    let Some(began) = began else {
        return;
    };
    let long = usize::from(crate::queue::frame_running_ms() >= 40);
    let slot = &COUNTED[long][what as usize];
    slot[0].fetch_add(1, Relaxed);
    slot[1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// `ARDEN_COUNTS_QUIET=0`: every event's time is taken and every count added where all
/// threads add theirs, as before. On: see the module's words on what the counting costs.
pub(crate) fn quiet() -> bool {
    crate::toggled!("ARDEN_COUNTS_QUIET")
}

/// Of the events [`begin_often`] is asked about, one in this many is timed.
const ONE_IN: u32 = 64;
/// What a thread has counted by itself it hands over this many at a time ([`tally`]).
const HANDED: u32 = 256;

thread_local! {
    /// Per kind, what this thread has counted and not handed over ([`tally`]), or the events
    /// since the one it last timed ([`begin_often`]). A kind uses one of the two.
    static OWN: [std::cell::Cell<u32>; KINDS] = const { [const { std::cell::Cell::new(0) }; KINDS] };
}

/// [`begin`] for a kind met hundreds of thousands of times a second: the clock for one event
/// in [`ONE_IN`], which [`took_often`] counts that many times; `None` for the others, which
/// cost a thread's own count and nothing else. (Every one, with [`quiet`] off.)
#[inline]
pub(crate) fn begin_often(what: What) -> Option<std::time::Instant> {
    if !on() {
        return None;
    }
    if !quiet() {
        return Some(std::time::Instant::now());
    }
    OWN.with(|own| {
        let since = own[what as usize].get() + 1;
        if since < ONE_IN {
            own[what as usize].set(since);
            return None;
        }
        own[what as usize].set(0);
        Some(std::time::Instant::now())
    })
}

/// The end of an event [`begin_often`] began: with a time, it stands for [`ONE_IN`] of its
/// kind (the others were as long, taken together), in the frame this one ends in.
pub(crate) fn took_often(what: What, began: Option<std::time::Instant>) {
    let Some(began) = began else {
        return;
    };
    let times = if quiet() { u64::from(ONE_IN) } else { 1 };
    let ns = began.elapsed().as_nanos() as u64;
    let long = usize::from(crate::queue::frame_running_ms() >= 40);
    let slot = &COUNTED[long][what as usize];
    slot[0].fetch_add(times, Relaxed);
    slot[1].fetch_add(ns * times, Relaxed);
    if times > 1 {
        COUNTED[long][What::Untimed as usize][0].fetch_add(times - 1, Relaxed);
    }
}

/// One event of a kind that is counted and not timed, met as often: counted by the thread
/// for itself and handed over [`HANDED`] at a time, to the frame the last of them is in.
#[inline]
pub(crate) fn tally(what: What) {
    OWN.with(|own| {
        let n = own[what as usize].get() + 1;
        if n < HANDED {
            own[what as usize].set(n);
            return;
        }
        own[what as usize].set(0);
        if on() {
            let long = usize::from(crate::queue::frame_running_ms() >= 40);
            COUNTED[long][what as usize][0].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// One event of a kind that is counted and not timed, and not met often: counted at once.
pub(crate) fn count(what: What) {
    if !on() {
        return;
    }
    let long = usize::from(crate::queue::frame_running_ms() >= 40);
    COUNTED[long][what as usize][0].fetch_add(1, Relaxed);
}

/// The line, every 10 s (called by the thread that submits).
pub(crate) fn line() {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if !on() {
        return;
    }
    let now = crate::host::coarse_ms();
    let last = LOGGED.load(Relaxed);
    if now < last + 10_000 || LOGGED.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let taken = COUNTED.each_ref().map(|frames| frames.each_ref().map(|kind| kind.each_ref().map(|n| n.swap(0, Relaxed))));
    let fields: Vec<String> = NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let [[n, ns], [late_n, late_ns]] = [taken[0][i], taken[1][i]];
            if i >= COUNTS_FROM {
                return format!("{name} {n} | {late_n}");
            }
            format!("{name} {n} in {:.1} ms | {late_n} in {:.1} ms", ns as f64 / 1e6, late_ns as f64 / 1e6)
        })
        .collect();
    tracing::info!("the tail of translation, per 10 s, ordinary frames | frames 40 ms old or more: {}", fields.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind has its name, in the kinds' order.
    #[test]
    fn the_fields_follow_the_kinds() {
        assert_eq!(NAMES[What::Made as usize], "windows made");
        assert_eq!(NAMES[What::Waited as usize], "waits for the windows' table");
        assert_eq!(NAMES[What::Coming as usize], "waits for the heap's views");
        assert_eq!(NAMES[What::Untimed as usize], "records counted with the clock not read");
        assert!(NAMES[What::Gap as usize].starts_with("asks answered by a stretch with no buffer"));
        assert_eq!(NAMES[What::Gone as usize], "asks whether the host device is gone");
    }

    /// Of the events of a kind met often one in [`ONE_IN`] is timed, and it is counted for
    /// all of them; what is only counted is handed over [`HANDED`] at a time.
    #[test]
    fn one_event_in_many_is_timed_and_stands_for_the_others() {
        if !on() || !quiet() {
            return;
        }
        // (A thread of its own: the counts not yet handed over are the thread's.)
        std::thread::spawn(|| {
            let timed = (0..3 * ONE_IN).filter(|_| begin_often(What::Placed).is_some()).count();
            assert_eq!(timed, 3);
            // (What is handed over is not looked at here: the line of another test's host
            // may take the counts meanwhile.)
            for _ in 0..HANDED - 1 {
                tally(What::Gap);
            }
            assert_eq!(OWN.with(|own| own[What::Gap as usize].get()), HANDED - 1);
            tally(What::Gap);
            assert_eq!(OWN.with(|own| own[What::Gap as usize].get()), 0);
        })
        .join()
        .unwrap();
    }
}
