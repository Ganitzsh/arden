//! Even frames (`ARDEN_FRAME_PACE`): the title's presents let go at an
//! even spacing, at the rate the pipeline keeps up, in place of a fast frame
//! after every slow one.
//!
//! Why: on an RX 7900 XTX (Series X profile, 1440p, ray tracing off) a
//! scripted walk keeps about 25 frames a second (median 36.5 ms) but two
//! frames in a row differ by 21 ms at the median: stretches of 33-40 ms
//! broken by long and short pairs (60/18, 67/17 ms). A heavier frame lets the
//! card fall behind, the bound on host lists in flight
//! (`ARDEN_LATE_WAIT_LISTS`) stops our submitting thread, that present is
//! late, the card drains, and the next one (the title has made it already)
//! goes out at once. The frame clock (`crate::frame`) does not pace at these
//! rates: its ticks are absolute, and once the title is behind them every
//! wait ends at once.
//!
//! What: each present in the world waits until the previous present's
//! release plus a target. A present already past that goes at once and the
//! next counts from it: nothing is caught up, so no burst of short frames
//! follows a long one. The wait is taken in one of two places:
//!
//! - unless `ARDEN_PACE_AT_PRESENT=1`: at the title's Present
//!   (`crate::queue`'s, which every present of the title passes once, with
//!   the line of `crate::queue::behind` and without), on the title's thread,
//!   before the present goes to the line or the host ([`before_present`]);
//! - with `ARDEN_PACE_AT_PRESENT=1` (read once): the title's present only
//!   notes its turn ([`TURN`]: in the world or not, and the target) and goes
//!   on at once; the thread that presents to the host waits just before the
//!   swap chain's Present, no sooner than our previous present to the host
//!   plus the target ([`before_host_present`]). Why: a timeline capture had
//!   the title's thread asleep at its present about 27 ms a frame, the next
//!   frame's lists recorded and not submitted meanwhile, and the card idle 15
//!   to 20 ms every other frame; and the frames as shown (our presents to the
//!   host) were not even although the title's releases were. Here the frame's
//!   copy is sent already, so the card works during the wait.
//!
//! `ARDEN_FRAME_PACE`: unset or `0`, off (nothing here runs past one
//! load); `auto`, the target follows the pipeline; a number, a fixed target
//! of that many milliseconds (1 to 1000). Only in the world
//! (`crate::world_since`, and presents of 500 draws or more): menus and
//! movies keep their own pace.
//!
//! `auto`: the first target comes from the intervals between our presents to
//! the host (where `Meter::frame` counts them, the same lengths as the frame
//! log), less the wait this module added to each, so that its own waits do
//! not raise what it is measured by ([`Estimator`]: the means of neighbouring
//! intervals, so a 60/18 alternation reads 39, not 60; intervals over 120 ms
//! left out; none under 16 intervals), plus 5 %. From then on the share of
//! late presents moves it ([`steer`], every [`STEER_EVERY`] paced presents,
//! by the last 32): three or more late raise it 3 %, none lowers it 1 %, and
//! from the fourth look in a row with none late it comes down 3 % a look. Kept
//! between 8 and 60 ms. With `ARDEN_PACE_AT_PRESENT=1` a present counts as
//! late only when it is more than a share of the target past its turn
//! ([`late_slack`], `ARDEN_PACE_SLACK`, 0.2 unless set).
//!
//! shortcut: one target for all presents; the title's own frame-rate changes
//! (movies at 30, menus at 60) are left to the world test, not detected.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed, Ordering::Release, Ordering::Acquire};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// What `ARDEN_FRAME_PACE` asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Off,
    Auto,
    Fixed(Duration),
}

/// `0` or nothing: off; `auto`; a number of milliseconds from 1 to 1000;
/// anything else: `None`.
fn parse(spec: Option<&str>) -> Option<Mode> {
    let Some(spec) = spec.map(str::trim) else { return Some(Mode::Off) };
    if spec.is_empty() || spec == "0" {
        return Some(Mode::Off);
    }
    if spec.eq_ignore_ascii_case("auto") {
        return Some(Mode::Auto);
    }
    let ms = spec.parse::<f64>().ok().filter(|ms| ms.is_finite() && (1.0..=1000.0).contains(ms))?;
    Some(Mode::Fixed(Duration::from_nanos((ms * 1e6).round() as u64)))
}

/// The mode, read once; one line in the log when the switch is set.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let spec = std::env::var("ARDEN_FRAME_PACE").ok();
        let mode = parse(spec.as_deref());
        match (&spec, mode) {
            (None, _) => {}
            (Some(spec), None) => tracing::warn!(spec, "ARDEN_FRAME_PACE: expected 0, auto or milliseconds from 1 to 1000; frames not paced"),
            (Some(_), Some(Mode::Off)) => tracing::info!("frame pacing of ours off (ARDEN_FRAME_PACE=0)"),
            (Some(_), Some(Mode::Auto)) => tracing::info!(
                "frame pacing of ours: the title's presents in the world let go no sooner than the one before plus a target \
                 that follows our presents to the host (ARDEN_FRAME_PACE=auto: first from 16 presents, then steered by late ones, 8 to 60 ms)"
            ),
            (Some(_), Some(Mode::Fixed(target))) => tracing::info!(
                target_ms = format_args!("{:.2}", target.as_secs_f64() * 1e3),
                "frame pacing of ours: the title's presents in the world let go no sooner than the one before plus the target (ARDEN_FRAME_PACE)"
            ),
        }
        mode.unwrap_or(Mode::Off)
    })
}

/// Whether the wait is taken at our present to the host, not at the title's
/// (`ARDEN_PACE_AT_PRESENT=1`; read once, so both threads see the same).
fn at_present() -> bool {
    static AT: OnceLock<bool> = OnceLock::new();
    *AT.get_or_init(|| {
        let on = std::env::var_os("ARDEN_PACE_AT_PRESENT").is_some_and(|v| v == "1");
        if on && mode() != Mode::Off {
            tracing::info!(
                "frame pacing of ours at our present to the host (ARDEN_PACE_AT_PRESENT=1): the title's present goes on at once, \
                 the thread that presents waits for the turn just before the swap chain's Present"
            );
        }
        on
    })
}

/// How many handover intervals the estimate looks at.
const WINDOW: usize = 64;
/// Fewer than this, and `auto` does not pace.
const LEAST: usize = 16;
/// Longer intervals (loads, hitches) say nothing about the pipeline's rate.
const LONGEST_US: u64 = 120_000;
/// The last neighbour means that make a rise quick.
const RECENT: usize = 8;
const QUANTILE: f64 = 0.78;
/// Of the way to a higher value, at each present.
const RISE: f64 = 0.5;
/// Of the way to a lower value, at each present.
const FALL: f64 = 1.0 / 16.0;
const MIN_MS: f64 = 8.0;
const MAX_MS: f64 = 60.0;

/// The first `auto` target, from the intervals between our presents to the
/// host: the [`QUANTILE`] of the means of each two neighbouring intervals of
/// the last [`WINDOW`], rising [`RISE`] of the way to a higher value (or to
/// the median of the last [`RECENT`] means, if higher) at every present and
/// falling [`FALL`] of the way to a lower one.
#[derive(Default)]
struct Estimator {
    target_ms: Option<f64>,
}

impl Estimator {
    /// Takes the last [`WINDOW`] intervals (microseconds, oldest first) and
    /// returns the target (ms), if there is one yet.
    fn update(&mut self, intervals_us: &[u32]) -> Option<f64> {
        let mut kept = [0f64; WINDOW];
        let mut n = 0;
        let start = intervals_us.len().saturating_sub(WINDOW);
        for &us in &intervals_us[start..] {
            if u64::from(us) <= LONGEST_US {
                kept[n] = f64::from(us) / 1e3;
                n += 1;
            }
        }
        if n < LEAST {
            return self.target_ms;
        }
        // The mean of each two neighbours: a long frame with the short one
        // after it is one even pair.
        let mut means = [0f64; WINDOW];
        let m = n - 1;
        for (mean, pair) in means.iter_mut().zip(kept[..n].windows(2)) {
            *mean = (pair[0] + pair[1]) / 2.0;
        }
        // The last few neighbour means: what the pipeline is doing now.
        let mut recent = [0f64; RECENT];
        let r = m.min(RECENT);
        recent[..r].copy_from_slice(&means[m - r..m]);
        recent[..r].sort_unstable_by(f64::total_cmp);
        let recent_median = recent[r / 2];
        let means = &mut means[..m];
        means.sort_unstable_by(f64::total_cmp);
        let quantile = means[((m - 1) as f64 * QUANTILE).round() as usize];
        let target = match self.target_ms {
            None => quantile,
            Some(now) => {
                // Up as soon as the last few say so, too: a sample is an interval less the wait the
                // pacer added, which reads a little low, and by the quantile alone the target sank
                // well below what the pipeline sustains.
                let up = quantile.max(recent_median);
                if up > now { now + RISE * (up - now) } else { now + FALL * (quantile - now) }
            }
        };
        let target = target.clamp(MIN_MS, MAX_MS);
        self.target_ms = Some(target);
        Some(target)
    }
}

/// Paced presents between two looks at the `auto` target.
const STEER_EVERY: u32 = 16;

/// The `auto` target (ms) after a look at the last 32 paced presents, `late` of which went at
/// once because they were late already: the smallest target at which presents are rarely late.
///
/// Measured (a walk in the open world at 2560x1440, RX 7900 XTX): at a fixed 38 ms presents
/// were late 0 to 11 times in about 135 and frames were even (5 ms between neighbours at the
/// median, 7 % over 50 ms); at 36 ms they were late 16 to 39 times and the pairs of 56 and
/// 15 ms were back (21 ms, 20 % over 50 ms). An estimate from the intervals between our
/// presents less the pacer's own waits read low and swung between 33 and 41 ms, so it only
/// gives the first target. Three or more late in 32 raise the target by 3 %, none lowers it
/// by 1 % (at 2 % down it hunted between 33 and 40 ms).
fn steer(target_ms: f64, late: u32) -> f64 {
    let moved = if late >= 3 {
        target_ms * 1.03
    } else if late == 0 {
        target_ms * 0.99
    } else {
        target_ms
    };
    moved.clamp(MIN_MS, MAX_MS)
}

#[derive(Default)]
struct Pacer {
    previous: Option<Instant>,
}

impl Pacer {
    /// How long a present arriving `now` waits (`None`: no present before it
    /// to count from).
    fn wait(&self, now: Instant, target: Duration) -> Option<Duration> {
        let due = self.previous? + target;
        Some(due.saturating_duration_since(now))
    }

    /// The present went at `at`: the next one counts from it (a late one
    /// moves the count on, nothing is caught up).
    fn released(&mut self, at: Instant) {
        self.previous = Some(at);
    }
}

/// The title's side: the release rule, the estimate, and the world test.
struct Title {
    pacer: Pacer,
    estimator: Estimator,
    /// `auto`: the target as [`steer`] has moved it (ms), once there is a first estimate.
    steered_ms: Option<f64>,
    /// The last 32 paced presents, a bit each: went at once, late already.
    lates: u32,
    /// Paced presents since the target was last looked at.
    since: u32,
    /// Looks in a row that found none late.
    clean: u32,
    drawn: u64,
    /// Presents in a row with fewer than 500 draws.
    quiet: u32,
}

impl Title {
    /// A paced present's `wait` (`None`: nothing to count from) was found:
    /// `auto` counts whether it was late and, every [`STEER_EVERY`], moves
    /// the target by the last 32 ([`steer`]).
    fn count_turn(&mut self, mode: Mode, wait: Option<Duration>) {
        if mode == Mode::Auto
            && let Some(wait) = wait
        {
            self.lates = (self.lates << 1) | u32::from(wait.is_zero());
            self.since += 1;
            if self.since >= STEER_EVERY {
                self.since = 0;
                let late = self.lates.count_ones();
                // Looks in a row with none late in the last 32: after a streaming minute
                // the target can stand far above what the settled world needs (from the
                // 60 ms limit, 1 % a look took most of two minutes to come down). From the
                // fourth such look on it comes down 3 % a look; the first late present ends
                // the run, so near the edge it moves by 1 % and does not hunt.
                self.clean = if late == 0 { self.clean.saturating_add(1) } else { 0 };
                self.steered_ms = self.steered_ms.map(|ms| {
                    let moved = steer(ms, late);
                    if self.clean > 3 { (ms * 0.97).clamp(MIN_MS, MAX_MS) } else { moved }
                });
            }
        }
    }
}

/// How far past its turn a present to the host may be before `auto` counts it late, as a
/// share of the target (`ARDEN_PACE_SLACK`, 0.2 unless set; with
/// `ARDEN_PACE_AT_PRESENT=1` only).
///
/// Measured at fixed targets on the walk: at 34.5 ms 28 % of presents were past their turn,
/// yet 0.7 % of frames were over 50 ms and neighbours differed by 1 ms at the median; at
/// 36 ms 15 % were past it. Counting every one of them, `auto` sat at 38 to 42 ms. Frames
/// a few ms past their turn do not show; the long halves of long-short pairs (56 and 15 ms
/// with no pacing) are well past it at any target that is too short, and those count.
fn late_slack(target: Duration) -> Duration {
    static SLACK: OnceLock<f64> = OnceLock::new();
    let share = *SLACK.get_or_init(|| {
        let share = std::env::var("ARDEN_PACE_SLACK").ok().and_then(|v| v.trim().parse::<f64>().ok());
        share.filter(|share| (0.0..=2.0).contains(share)).unwrap_or(0.2)
    });
    target.mul_f64(share)
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

/// `ARDEN_PACE_AT_PRESENT=1`: each title present's turn as its present saw
/// it, by frame ([`turn`]), for [`before_host_present`]. Written by the
/// title's thread before the present goes into the line, read by the thread
/// that presents after (the line orders the two).
static TURN: [AtomicU64; WINDOW] = [const { AtomicU64::new(0) }; WINDOW];

/// A present's turn: the frame's low 32 bits over whether the title was in
/// the world (bit 31) and the target in microseconds (0: not paced).
fn turn(frame: u64, world: bool, target: Option<Duration>) -> u64 {
    let us = target.map_or(0, |d| (d.as_micros() as u64).clamp(1, 0x7fff_ffff));
    ((frame & 0xffff_ffff) << 32) | (u64::from(world) << 31) | us
}

/// The turn `entry` holds for `frame`: in the world, and the target; `None`
/// if it is another frame's (a present the title's present did not pass).
fn read_turn(entry: u64, frame: u64) -> Option<(bool, Option<Duration>)> {
    if (entry >> 32) != (frame & 0xffff_ffff) {
        return None;
    }
    let us = entry & 0x7fff_ffff;
    Some(((entry >> 31) & 1 != 0, (us != 0).then_some(Duration::from_micros(us))))
}

/// The slot of `frame` in [`DELAY`] and [`TURN`].
fn slot(frame: u64) -> usize {
    (frame % WINDOW as u64) as usize
}

/// Whether the title is in the world now: handovers outside it are not
/// counted (written by the title's thread, read by ours).
static WORLD: AtomicBool = AtomicBool::new(false);

/// The intervals between our presents to the host (us, less the wait added
/// here): slot `n % WINDOW` holds the `n`-th. Written by the one thread that
/// presents, read by the title's without a lock (an entry overwritten while
/// it is read is one interval of the next round: harmless to an estimate).
static RING: [AtomicU32; WINDOW] = [const { AtomicU32::new(0) }; WINDOW];
static WRITTEN: AtomicU64 = AtomicU64::new(0);
/// When our last present to the host was (ns from [`epoch`] plus one; 0: none
/// to count from).
static HANDED: AtomicU64 = AtomicU64::new(0);
/// The wait each present was given, by frame: the frame's low 32 bits over
/// the microseconds.
static DELAY: [AtomicU64; WINDOW] = [const { AtomicU64::new(0) }; WINDOW];

/// For the 5-second line: presents held back, their wait in all and at most
/// (us), presents that went at once as they were late, presents not paced.
static DELAYED: AtomicU64 = AtomicU64::new(0);
static DELAYED_US: AtomicU64 = AtomicU64::new(0);
static DELAYED_MAX_US: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static UNPACED: AtomicU64 = AtomicU64::new(0);
/// The target now (us; 0: none).
static TARGET_US: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Sleeps to `due`: the waitable timer for all but the last millisecond and
/// a half (std's sleep is a high-resolution timer on Windows 10 and later,
/// and the runtime asks for 1 ms timer periods), then yields to it.
fn sleep_until(due: Instant) {
    loop {
        let now = Instant::now();
        if now >= due {
            return;
        }
        let left = due - now;
        if left > Duration::from_micros(1_500) {
            std::thread::sleep(left - Duration::from_millis(1));
        } else {
            std::thread::yield_now();
        }
    }
}

/// The intervals in the ring, oldest first, into `out`; how many.
fn intervals(out: &mut [u32; WINDOW]) -> usize {
    let written = WRITTEN.load(Acquire);
    let n = (written as usize).min(WINDOW);
    for (i, slot) in out.iter_mut().take(n).enumerate() {
        let index = written - n as u64 + i as u64;
        *slot = RING[(index % WINDOW as u64) as usize].load(Relaxed);
    }
    n
}

/// At the title's Present of `frame`, before it goes to the host: waits for
/// its turn (title's thread).
pub(crate) fn before_present(frame: u64) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let now = Instant::now();
    let drawn = crate::draw::drawn();
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    let t = title.get_or_insert_with(|| Title { pacer: Pacer::default(), estimator: Estimator::default(), steered_ms: None, lates: 0, since: 0, clean: 0, drawn, quiet: u32::MAX });
    // In the world: past its first frame of 500 draws, and not 8 presents
    // in a row under 500 since (draws counted as our thread runs them, so
    // one frame can come out short).
    let many = drawn.saturating_sub(std::mem::replace(&mut t.drawn, drawn)) >= 500;
    t.quiet = if many { 0 } else { t.quiet.saturating_add(1) };
    let world = crate::world_since().is_some() && t.quiet < 8;
    // (`ARDEN_AB=<s>+ARDEN_FRAME_PACE_LIVE` with `ARDEN_FRAME_PACE` set: paced in the phases
    // where that name is on and not in the others, as out of the world, to measure both in one run.)
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    let world = world && crate::ab::pick("ARDEN_FRAME_PACE_LIVE") != Some(false);
    WORLD.store(world, Relaxed);
    let target = match mode {
        _ if !world => None,
        Mode::Fixed(target) => Some(target),
        _ => {
            let mut ring = [0u32; WINDOW];
            let n = intervals(&mut ring);
            // The estimate gives the first target; from then on the share of late presents
            // moves it ([`steer`]).
            let estimate = t.estimator.update(&ring[..n]);
            if t.steered_ms.is_none() {
                t.steered_ms = estimate.map(|ms| (ms * 1.05).clamp(MIN_MS, MAX_MS));
            }
            t.steered_ms.map(|ms| Duration::from_secs_f64(ms / 1e3))
        }
    };
    TARGET_US.store(target.map_or(0, |d| d.as_micros() as u64), Relaxed);
    if at_present() {
        // `ARDEN_PACE_AT_PRESENT=1`: no wait on the title's thread; the
        // turn is taken at our present to the host ([`before_host_present`]).
        TURN[slot(frame)].store(turn(frame, world, target), Relaxed);
        return;
    }
    let Some(target) = target else {
        UNPACED.fetch_add(1, Relaxed);
        DELAY[(frame % WINDOW as u64) as usize].store((frame & 0xffff_ffff) << 32, Relaxed);
        // Out of the world, the first present back counts from nothing.
        t.pacer.previous = world.then_some(now);
        return;
    };
    let wait = t.pacer.wait(now, target);
    t.count_turn(mode, wait);
    drop(title);
    let waited = hold(now, wait, "the title's present waits for its turn (ARDEN_FRAME_PACE)");
    turn_taken(frame, waited);
}

/// Waits out `wait` from `now` (`None`: nothing to count from), counted for
/// the 5-second line; the microseconds waited.
fn hold(now: Instant, wait: Option<Duration>, why: &'static str) -> u64 {
    match wait {
        Some(wait) if !wait.is_zero() => {
            let _waiting = crate::timeline::span(why);
            sleep_until(now + wait);
            let us = wait.as_micros() as u64;
            DELAYED.fetch_add(1, Relaxed);
            DELAYED_US.fetch_add(us, Relaxed);
            DELAYED_MAX_US.fetch_max(us, Relaxed);
            us
        }
        Some(_) => {
            LATE.fetch_add(1, Relaxed);
            0
        }
        None => 0,
    }
}

/// The present of `frame` goes now, after a wait of `waited` microseconds:
/// noted for [`handed_over`], and the next present counts from now.
fn turn_taken(frame: u64, waited: u64) {
    DELAY[(frame % WINDOW as u64) as usize].store(((frame & 0xffff_ffff) << 32) | waited.min(0xffff_ffff), Relaxed);
    let released = Instant::now();
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = title.as_mut() {
        t.pacer.released(released);
    }
}

/// `ARDEN_PACE_AT_PRESENT=1`: just before the swap chain's Present of the
/// title's `frame` (on the thread that presents to the host: ours with
/// `ARDEN_ASYNC_SUBMIT=1`, else the title's after its present's own work),
/// waits for its turn: no sooner than our previous present to the host plus
/// the target the title's present noted ([`TURN`]). One past that goes at
/// once and counts late; the next counts from it.
pub(crate) fn before_host_present(frame: u64) {
    let mode = mode();
    if mode == Mode::Off || !at_present() {
        return;
    }
    let Some((world, target)) = read_turn(TURN[slot(frame)].load(Relaxed), frame) else {
        // Not a present of the title's (a check of ours with frames of its
        // own): not paced, and nothing counts from it.
        return;
    };
    let now = Instant::now();
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = title.as_mut() else { return };
    let Some(target) = target else {
        UNPACED.fetch_add(1, Relaxed);
        DELAY[slot(frame)].store((frame & 0xffff_ffff) << 32, Relaxed);
        // Out of the world, the first present back counts from nothing.
        t.pacer.previous = world.then_some(now);
        return;
    };
    let wait = t.pacer.wait(now, target);
    // Here a present a little past its turn is no late one to steer by ([`late_slack`]): it
    // goes at once all the same.
    let over = t.pacer.previous.map(|p| now.saturating_duration_since(p + target));
    let counted = match (wait, over) {
        (Some(w), Some(over)) if w.is_zero() && over <= late_slack(target) => Some(Duration::from_nanos(1)),
        _ => wait,
    };
    t.count_turn(mode, counted);
    drop(title);
    let waited = hold(now, wait, "our present to the host waits for its turn (ARDEN_PACE_AT_PRESENT)");
    turn_taken(frame, waited);
}

/// Our present of the title's `frame` went to the host (where `Meter::frame`
/// counts it; the thread that presents).
pub(crate) fn handed_over(frame: u64) {
    if mode() == Mode::Off {
        return;
    }
    let now = epoch().elapsed().as_nanos() as u64 + 1;
    let before = HANDED.swap(now, Relaxed);
    if !WORLD.load(Relaxed) {
        HANDED.store(0, Relaxed);
        return;
    }
    if before == 0 {
        return;
    }
    let us = now.saturating_sub(before) / 1_000;
    if us > LONGEST_US {
        return;
    }
    // Less our wait at that present: what the pipeline would have taken.
    let entry = DELAY[(frame % WINDOW as u64) as usize].load(Relaxed);
    let waited = if (entry >> 32) == (frame & 0xffff_ffff) { entry & 0xffff_ffff } else { 0 };
    let sample = us.saturating_sub(waited).max(1) as u32;
    let n = WRITTEN.load(Relaxed);
    RING[(n % WINDOW as u64) as usize].store(sample, Relaxed);
    WRITTEN.store(n + 1, Release);
}

/// The 5-second line (with the frame-rate lines' others).
pub(crate) fn line() {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let delayed = DELAYED.swap(0, Relaxed);
    let delayed_ms = DELAYED_US.swap(0, Relaxed) as f64 / 1e3;
    let most_ms = DELAYED_MAX_US.swap(0, Relaxed) as f64 / 1e3;
    let late = LATE.swap(0, Relaxed);
    let unpaced = UNPACED.swap(0, Relaxed);
    let target_ms = TARGET_US.load(Relaxed) as f64 / 1e3;
    let mode = match mode {
        Mode::Auto => "auto".to_string(),
        Mode::Fixed(d) => format!("{:.2}", d.as_secs_f64() * 1e3),
        Mode::Off => "0".to_string(),
    };
    let at = if at_present() { " at our present to the host (ARDEN_PACE_AT_PRESENT=1)" } else { "" };
    tracing::info!(
        "frame pacing in the last 5 s (ARDEN_FRAME_PACE={mode}): target {target_ms:.1} ms (0: none); {delayed} presents held \
         back{at}, {delayed_ms:.1} ms in all, at most {most_ms:.1} ms; {late} went at once, late already; {unpaced} not paced \
         (out of the world, or fewer than {LEAST} presents to the host seen)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `intervals` (ms) one present at a time, as the title would see
    /// the ring; the target after each.
    fn run(e: &mut Estimator, history: &mut Vec<u32>, intervals: impl IntoIterator<Item = f64>) -> Vec<Option<f64>> {
        intervals
            .into_iter()
            .map(|ms| {
                history.push((ms * 1e3).round() as u32);
                e.update(history)
            })
            .collect()
    }

    #[test]
    fn the_switch_reads_off_auto_and_milliseconds() {
        assert_eq!(parse(None), Some(Mode::Off));
        assert_eq!(parse(Some("0")), Some(Mode::Off));
        assert_eq!(parse(Some(" ")), Some(Mode::Off));
        assert_eq!(parse(Some("auto")), Some(Mode::Auto));
        assert_eq!(parse(Some(" AUTO ")), Some(Mode::Auto));
        assert_eq!(parse(Some("40")), Some(Mode::Fixed(Duration::from_millis(40))));
        assert_eq!(parse(Some("33.3")), Some(Mode::Fixed(Duration::from_micros(33_300))));
        assert_eq!(parse(Some("0.5")), None);
        assert_eq!(parse(Some("1001")), None);
        assert_eq!(parse(Some("fast")), None);
    }

    #[test]
    fn no_target_before_sixteen_intervals() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        let targets = run(&mut e, &mut h, std::iter::repeat_n(36.5, 16));
        assert!(targets[..15].iter().all(Option::is_none), "{targets:?}");
        assert!(targets[15].is_some());
    }

    #[test]
    fn steady_frames_are_their_own_target() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        let t = run(&mut e, &mut h, std::iter::repeat_n(36.5, 200)).pop().flatten().unwrap();
        assert!((t - 36.5).abs() < 0.01, "{t}");
    }

    #[test]
    fn one_long_frame_moves_nothing() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        run(&mut e, &mut h, std::iter::repeat_n(36.5, 100));
        // A hitch counted (under 120 ms would be; this one is at the line) and one left out (a load).
        for long in [120.0, 400.0] {
            let after = run(&mut e, &mut h, std::iter::once(long).chain(std::iter::repeat_n(36.5, 10)));
            for t in after {
                let t = t.unwrap();
                assert!((t - 36.5).abs() < 0.5, "{long}: {t}");
            }
        }
    }

    #[test]
    fn a_step_up_is_followed_quickly() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        run(&mut e, &mut h, std::iter::repeat_n(33.0, 100));
        // By the quantile alone: once about a quarter of the window is the new, longer interval.
        let after = run(&mut e, &mut h, std::iter::repeat_n(45.0, 24));
        let t = after.last().copied().flatten().unwrap();
        assert!(t > 43.0, "{after:?}");
    }

    #[test]
    fn a_step_down_is_followed_slowly() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        run(&mut e, &mut h, std::iter::repeat_n(45.0, 100));
        let soon = run(&mut e, &mut h, std::iter::repeat_n(33.0, 16));
        // One fast stretch does not bring the target down.
        assert!(soon.iter().all(|t| t.unwrap() > 44.0), "{soon:?}");
        let later = run(&mut e, &mut h, std::iter::repeat_n(33.0, 300));
        let t = later.last().copied().flatten().unwrap();
        assert!(t < 34.0, "{t}");
    }

    #[test]
    fn a_long_and_short_alternation_is_its_mean() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        let pairs = (0..100).flat_map(|_| [60.0, 18.0]);
        let targets = run(&mut e, &mut h, pairs);
        for t in &targets[20..] {
            let t = t.unwrap();
            assert!((39.0..=45.0).contains(&t), "{t}");
        }
    }

    #[test]
    fn late_presents_raise_the_target_and_their_absence_lowers_it_slowly() {
        assert!((steer(36.0, 6) - 37.08).abs() < 1e-9);
        assert!((steer(36.0, 3) - 37.08).abs() < 1e-9);
        assert_eq!(steer(36.0, 2), 36.0);
        assert_eq!(steer(38.0, 1), 38.0);
        assert!((steer(50.0, 0) - 49.5).abs() < 1e-9);
        assert_eq!(steer(59.9, 32), MAX_MS);
        assert_eq!(steer(MIN_MS, 0), MIN_MS);
    }

    #[test]
    fn the_target_is_clamped() {
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        let t = run(&mut e, &mut h, std::iter::repeat_n(2.0, 64)).pop().flatten().unwrap();
        assert_eq!(t, MIN_MS);
        let (mut e, mut h) = (Estimator::default(), Vec::new());
        let t = run(&mut e, &mut h, std::iter::repeat_n(110.0, 64)).pop().flatten().unwrap();
        assert_eq!(t, MAX_MS);
    }

    #[test]
    fn early_presents_wait_late_ones_go_and_count_on_from_then() {
        let target = Duration::from_millis(40);
        let t0 = Instant::now();
        let mut p = Pacer::default();
        // Nothing to count from yet.
        assert_eq!(p.wait(t0, target), None);
        p.released(t0);
        // Early: waits for the rest.
        assert_eq!(p.wait(t0 + Duration::from_millis(10), target), Some(Duration::from_millis(30)));
        // On time: at once.
        assert_eq!(p.wait(t0 + target, target), Some(Duration::ZERO));
        // Late: at once, and the next counts from the late one, not from
        // where it was due (no catching up).
        let late = t0 + Duration::from_millis(60);
        assert_eq!(p.wait(late, target), Some(Duration::ZERO));
        p.released(late);
        assert_eq!(p.wait(late + Duration::from_millis(10), target), Some(Duration::from_millis(30)));
    }

    #[test]
    fn a_turn_is_read_back_for_its_own_frame_only() {
        let target = Some(Duration::from_millis(38));
        assert_eq!(read_turn(turn(5, true, target), 5), Some((true, target)));
        assert_eq!(read_turn(turn(6, false, None), 6), Some((false, None)));
        assert_eq!(read_turn(turn(7, true, None), 7), Some((true, None)));
        // A fixed target to the microsecond, and the longest one allowed.
        let fixed = Some(Duration::from_micros(33_300));
        assert_eq!(read_turn(turn(8, true, fixed), 8), Some((true, fixed)));
        let longest = Some(Duration::from_millis(1000));
        assert_eq!(read_turn(turn(9, true, longest), 9), Some((true, longest)));
        // The slot of a frame a round of the ring before, or of none.
        assert_eq!(read_turn(turn(5, true, target), 5 + WINDOW as u64), None);
        assert_eq!(read_turn(0, 1), None);
        // Frames past 32 bits keep their low bits.
        let big = (1u64 << 32) | 5;
        assert_eq!(read_turn(turn(big, true, target), big), Some((true, target)));
    }

    #[test]
    fn at_our_present_the_turn_counts_from_our_last_present_to_the_host() {
        // The title runs ahead: its presents arrive at the thread that
        // presents 2 ms after the one before was let go (the line held them),
        // then one comes late. As `before_host_present` does: the wait from
        // the arrival, the release when it is over.
        let target = Duration::from_millis(38);
        let t0 = Instant::now();
        let mut p = Pacer::default();
        let mut released = Vec::new();
        let mut at = t0;
        p.released(at);
        released.push(at);
        for gap in [2, 2, 2, 60, 2] {
            let arrives = at + Duration::from_millis(gap);
            let wait = p.wait(arrives, target).unwrap();
            at = arrives + wait;
            p.released(at);
            released.push(at);
        }
        let ms: Vec<u128> = released.windows(2).map(|w| (w[1] - w[0]).as_millis()).collect();
        // Even at the target while early; the late one at once (60 ms after
        // the last, none caught up), and the next counts from it.
        assert_eq!(ms, [38, 38, 38, 60, 38]);
    }

    #[test]
    fn late_turns_steer_auto_and_nothing_else() {
        let fresh = || Title {
            pacer: Pacer::default(),
            estimator: Estimator::default(),
            steered_ms: Some(36.0),
            lates: 0,
            since: 0,
            clean: 0,
            drawn: 0,
            quiet: 0,
        };
        let waits = || {
            std::iter::repeat_n(Some(Duration::ZERO), 3).chain(std::iter::repeat_n(Some(Duration::from_millis(1)), 13))
        };
        // Three late in sixteen: up by 3 % at the sixteenth.
        let mut t = fresh();
        for wait in waits() {
            t.count_turn(Mode::Auto, wait);
        }
        assert!((t.steered_ms.unwrap() - 37.08).abs() < 1e-9, "{:?}", t.steered_ms);
        assert_eq!(t.since, 0);
        // Nothing to count from is no turn.
        let mut t = fresh();
        t.count_turn(Mode::Auto, None);
        assert_eq!((t.since, t.lates), (0, 0));
        // A fixed target is not steered.
        let mut t = fresh();
        for wait in waits() {
            t.count_turn(Mode::Fixed(Duration::from_millis(38)), wait);
        }
        assert_eq!((t.steered_ms, t.since, t.lates), (Some(36.0), 0, 0));
    }
}
