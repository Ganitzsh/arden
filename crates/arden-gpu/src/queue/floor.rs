//! A floor under the time between one show and the next (`ARDEN_SHOW_FLOOR=1`; off by default):
//! a present is held until 95 % of the middle time of the last eight shows has passed since the
//! one before (`ARDEN_SHOW_FLOOR_PERCENT=<50 to 100>`, read once, for another share).
//!
//! From MTrv0's fork (e4c69110b there, "Even frames", where `play.ps1` sets it), ported by
//! hand. Why, in their words and numbers (not measured here): left alone the frames come short and
//! long in turn (30 and 60 ms where the pair's mean is 46: their frame series of 2026-11-30).
//! Neither frame ends on a wait. A frame that is all in the line and translated is worked through
//! in 30 ms; the title, let go at that show, has then only begun the next one, which the submitting
//! thread works at beside the translating threads until they are done: about 60. Whatever one frame
//! is short by, the next is long by, and nothing damps it. Here the short frame's show is held until
//! so much of the middle of the last shows' times has passed: the title is let go later, the next
//! frame is nearer translated when it is worked, and both take about the mean. It costs the held
//! time in latency on what were the short frames, and no frame: the pair's time is what it was.
//! There: 2-7 long frames of 120 where 51-81 came long and short in turn, the mean 48.5-48.9 ms
//! against 46.0-47.6.
//!
//! Where: they hold the present job of the submitting thread's line (`crate::queue::behind`), before
//! it is worked. Here it is at the start of `show_planes`, which every present of the title passes
//! with the line and without: on the line's thread or the title's, each of which the title waits
//! for at its next present, as there.
//!
//! The same aim as this tree's `ARDEN_FRAME_PACE` (`crate::pacer`), by another rule: no target
//! that is estimated and steered by late presents, only the middle of the last eight shows (their
//! own holds among them), a share of it, and at most [`MOST_MS`] a hold. The two are meant one at a
//! time; with both, a present waits for each.
//!
//! The shows are noted on or off, so that `ARDEN_AB` may turn it on with the last eight shows
//! known: asked at every present, it is safe to flip while the title runs.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The shows whose times the floor is taken from.
const KEPT: usize = 8;
/// The most one show is held, ms: a pause or a loading frame is not made longer by more.
const MOST_MS: f32 = 30.0;

struct Shows {
    last: Option<Instant>,
    /// Milliseconds between the last shows, newest last.
    ms: Vec<f32>,
}

static SHOWS: Mutex<Shows> = Mutex::new(Shows { last: None, ms: Vec::new() });
/// Since the last line: shows held, and the microseconds they were held.
static HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The share of the middle time a show is held to, if any: `ARDEN_SHOW_FLOOR=1` (asked at each
/// present, so `ARDEN_AB` may flip it), by `ARDEN_SHOW_FLOOR_PERCENT` (read once, 95 unless set).
fn share() -> Option<f32> {
    if !crate::asked_for!("ARDEN_SHOW_FLOOR") {
        return None;
    }
    static SHARE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    Some(*SHARE.get_or_init(|| percent(std::env::var("ARDEN_SHOW_FLOOR_PERCENT").ok().as_deref()).unwrap_or(0.95)))
}

/// 50 to 100: that many percent; anything else: none.
fn percent(text: Option<&str>) -> Option<f32> {
    let p = text?.trim().parse::<f32>().ok()?;
    (50.0..=100.0).contains(&p).then_some(p / 100.0)
}

/// How long a show `since` ms after the last one is held, the last shows' times being `ms`: until
/// `share` of their middle time (the mean of the two middle ones: of 30 and 60 in turn it is 45, and
/// one long pause among them does not move it), at most [`MOST_MS`]; nothing before [`KEPT`] shows
/// are known.
fn wanted(ms: &[f32], since: f32, share: f32) -> f32 {
    if ms.len() < KEPT {
        return 0.0;
    }
    let mut sorted = ms.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let middle = (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0;
    (middle * share - since).clamp(0.0, MOST_MS)
}

/// Before a present is shown: stands until the floor (while it is on), and notes the show.
pub(super) fn hold() {
    let share = share();
    let mut shows = SHOWS.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(last) = shows.last else {
        shows.last = Some(now);
        return;
    };
    let since = (now - last).as_secs_f32() * 1000.0;
    let held = share.map_or(0.0, |share| wanted(&shows.ms, since, share));
    if held > 0.2 {
        let began = Instant::now();
        let _held = crate::timeline::span("a show held to the floor (ARDEN_SHOW_FLOOR)");
        std::thread::sleep(Duration::from_secs_f32(held / 1000.0));
        HELD[0].fetch_add(1, Relaxed);
        HELD[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
    let shown = Instant::now();
    if shows.ms.len() == KEPT {
        shows.ms.remove(0);
    }
    shows.ms.push((shown - last).as_secs_f32() * 1000.0);
    shows.last = Some(shown);
}

/// For the frame-rate line: what was held, per frame; nothing while off.
pub(super) fn line(frames: f64) {
    let [held, us] = [0, 1].map(|i| HELD[i].swap(0, Relaxed) as f64 / frames);
    if let Some(share) = share() {
        tracing::info!(
            "shows held to {:.0} % of the middle of the last {KEPT} (ARDEN_SHOW_FLOOR): {held:.2} a frame, {:.1} ms",
            share * 100.0,
            us / 1000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_is_a_percent() {
        assert_eq!(percent(Some(" 90 ")), Some(0.9));
        assert_eq!(percent(Some("100")), Some(1.0));
        assert_eq!(percent(Some("0")), None);
        assert_eq!(percent(Some("20")), None);
        assert_eq!(percent(Some("on")), None);
        assert_eq!(percent(None), None);
    }

    #[test]
    fn a_short_frame_is_held_to_the_middle_and_a_long_one_is_not() {
        let turns = [30.0, 60.0, 30.0, 60.0, 30.0, 60.0, 30.0, 60.0];
        // The short one, 30 ms after the last show: until 95 % of 45.
        assert!((wanted(&turns, 30.0, 0.95) - 12.75).abs() < 0.01);
        // The long one is past it already.
        assert_eq!(wanted(&turns, 60.0, 0.95), 0.0);
        // Even frames are let through, and so are the first ones.
        assert_eq!(wanted(&[45.0; 8], 45.0, 0.95), 0.0);
        assert_eq!(wanted(&turns[..7], 10.0, 0.95), 0.0);
    }

    #[test]
    fn a_pause_does_not_move_the_floor_and_no_hold_is_long() {
        let mut times = [45.0f32; 8];
        times[3] = 900.0;
        assert!((wanted(&times, 40.0, 1.0) - 5.0).abs() < 0.01);
        // After loading (frames of half a second) a quick frame is held by the most, not by half a
        // second.
        assert_eq!(wanted(&[500.0; 8], 20.0, 0.95), MOST_MS);
    }

    /// The frames of the cycle with the floor: each is the floor's or what is left of the pair,
    /// whichever is longer; they settle on the pair's mean and stay there.
    #[test]
    fn the_turns_die_out_under_the_floor() {
        let pair = 92.0f32;
        let mut ms: Vec<f32> = [30.0, 62.0, 30.0, 62.0, 30.0, 62.0, 30.0, 62.0].to_vec();
        for _ in 0..40 {
            let last = *ms.last().unwrap();
            // What the frame would take left alone, then held.
            let alone = (pair - last).max(28.0);
            let frame = alone + wanted(&ms[ms.len() - KEPT..], alone, 0.95);
            ms.push(frame);
        }
        let end = &ms[ms.len() - 8..];
        let (least, most) = end.iter().fold((f32::MAX, 0f32), |(a, b), &t| (a.min(t), b.max(t)));
        assert!(most - least < 6.0, "{end:?}");
        assert!((end.iter().sum::<f32>() / 8.0 - 46.0).abs() < 1.0, "{end:?}");
    }
}
