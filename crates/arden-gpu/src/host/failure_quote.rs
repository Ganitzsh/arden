//! Which of the D3D12 debug layer's errors a host failure quotes
//! ([`super::fail`]).
//!
//! `fail()` quoted the first error queued. A list that will not close is
//! checked at `Close`, after whatever earlier submissions said, so a run whose
//! list failed on a CopyTextureRegion of incompatible formats (id 874) was
//! reported as one of 52,187 earlier root-view state errors (id 538), which
//! `ExecuteCommandLists` raises. Other threads also drain the queue as they
//! land submissions: in one run one took the copy errors 0.25 ms before
//! `fail()` asked, which then quoted nothing.
//!
//! So every drain notes its errors here, one record per id, whichever thread
//! drained them, and a failure quotes:
//! - the newest error raised while a list was **recorded** (its text names a
//!   command list's call), within [`RECENT`]: execute-time errors come after a
//!   list closed and cannot be why it did not;
//! - else the newest error of any kind, with its age when it is older than
//!   [`RECENT`];
//!
//! and lists the other ids still being raised (seen within [`RECENT`]) with
//! the length of their current burst.

use std::time::{Duration, Instant};

/// How far back counts as "just before" the failure.
pub(crate) const RECENT: Duration = Duration::from_secs(2);

/// One error id as the drains saw it.
#[derive(Clone, Debug)]
pub(crate) struct Seen {
    pub(crate) id: i32,
    /// Raised while a list was recorded (not when lists were executed).
    pub(crate) recorded: bool,
    /// How many in the current burst: reset when the id was last seen more
    /// than [`RECENT`] before.
    pub(crate) burst: u64,
    pub(crate) last_text: String,
    pub(crate) last_at: Instant,
}

/// Whether the debug layer raised `text` while a list was recorded: its
/// message names a command list's method (`ID3D12CommandList::`,
/// `ID3D12GraphicsCommandList…::`), not the queue's (`ID3D12CommandQueue…::`).
pub(crate) fn recorded(text: &str) -> bool {
    text.starts_with("ID3D12CommandList::") || text.starts_with("ID3D12GraphicsCommandList")
}

/// Notes one error: one record per id, bounded by the ids the layer has.
pub(crate) fn note(seen: &mut Vec<Seen>, id: i32, text: &str, at: Instant) {
    match seen.iter_mut().find(|s| s.id == id) {
        Some(s) => {
            s.burst = if at.duration_since(s.last_at) > RECENT { 1 } else { s.burst + 1 };
            s.last_text = text.to_owned();
            s.last_at = at;
            s.recorded = recorded(text);
        }
        None => seen.push(Seen { id, recorded: recorded(text), burst: 1, last_text: text.to_owned(), last_at: at }),
    }
}

/// What a failure at `now` quotes, if any error was ever seen.
pub(crate) fn quote(seen: &[Seen], now: Instant) -> Option<String> {
    let recent = |s: &&Seen| now.saturating_duration_since(s.last_at) <= RECENT;
    let chosen = seen
        .iter()
        .filter(recent)
        .filter(|s| s.recorded)
        .max_by_key(|s| s.last_at)
        .or_else(|| seen.iter().max_by_key(|s| s.last_at))?;
    let age = now.saturating_duration_since(chosen.last_at);
    let mut text = format!("{} (id {}", chosen.last_text, chosen.id);
    if chosen.burst > 1 {
        text.push_str(&format!(", {} like it", chosen.burst));
    }
    if age > RECENT {
        text.push_str(&format!(", {:.0} s before the failure", age.as_secs_f64()));
    }
    text.push(')');
    let mut others: Vec<&Seen> = seen.iter().filter(recent).filter(|s| s.id != chosen.id).collect();
    others.sort_by_key(|a| std::cmp::Reverse(a.burst));
    if !others.is_empty() {
        // A burst is counted from its first error with no pause of [`RECENT`]
        // since, which for a state error raised every frame is most of the run.
        let list: Vec<String> = others.iter().take(5).map(|s| format!("id {} ({} without a {} s pause)", s.id, s.burst, RECENT.as_secs())).collect();
        text.push_str(&format!("; other errors still being raised: {}", list.join(", ")));
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const COPY: &str = "ID3D12CommandList::CopyTextureRegion: The source and destination resource formats are incompatible.";
    const STATE: &str = "ID3D12CommandQueue1::ExecuteCommandLists: Using SetComputeRootShaderResourceView on Command List: Resource state is invalid.";

    #[test]
    fn a_flood_of_execute_time_errors_after_the_copy_does_not_hide_it() {
        let t0 = Instant::now();
        let mut seen = Vec::new();
        for i in 0..7 {
            note(&mut seen, 874, COPY, t0 + Duration::from_micros(i));
        }
        // 242 state errors land after the copy's, before the failure.
        for i in 0..242 {
            note(&mut seen, 538, STATE, t0 + Duration::from_millis(1) + Duration::from_micros(i));
        }
        let said = quote(&seen, t0 + Duration::from_millis(5)).unwrap();
        assert!(said.starts_with(COPY), "{said}");
        assert!(said.contains("(id 874, 7 like it)"), "{said}");
        assert!(said.contains("other errors still being raised: id 538 (242 without a 2 s pause)"), "{said}");
    }

    #[test]
    fn errors_another_thread_drained_before_the_failure_are_still_quoted() {
        // The drain notes them; the queue is empty when the failure asks.
        let t0 = Instant::now();
        let mut seen = Vec::new();
        note(&mut seen, 874, COPY, t0);
        let said = quote(&seen, t0 + Duration::from_micros(250)).unwrap();
        assert!(said.starts_with(COPY) && said.ends_with("(id 874)"), "{said}");
    }

    #[test]
    fn an_old_error_is_quoted_with_its_age_rather_than_nothing() {
        let t0 = Instant::now();
        let mut seen = Vec::new();
        note(&mut seen, 538, STATE, t0);
        let said = quote(&seen, t0 + Duration::from_secs(41)).unwrap();
        assert!(said.starts_with(STATE) && said.contains("41 s before the failure"), "{said}");
    }

    #[test]
    fn nothing_seen_quotes_nothing_and_bursts_restart_after_a_pause() {
        assert!(quote(&[], Instant::now()).is_none());
        let t0 = Instant::now();
        let mut seen = Vec::new();
        note(&mut seen, 874, COPY, t0);
        note(&mut seen, 874, COPY, t0 + Duration::from_secs(10));
        assert_eq!(seen[0].burst, 1);
        assert!(recorded(COPY) && !recorded(STATE));
    }
}
