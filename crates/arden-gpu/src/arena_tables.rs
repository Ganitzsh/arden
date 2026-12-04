//! Descriptor tables without per-draw copies (`ARDEN_ARENA_TABLES`, workstream 3 of
//! the parent fork's `ARENA-WORK.md`), and first the count that decides how.
//!
//! A table a draw reads lies in the title's view heap, a ring the title writes for its draws. The layer
//! reads it in one of two ways (`crate::draw`'s `State::tables`):
//! - **afresh**: the table's slots are made again for the draw in dynamic slots of the host heap, as they
//!   are when the draw is recorded. Done for a table that holds a constant buffer (its bytes are copied at
//!   submission and the host wants them 256-byte aligned) or that runs past the host heap;
//! - **in place** (`tables.direct`): the draw reads the host heap's own slots of the title's table,
//!   each brought up to date from the title's record when the draw is recorded.
//!
//! Both are work per draw, and the second is correct only if the title does not write the table's
//! slots again before the card has run the draw: the host slot would show the newer record to the
//! earlier draw. So before choosing a scheme (slot versions made at write time, or none) we count it.
//!
//! **The count** (`ARDEN_TABLE_REWRITES=1`, off; any build): every table a recording's draws read is
//! noted with a hash of the title's records in it as they are when the draw is recorded (those the
//! draw's shaders name, and the whole run from the first slot to the last named). When the list is
//! submitted, and again when it has landed (its host fence completed, or the synchronous submission
//! returned), the records are read again (through `crate::safecopy`: a heap may be gone) and compared.
//! Once a second a line says how many tables were noted, how many differed by submission and by
//! landing, split by how they were read. A table that differs by landing differed at some time before
//! the layer saw the fence, which may be after the card ran the draw: an upper bound. One that differs
//! by submission had certainly changed before the card ran it: a lower bound.
//!
//! **What it counted** (2026-12-03, `rig-builds\bind1`, the drive test with the play settings, Ryzen 7
//! 7800X3D, Radeon RX 7900 XTX; 445 lines, all alike): in a second about 47,400 tables read in place
//! and 156 made afresh, **none changed by submission or by landing** (15 a second changed anywhere in
//! their run after landing); about 162,000 a second more were the same table with the same records
//! read the same way within the last 16 of their list. So the title does not write a table again
//! while a draw that reads it may still run: no slot versions are needed. What is left to take is the
//! work done for every draw on tables already brought up to date.
//!
//! **`ARDEN_ARENA_TABLES=1`** (off; flips with `ARDEN_AB`): a table read in place (no unordered
//! access in it, with light tables' ready views, `ARDEN_TABLES_LIGHT_READY`) that the list brought
//! up to date for the same program, at the same address, with the same records in the slots the
//! program names, in the same ready epoch and frame and for the same tested depth target, is not
//! looked at again (`crate::draw`'s `State::tables`, its `table_memo`): no slot mirrored, no view
//! made readable, nothing stamped. Each of those was done for it by the first draw, and nothing that
//! would undo it can have happened: a record that changed changes the hash, and a change of the
//! list's resource states moves the epoch. The net: one table in `ARDEN_ARENA_TABLES_CHECK` (64)
//! that would be skipped is brought up to date as before, and what work that did is counted by kind
//! ([`MADE`] and on) and warned of once if it would have been wrong ([`WRONG`]): the line
//! `arena tables` says how many.
//!
//! The first version (`bind2`, 2026-12-03, the drive) kept every table it had brought up to date,
//! and its check found work in 9 % of the tables it would have skipped (99 of 1,141 a second,
//! 71,822 skipped). Since then a table is kept only if what the old way would find next is nothing
//! to do: every slot shows its record for good ([`crate::descriptor::host::HostHeap::shows_record`]: not a
//! stand-in for a texture not made yet, nor left for later, both asked again by every draw), shows
//! no window taken over, and every view is known readable at the epoch; and the windows taken over
//! since the start are part of the key (`crate::shadow::taken_over_since`). The check also notes
//! whether the list's state changed ([`STATE`]), which tells a view made readable again, for nothing,
//! from one that needed a barrier.
//!
//! **Measured, and left off** (`bind3`, 2026-12-03, the drive on a quiet PC, play settings, the
//! switch flipped in one run by `ARDEN_AB=12`, 28 phases): correct (25.8 million tables skipped,
//! 409,000 checked, none wrong; the only work found was [`MISS`] without a state change, 100 to 120
//! a second; the picture right), but **slower: 24.3 fps off, 23.2 on** (244 and 309 frames over 50
//! ms a minute). A typical second: 133,000 skipped, 13,300 not kept. So the old way's repeated
//! tables were already cheap (its quick mirror and `READY_VIEWS`), and hashing, keeping and checking
//! them costs more than it saves. The switch stays, off, as the record of that; the count says where
//! the per-draw table time is not: in rewrites or repeats. What is left is the tables a draw meets
//! for the first time (about 47,000 a second), split in diagnostics builds by `direct.mirror`,
//! `direct.ready` and `direct.after` (`ARDEN_CALL_STATS=1`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether tables read in place are looked at once per list, program, records, epoch and frame
/// (`ARDEN_ARENA_TABLES=1`, off; with `ARDEN_AB`, on and off while the title runs).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if HERE.get() {
        return true;
    }
    crate::asked_for!("ARDEN_ARENA_TABLES")
}

/// `ARDEN_ARENA_DIRECT=1` (off; with `ARDEN_AB`, on and off while the title runs): an entry of a
/// table read in place asks whether its slot shows a window taken over (`ARDEN_WINDOW_GROW`, in the
/// play settings) only for a view that is not a texture's, and without a reference to what the slot
/// keeps (`HostHeap::shows_taken_over_lean`).
///
/// Why: `bind3diag` (2026-12-03, the drive, `ARDEN_CALL_STATS=1`) split `tables.direct`, 53 ms a
/// frame of the list threads in 10,252 calls, into 64,804 entries a frame: `direct.mirror` (the slot
/// brought up to date) 0.30 us each, 19.6 ms; `direct.ready` 0.29 us, 18.5 ms; `direct.after` 0.04 us,
/// 2.5 ms; the rest the timers' own cost (three a entry) and the call's lookups. `direct.ready` begins
/// with that question, asked of every entry while any window is taken over: the slot's lock, an
/// AddRef and a Release of the resource it keeps (a texture all list threads read at once: its count
/// is one cache line they pass round), the windows' read lock (one for all threads) and a search.
/// A window is a buffer's host copy; a slot keeps one only for a buffer view (`make_twinned`): a
/// texture's view, placed or not, keeps a texture or a stand-in. With light tables what is read in
/// place is nearly all textures.
///
/// Measured: `bind4` (the drive, 28 phases in one run) off 23.0 fps and 305 frames over 50 ms a
/// minute, on 23.8 and 270, picture right; `bind5` held 23.8 with it on. Kept, for the play settings.
///
/// Also with it: a table's entries take the heap of the entry before when it holds them, instead
/// of looking through the bound heaps for each (`State::table_entry`).
pub(crate) fn direct_lean() -> bool {
    crate::asked_for!("ARDEN_ARENA_DIRECT")
}

/// `ARDEN_ARENA_QUICK=1` (off; with `ARDEN_AB`, on and off while the title runs): an entry of a
/// table read in place whose host slot shows its record already and stays so, whose view still
/// exists, and which the thread knows readable at the list's epoch is stamped and left, before the
/// slot is brought up to date the long way (`crate::draw`'s `State::table_entry`).
///
/// Why: in `bind3diag` `direct.mirror` was 0.30 us an entry, 19.6 ms a frame, and nearly all of it
/// the quick answer of `HostHeap::mirror`: the record read, the slot's key compared, and the view
/// found again (`crate::descriptor::view_at`) for an entry of the views' table under their read
/// lock, which all list threads take for every entry, and copied (124 bytes); then a flusher made and
/// dropped for the call. The view was wanted only to know it still exists and whether it is a
/// texture's. Both are kept where no lock is needed: the generation of each entry of the views'
/// table (`crate::descriptor::live`, set where it changes, under that lock) and the kind of the view
/// each slot was made from, beside its key (`HostHeap::shows_record_texture`). What the long way does
/// for such an entry (`ARDEN_ARENA_DIRECT`'s question of a window taken over, the stamp) is done
/// the same; anything else goes the long way.
///
/// Measured, and left off: `bind5` (2026-12-03, the drive, 28 phases in one run, with
/// `ARDEN_ARENA_DIRECT=1`) 23.8 fps and 285 frames over 50 ms a minute off, 23.9 and 278 on:
/// nothing past the noise. The views' lock was not where the list threads waited.
pub(crate) fn quick() -> bool {
    #[cfg(test)]
    if QUICK_HERE.get() {
        return true;
    }
    crate::asked_for!("ARDEN_ARENA_QUICK")
}

#[cfg(test)]
thread_local! {
    /// [`quick`] on for this thread's test, and the entries it took since set to 0.
    pub(crate) static QUICK_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static QUICK_HITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// On for this thread's test.
    pub(crate) static HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One table in this many that would be skipped is brought up to date as before, and whether that
/// did any work is counted (`ARDEN_ARENA_TABLES_CHECK=<n>`, 64; 0: none).
fn check_every() -> u32 {
    static EVERY: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("ARDEN_ARENA_TABLES_CHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64))
}

/// Whether this table, which would be skipped, is checked instead ([`check_every`]).
pub(crate) fn check_this() -> bool {
    thread_local! {
        static SEEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let every = check_every();
    every != 0
        && SEEN.with(|seen| {
            let n = seen.get().wrapping_add(1);
            seen.set(n);
            n % every == 0
        })
}

/// The kinds of work an entry of a table read in place did (`crate::draw`'s `State::table_entry`):
/// its host slot made from the record ([`MADE`]); made again on a longer window ([`AGAIN`]); its
/// view made readable through a slot no shader sampled lately, which is not remembered ([`IDLE`]);
/// made readable since the thread's knowledge of ready views had it not ([`MISS`]); made readable
/// with no such knowledge ([`PLAIN`]); and, of any of them, the list's state changed ([`STATE`]: a
/// barrier recorded, a texture first used, a copy refreshed).
///
/// What the old way does again for a table already brought up to date is not all work a skip
/// leaves undone: the thread's knowledge of ready views (`READY_VIEWS`) is the thread's, and is
/// forgotten when the thread records another list or the list moves to another thread, so a view the
/// list made readable is asked again ([`MISS`]) and finds it so. Wrong would be a skip of a slot
/// made, a window taken over, or a change of the list's state: [`WRONG`].
pub(crate) const MADE: u8 = 1;
pub(crate) const AGAIN: u8 = 2;
pub(crate) const IDLE: u8 = 4;
pub(crate) const MISS: u8 = 8;
pub(crate) const PLAIN: u8 = 16;
pub(crate) const STATE: u8 = 32;
const WRONG: u8 = MADE | AGAIN | STATE;
const KINDS: usize = 6;

/// Tables skipped; checked; checked that did work, by kind of work ([`MADE`] and on) and those
/// that would have been wrong ([`WRONG`]); tables brought up to date but not kept, for a slot or a
/// view left to be asked again.
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static CHECKED_KINDS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static CHECKED_WRONG: AtomicU64 = AtomicU64::new(0);
static UNSETTLED: AtomicU64 = AtomicU64::new(0);

/// A table was skipped.
pub(crate) fn skipped() {
    SKIPPED.fetch_add(1, Relaxed);
}

/// A table was brought up to date and not kept: a slot or a view of it is asked again by the next
/// draw ([`MADE`]'s stand-ins, [`IDLE`], views left for want of room).
pub(crate) fn unsettled() {
    UNSETTLED.fetch_add(1, Relaxed);
}

/// A table that would have been skipped was brought up to date as before; `worked`: the kinds of
/// work that did.
pub(crate) fn checked(worked: u8) {
    CHECKED.fetch_add(1, Relaxed);
    for (k, count) in CHECKED_KINDS.iter().enumerate() {
        if worked & (1 << k) != 0 {
            count.fetch_add(1, Relaxed);
        }
    }
    if worked & WRONG != 0 {
        CHECKED_WRONG.fetch_add(1, Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(worked, "ARDEN_ARENA_TABLES: a table it skips would have made a slot or changed the list's state (counted in the 'arena tables' line)"));
    }
}

/// Whether the count is on (`ARDEN_TABLE_REWRITES=1`; with `ARDEN_AB`, on and off while the title runs).
pub(crate) fn counting() -> bool {
    crate::asked_for!("ARDEN_TABLE_REWRITES")
}

/// How a draw read a table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Read {
    /// Made afresh in dynamic slots: what the draw reads was copied when it was recorded.
    Fresh,
    /// The host heap's own slots of the title's table.
    Direct,
    /// Read at an earlier table of the same views (`ARDEN_TABLES_LIGHT_SAME`).
    Again,
}

impl Read {
    fn index(self) -> usize {
        match self {
            Read::Fresh => 0,
            Read::Direct => 1,
            Read::Again => 2,
        }
    }
}

/// A table noted for a draw.
struct Noted {
    /// The table's first slot, in title memory.
    at: u64,
    /// Slots from the first to the last the draw's shaders name.
    slots: u32,
    /// The slots the shaders name, one bit each (the first 64).
    named: u64,
    /// Hashes of the named slots' records and of the whole run.
    named_hash: u64,
    whole_hash: u64,
    read: Read,
    /// Differed already at submission.
    at_submission: bool,
}

/// What a recording's draws read through tables, kept with the list's state until it lands.
#[derive(Default)]
pub(crate) struct Seen {
    tables: Vec<Noted>,
    submitted: bool,
}

/// The most tables a recording keeps for the count (some 23,000 tables a frame of 5.8 slots: a list
/// rarely has more than a few thousand).
const MOST: usize = 16_384;

/// One slot's record words as the descriptor code writes them (tag, view index, generation), and
/// whether they could be read.
fn record(at: u64) -> Option<[u32; 3]> {
    let mut words = [0u32; 3];
    // SAFETY: our own buffer of 12 bytes; a page of the title's that is gone fails the copy, and
    // `crate::safecopy::on` is asked first.
    let read = crate::safecopy::on() && unsafe { crate::safecopy::copy(words.as_mut_ptr().cast(), at as *const u8, 12) };
    read.then_some(words)
}

/// A hash of the records of a table's slots, those named by `named` or all `slots` of the run. `None`
/// if a page could not be read.
fn hash(at: u64, slots: u32, named: Option<u64>) -> Option<u64> {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for k in 0..slots {
        if let Some(bits) = named
            && (k >= 64 || bits & (1 << k) == 0)
        {
            continue;
        }
        let [a, b, c] = record(at + u64::from(k) * 32)?;
        h = (h ^ (u64::from(a) << 32 | u64::from(b))).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        h = (h ^ u64::from(c) ^ u64::from(k)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    Some(h)
}

/// The counts since the last line: tables noted; differing by submission, by landing (in the named
/// slots), by landing anywhere in the run; for each way of reading. And tables a recording noted twice
/// with the same records (not counted again), those not read back (a page gone), and the whole.
static NOTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BY_SUBMISSION: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BY_LANDING: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BY_LANDING_WHOLE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static REPEATED: AtomicU64 = AtomicU64::new(0);
static UNREAD: AtomicU64 = AtomicU64::new(0);
static LANDED_LISTS: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// Entries of tables read in place (`tables.direct`): the slot showed the record already; it was made
/// from the record for this draw; no view there.
static ENTRIES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// An entry of a table read in place was brought up to date: `Some(true)` if its host slot was made
/// for this draw (the record had changed), `Some(false)` if it showed it already, `None` if the slot
/// holds no view.
pub(crate) fn entry(made: Option<bool>) {
    let i = match made {
        Some(false) => 0,
        Some(true) => 1,
        None => 2,
    };
    ENTRIES[i].fetch_add(1, Relaxed);
}

impl Seen {
    /// A draw being recorded reads the table at `at` (`slots` from its first, `named` those its shaders
    /// name), as `read`.
    pub(crate) fn note(&mut self, at: u64, slots: u32, named: u64, read: Read) {
        if self.tables.len() >= MOST || slots == 0 {
            return;
        }
        let (Some(named_hash), Some(whole_hash)) = (hash(at, slots, Some(named)), hash(at, slots, None)) else {
            UNREAD.fetch_add(1, Relaxed);
            return;
        };
        // The same table with the same records, read the same way, a few draws ago: once is enough.
        if self
            .tables
            .iter()
            .rev()
            .take(16)
            .any(|t| t.at == at && t.slots == slots && t.whole_hash == whole_hash && t.read == read && t.named == named)
        {
            REPEATED.fetch_add(1, Relaxed);
            return;
        }
        NOTED[read.index()].fetch_add(1, Relaxed);
        self.tables.push(Noted { at, slots, named, named_hash, whole_hash, read, at_submission: false });
    }

    /// The list was submitted: the tables whose named records differ now.
    pub(crate) fn submitted(&mut self) {
        if self.submitted {
            return;
        }
        self.submitted = true;
        for t in &mut self.tables {
            if hash(t.at, t.slots, Some(t.named)).is_some_and(|h| h != t.named_hash) {
                t.at_submission = true;
                BY_SUBMISSION[t.read.index()].fetch_add(1, Relaxed);
            }
        }
    }

    /// The list has landed: the tables whose records differ now; then forgotten, and once a second the
    /// counts are logged. Returns how many differed by landing in their named slots.
    pub(crate) fn landed(&mut self) -> u32 {
        if self.tables.is_empty() && !self.submitted {
            if on() {
                log();
            }
            return 0;
        }
        self.submitted();
        let mut changed = 0;
        for t in self.tables.drain(..) {
            let i = t.read.index();
            match hash(t.at, t.slots, Some(t.named)) {
                Some(h) if t.at_submission || h != t.named_hash => {
                    BY_LANDING[i].fetch_add(1, Relaxed);
                    changed += 1;
                }
                None => {
                    UNREAD.fetch_add(1, Relaxed);
                }
                _ => {}
            }
            if hash(t.at, t.slots, None).is_some_and(|h| h != t.whole_hash) {
                BY_LANDING_WHOLE[i].fetch_add(1, Relaxed);
            }
        }
        self.submitted = false;
        LANDED_LISTS.fetch_add(1, Relaxed);
        log();
        changed
    }
}

/// Once a second: the counts since the last line.
fn log() {
    let now = crate::host::now_ms();
    let last = LOGGED.load(Relaxed);
    if now < last + 1000 || LOGGED.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    if last == 0 {
        return;
    }
    let seconds = format!("{:.2}", (now - last) as f64 / 1000.0);
    let checked = CHECKED.swap(0, Relaxed);
    let skipped = SKIPPED.swap(0, Relaxed);
    if on() || skipped != 0 || checked != 0 {
        let kinds = CHECKED_KINDS.each_ref().map(|c| c.swap(0, Relaxed));
        tracing::info!(
            %seconds,
            skipped,
            not_kept = UNSETTLED.swap(0, Relaxed),
            checked,
            checked_wrong = CHECKED_WRONG.swap(0, Relaxed),
            checked_by_kind = format_args!(
                "made {} again {} idle {} miss {} plain {} state {}",
                kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5]
            ),
            "arena tables"
        );
    }
    if !counting() {
        return;
    }
    let take = |a: &[AtomicU64; 3]| a.each_ref().map(|c| c.swap(0, Relaxed));
    let (noted, submission, landing, whole) = (take(&NOTED), take(&BY_SUBMISSION), take(&BY_LANDING), take(&BY_LANDING_WHOLE));
    let entries = take(&ENTRIES);
    tracing::info!(
        %seconds,
        lists = LANDED_LISTS.swap(0, Relaxed),
        fresh = format_args!("{} noted, {} changed by submission, {} by landing ({} anywhere in the run)", noted[0], submission[0], landing[0], whole[0]),
        direct = format_args!("{} noted, {} changed by submission, {} by landing ({} anywhere in the run)", noted[1], submission[1], landing[1], whole[1]),
        again = format_args!("{} noted, {} changed by submission, {} by landing ({} anywhere in the run)", noted[2], submission[2], landing[2], whole[2]),
        direct_entries = format_args!("{} shown already, {} made for the draw, {} no view", entries[0], entries[1], entries[2]),
        repeated = REPEATED.swap(0, Relaxed),
        unread = UNREAD.swap(0, Relaxed),
        "table rewrites"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table in our own memory, as the descriptor code writes records: changed records are seen at
    /// submission and at landing, the same ones are not, and a table noted twice is kept once.
    #[test]
    fn rewrites_are_seen_by_submission_and_landing() {
        let mut heap = vec![[0u32; 8]; 8];
        for (k, slot) in heap.iter_mut().enumerate() {
            slot[..3].copy_from_slice(&[0x5649_4557, k as u32, 1]);
        }
        let at = heap.as_ptr() as u64;
        let mut seen = Seen::default();
        // Slots 0 and 2 named, a run of 4.
        seen.note(at, 4, 0b101, Read::Direct);
        seen.note(at, 4, 0b101, Read::Direct);
        assert_eq!(seen.tables.len(), 1);
        seen.note(at + 4 * 32, 2, 0b11, Read::Fresh);
        assert_eq!(seen.tables.len(), 2);
        // Slot 1 (in the run, not named) and slot 5 (the second table's) change before submission.
        heap[1][2] = 2;
        heap[5][1] = 99;
        std::hint::black_box(&heap);
        seen.submitted();
        assert!(!seen.tables[0].at_submission, "a slot not named changed");
        assert!(seen.tables[1].at_submission);
        // Slot 2 changes after submission, before landing.
        heap[2][1] = 77;
        std::hint::black_box(&heap);
        // Both tables: the first by its slot 2, the second since submission.
        assert_eq!(seen.landed(), 2);
        assert!(seen.tables.is_empty());
    }

    #[test]
    fn unchanged_tables_are_not_counted() {
        let mut heap = vec![[7u32; 8]; 4];
        let at = heap.as_mut_ptr() as u64;
        let mut seen = Seen::default();
        seen.note(at, 4, 0b1111, Read::Again);
        seen.submitted();
        assert!(!seen.tables[0].at_submission);
        assert_eq!(hash(at, 4, Some(0b1111)), Some(seen.tables[0].named_hash));
        assert_eq!(seen.landed(), 0);
        assert!(seen.tables.is_empty());
    }
}
