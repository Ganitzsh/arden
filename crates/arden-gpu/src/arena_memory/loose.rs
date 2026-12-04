//! `ARDEN_ARENA_WINDOWS=1` (off by default; with `ARDEN_ARENA_MEMORY`
//! on): `SLOT_MEMORY`'s directory names the card copies of the windows of
//! title memory above 4 GiB that root views read, and each list asks for a
//! window it reads once, not at every draw.
//!
//! Why (the census of 12-03, run 175956, the drive): the title binds
//! 7,400-10,200 root views a frame above 4 GiB, all in windows of loose
//! memory, over 2,100-2,700 distinct 64 KiB pages; each bind looks its window
//! up and asks for it to be refreshed (`bind.roots`, 47 ms a frame over the
//! list threads; the asks are steps the submission's flushes sift). Of those
//! pages the CPU rewrites 33-40 a frame. arena-shader's root views read by
//! address (`ARDEN_ARENA_ROOTS`) need every page to have a current copy in
//! the directory, and these had none: they were drawn black (aroots2b).
//!
//! Why the windows' own copies and no copy of ours: the skinning passes
//! write the title's vertex streams through these windows' copies, and the
//! old path lands what they wrote in title memory afterwards. A second copy
//! would read the CPU's old bytes until the next submission (arena1's grey
//! faces). The window's copy is where the draws and the skinning already
//! are, and it costs no memory.
//!
//! What is done:
//! - [`held`] (arena-shader's bind path asks it for a root view's range,
//!   with the list): the window `crate::shadow::find_stream` gives for the
//!   address, if it is a plain window with a copy on the card, gets a number
//!   (`crate::memory::card_copy`) and its whole 64 KiB pages are named in
//!   the directory, read-only (stores by address there would be lost to
//!   the landing). If the range lies in a held window, the list asks for
//!   that window whole, once (`HostList::defer_refresh` keeps one step a
//!   window and list): the list's submission brings it up to date with the
//!   rest, copying what the write watch says was written, and the step
//!   holds the copy until the list is reset. A range that runs from one
//!   held window into the next (a root view's 64 KiB past its window's
//!   end) is held when the first ends on a page's line, and both are asked
//!   for; the next is taken if the table has it, none is made for a tail.
//! - [`submitting`] (at each submission, nothing asked): windows the table
//!   no longer has (taken over by a grown one) are let go, and those no
//!   list has read for [`IDLE`] submissions; then over [`cap`] the least
//!   recently read that no list has read for [`KEEP`] submissions. The
//!   numbers the fence has passed are given back.
//! - The held bytes are capped, softly ([`cap`], `ARDEN_ARENA_WINDOWS_MB`,
//!   2,048 by default): a held window cannot be let go by the old path's sweep
//!   (we hold it). A window let go is marked so in the directory
//!   (`crate::memory::card_withdrawn`): draws recorded after do not take its
//!   pages as current and read them the old way (or [`held`] takes it
//!   again), but its entries stay for the lists recorded before, which
//!   asked for it themselves. Its entries go and its number is given back
//!   when the fence has passed [`RETIRE`] more values. (arenaroots2, run
//!   210056, emptied them at once: lists recorded before and submitted
//!   after found pages with no copy.)
//!
//! arenaroots1 (12-03, run 201030, the drive, with arena-shader's roots read
//! by address) asked every held window at every submission, and looked
//! each up at its start to see whether it was still the table's: 296
//! windows held, the submitting thread 40.1 ms in its submissions against
//! roots7's 28.4 (12,551 asks a frame against 6,933: about 300 windows at
//! each of 20 submissions, nearly all copying nothing), and 8,064 windows
//! let go and 8,359 taken in eight minutes but 171 numbers given back: the
//! lookup at a window's start gave another copy (a title buffer holding
//! that address), so a window still the table's was let go and taken
//! again by the next draw. Now only the lists that read a window ask for
//! it, and whether a window is the table's is looked at in the table
//! (`crate::shadow::loose_current`, one read lock a submission).
//!
//! shortcut: only whole 64 KiB pages of a window are named (a window that
//! begins inside a page leaves that page to the old path); a page named by
//! another held window keeps that one.
//! shortcut: what was read last is told by submissions, not by the frame,
//! and a window is let go whole.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

use crate::host::HostList;
use crate::shadow::Shadow;

const K64: u64 = 64 << 10;
/// Title memory below this is renderer port 1's (in place, `in_place`).
const LOW: u64 = 1 << 32;
/// Fence values a let-go window is kept and asked for before its number
/// is given back (as `in_place`).
const RETIRE: u64 = 256;
/// Submissions a window over the cap must have gone unread before it is let
/// go (about three frames of the drive's 20 submissions a frame).
const KEEP: u64 = 64;
/// Submissions after which a window no list has read is let go, cap or not
/// (about 10 s on the drive, 20 submissions a frame at 20 frames a second:
/// the old path's sweep lets windows go after 10 s unasked). arenaroots2
/// (run 210056) held 276 MB of windows unread for over a minute and 556 MB
/// unread 10-60 s, against 83 and 407 MB without the switch, with the
/// card's memory full and textures waiting for room.
const IDLE: u64 = 4096;

/// Whether held windows are on: `ARDEN_ARENA_WINDOWS=1` with the
/// directory on (`ARDEN_ARENA_MEMORY`). Read once: the numbers given out
/// are the run's.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("ARDEN_ARENA_WINDOWS").is_some_and(|v| v == "1") && super::on();
        if on {
            tracing::info!(mb = cap() >> 20, "arena windows (ARDEN_ARENA_WINDOWS=1): root views' windows above 4 GiB named in the directory and brought up to date once per submission");
        }
        on
    })
}

/// The most bytes of windows held: `ARDEN_ARENA_WINDOWS_MB`, 2,048 by
/// default.
fn cap() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("ARDEN_ARENA_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2048) << 20)
}

struct Held {
    shadow: Arc<Shadow>,
    number: u32,
    /// The title addresses named in the directory: whole pages of the window.
    first: u64,
    end: u64,
    /// The submission ([`SUBMISSIONS`]) a list last read it in.
    read: AtomicU64,
}

/// Submissions so far: what was read last is told by them.
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

impl Held {
    /// The title pages named.
    fn pages(&self) -> std::ops::Range<u64> {
        self.first / K64..self.end.div_ceil(K64)
    }
}

#[derive(Default)]
struct State {
    /// By the first address named.
    held: BTreeMap<u64, Held>,
    bytes: u64,
    /// Let go: still asked for, given back when the fence passes the value.
    retired: Vec<(Held, u64)>,
    /// Windows refused (not on the card, or no number): start to end, so
    /// asks in them are answered without a lookup in the table; forgotten
    /// at each submission.
    refused: BTreeMap<u64, u64>,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    taken: u64,
    let_go: u64,
    given_back: u64,
}

static STATE: RwLock<Option<State>> = RwLock::new(None);
/// Taking a window is one at a time (the lookup and the numbering).
static TAKING: Mutex<()> = Mutex::new(());

fn state() -> std::sync::RwLockReadGuard<'static, Option<State>> {
    STATE.read().unwrap_or_else(|e| e.into_inner())
}

fn state_mut() -> std::sync::RwLockWriteGuard<'static, Option<State>> {
    STATE.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[address, address + len)` lies in a window held here: its pages
/// are named in the directory, and `list` has asked for the window (once a
/// list), so a draw that reads the range by address need bind and ask for
/// nothing more. A window not held yet is taken here if it can be (above
/// 4 GiB, a plain window with a copy on the card). `false` with the switch
/// off.
// (Its caller, the bind of root views read by address, is arena-shader's:
// on this branch alone nothing reads by address, so nothing is held.)
#[allow(dead_code)]
pub(crate) fn held(list: &HostList, address: u64, len: u64) -> bool {
    on() && asked(list, address, len)
}

/// [`held`] with the switch on.
fn asked(list: &HostList, address: u64, len: u64) -> bool {
    match held_windows(address, len) {
        Some(windows) => {
            for window in &windows {
                let (start, len) = window.span();
                list.defer_refresh(window, start as usize, len as usize);
            }
            true
        }
        None => false,
    }
}

/// Most windows a range is looked for in ([`looked_up`]): a root view's
/// 64 KiB runs into the next window at most.
const HOPS: usize = 3;

/// The held windows `[address, address + len)` lies in, one after the
/// other, those it reaches taken first if they can be.
fn held_windows(address: u64, len: u64) -> Option<Vec<Arc<Shadow>>> {
    if address < LOW {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    for _ in 0..HOPS {
        match looked_up(address, end) {
            Look::Held(windows) => return Some(windows),
            Look::Not => return None,
            Look::Missing(at) => take(at),
            Look::Beyond(at) => {
                // (A window there already: none is made for a root view's
                // tail.)
                let _one = TAKING.lock().unwrap_or_else(|e| e.into_inner());
                match crate::shadow::loose_holding(at) {
                    Some(window) if !lies_in_held(at, at + 1) => take_window(window),
                    Some(_) => {}
                    None => return None,
                }
            }
        }
    }
    match looked_up(address, end) {
        Look::Held(windows) => Some(windows),
        _ => None,
    }
}

/// What [`looked_up`] finds for a range.
enum Look {
    /// It lies in these held windows, one after the other (each marked read
    /// in this submission).
    Held(Vec<Arc<Shadow>>),
    /// Not held: refused since the last submission at the address the
    /// windows reach, or they do not join on a page's line.
    Not,
    /// The table must be asked for the window at this address.
    Missing(u64),
    /// The range runs on past a held window's end to this address, where no
    /// window is held.
    Beyond(u64),
}

/// Whether `[address, end)` lies in held windows: in one, or running from
/// one into the next (a root view's 64 KiB past its window's end, into the
/// next cell's), each window's end on a page's line so that every page is
/// named under a window that holds all of it (arenaroots2's census of roots
/// bound all the same: 'running past its window's end'). One read lock: the
/// hit of every root view read by address.
fn looked_up(address: u64, end: u64) -> Look {
    let s = state();
    let Some(s) = s.as_ref() else { return Look::Missing(address) };
    let now = SUBMISSIONS.load(Ordering::Relaxed);
    let mut windows = Vec::new();
    let mut at = address;
    while windows.len() < HOPS {
        let Some((_, h)) = s.held.range(..=at).next_back().filter(|(_, h)| at >= h.first && at < h.end) else {
            let refused = s.refused.range(..=at).next_back().is_some_and(|(_, &e)| at < e);
            return match (refused, windows.is_empty()) {
                (true, _) => Look::Not,
                (false, true) => Look::Missing(at),
                (false, false) => Look::Beyond(at),
            };
        };
        // (Stored only when it changes: draws of every list thread read
        // the same windows.)
        if h.read.load(Ordering::Relaxed) != now {
            h.read.store(now, Ordering::Relaxed);
        }
        windows.push(h.shadow.clone());
        if end <= h.end {
            return Look::Held(windows);
        }
        if !h.end.is_multiple_of(K64) {
            // (Its last page is named under it, and holds no more of the
            // title's memory than it does.)
            return Look::Not;
        }
        at = h.end;
    }
    Look::Not
}

fn lies_in_held(address: u64, end: u64) -> bool {
    matches!(looked_up(address, end), Look::Held(_))
}

/// The window at `address`, taken if it can be.
fn take(address: u64) {
    let _one = TAKING.lock().unwrap_or_else(|e| e.into_inner());
    if lies_in_held(address, address + 1) {
        return;
    }
    if let Some(shadow) = crate::shadow::find_stream(address) {
        take_window(shadow);
    }
}

/// `shadow` taken if it can be: a window above 4 GiB whose copy is on the
/// card. One still in the PC's memory is not: held, it would never go to
/// the card (`crate::shadow`'s late move takes only windows nothing else
/// holds); it is looked at again after the next submission.
fn take_window(shadow: Arc<Shadow>) {
    let (start, len) = shadow.span();
    let (first, end) = (start.next_multiple_of(K64), start + len);
    if first >= end || start < LOW || !shadow.plain_card_window() {
        refuse(start, end);
        return;
    }
    // Let go and not given back yet: taken again under its number (another
    // would leave two holders of one card, the first giving it back under
    // the second).
    let again = {
        let mut guard = state_mut();
        let s = guard.get_or_insert_with(State::default);
        if s.held.contains_key(&first) {
            // This window, asked for in the page it begins inside, or another
            // that begins in the same page (which keeps it): what of it is not
            // held is answered from here on until the submission.
            s.refused.insert(start, end);
            return;
        }
        s.retired.iter().position(|r| Arc::ptr_eq(&r.0.shadow, &shadow)).map(|i| s.retired.swap_remove(i).0)
    };
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (shadow.buffer.GetGPUVirtualAddress(), shadow.buffer.GetDesc().Width) };
    let number = match &again {
        Some(h) => h.number,
        None => match crate::memory::card_copy(&shadow.buffer, width) {
            Some(n) => n,
            None => {
                refuse(start, end);
                return;
            }
        },
    };
    let held = Held { shadow, number, first, end, read: AtomicU64::new(SUBMISSIONS.load(Ordering::Relaxed)) };
    let pages = held.pages().map(|page| (page, held.shadow.gpu(page * K64) - base));
    crate::memory::card_pages(number, pages, true);
    let mut guard = state_mut();
    let s = guard.get_or_insert_with(State::default);
    s.bytes += len;
    s.stats.taken += 1;
    s.held.insert(first, held);
}

fn refuse(start: u64, end: u64) {
    state_mut().get_or_insert_with(State::default).refused.insert(start, end);
}

/// At a submission, before its lists' steps are gathered: held windows
/// the table no longer has are let go, then over the cap the least recently
/// read, and the numbers the fence has passed are given back. Nothing is
/// asked for here: the lists that read a window asked for it ([`held`]).
/// `last`: the fence value of the submission before.
pub(crate) fn submitting(fence: &ID3D12Fence, last: u64) {
    if on() {
        // A window the table has replaced (grown, `ARDEN_WINDOW_GROW`) is
        // let go: draws find the new one.
        let current = |w: &[Arc<Shadow>]| crate::shadow::loose_current(w);
        // SAFETY: a live fence.
        submit_now(unsafe { fence.GetCompletedValue() }, last, cap(), &current);
    }
}

fn submit_now(completed: u64, last: u64, cap: u64, current: &dyn Fn(&[Arc<Shadow>]) -> Vec<bool>) {
    let now = SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    // (The table is looked in with no lock of ours held.)
    let stale: Vec<u64> = {
        let (at, windows): (Vec<u64>, Vec<Arc<Shadow>>) = state().as_ref().map_or_else(Default::default, |s| s.held.iter().map(|(&at, h)| (at, h.shadow.clone())).unzip());
        let current = if windows.is_empty() { Vec::new() } else { current(&windows) };
        at.into_iter().zip(current).filter(|&(_, is)| !is).map(|(at, _)| at).collect()
    };
    let mut done = Vec::new();
    {
        let mut guard = state_mut();
        let Some(s) = guard.as_mut() else { return };
        s.refused.clear();
        // Unread for [`IDLE`] submissions, cap or not: the old path's sweep
        // lets such a window go, and held it could not.
        let mut over: Vec<u64> = s.held.iter().filter(|&(at, h)| !stale.contains(at) && h.read.load(Ordering::Relaxed) + IDLE <= now).map(|(&at, _)| at).collect();
        let bytes = s.bytes - stale.iter().chain(&over).filter_map(|at| s.held.get(at)).map(|h| h.shadow.span().1).sum::<u64>();
        if bytes > cap {
            // The least recently read first; of those read together, the
            // first taken (the lower address).
            let mut by_read: Vec<(u64, u64, u64)> = s.held.iter().filter(|(at, _)| !stale.contains(at) && !over.contains(at)).map(|(&at, h)| (h.read.load(Ordering::Relaxed), at, h.shadow.span().1)).collect();
            by_read.sort_unstable();
            let mut bytes = bytes;
            for (read, at, len) in by_read {
                // (Not one read in the last [`KEEP`] submissions: a window
                // read lately would be taken again by the next draw.)
                if bytes <= cap || read + KEEP > now {
                    break;
                }
                over.push(at);
                bytes -= len;
            }
        }
        for at in stale.into_iter().chain(over) {
            if let Some(h) = s.held.remove(&at) {
                s.bytes -= h.shadow.span().1;
                crate::memory::card_withdrawn(h.number);
                s.stats.let_go += 1;
                s.retired.push((h, last + RETIRE));
            }
        }
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut s.retired).into_iter().partition(|r| r.1 <= completed);
        s.retired = kept;
        s.stats.given_back += gone.len() as u64;
        done.extend(gone);
    }
    // (Outside the state's lock: `memory`'s is taken.)
    for (h, _) in done {
        crate::memory::card_released_in(h.number, h.pages());
    }
    line();
}

/// Every [`EVERY`]: windows held, their bytes, and since the start taken,
/// let go and given back.
fn line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    let [held, bytes, taken, let_go, given_back] = counts();
    tracing::info!(
        "arena windows (ARDEN_ARENA_WINDOWS=1): {held} windows held ({} MB of title memory), since the start {taken} taken, {let_go} let go, {given_back} given back",
        bytes >> 20
    );
}

/// How often [`line`] is logged.
const EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Windows held, their bytes, and since the start taken, let go and given
/// back.
fn counts() -> [u64; 5] {
    let s = state();
    s.as_ref().map_or([0; 5], |s| [s.held.len() as u64, s.bytes, s.stats.taken, s.stats.let_go, s.stats.given_back])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window above 4 GiB with its copy on the host adapter's card: taken,
    /// its whole pages are in the directory under the window's own copy (a
    /// window beginning inside a page leaves that page out), and a list that
    /// reads it asks for it whole once, however many times it reads; a
    /// range running from one held window into the next, the first ending on
    /// a page's line, is held, and both are asked for; a submission asks for
    /// nothing. Let go (replaced in the table, over the
    /// cap once unread for `KEEP` submissions, or unread for `IDLE`), its
    /// entries stay, marked as being let go; taken again meanwhile, it keeps
    /// its number and the mark goes; the fence passed, its entries go and
    /// the number is given back. With no adapter, or windows not on the
    /// card, it returns.
    #[test]
    fn a_window_root_views_read_is_named_asked_once_a_list_and_let_go_after_the_fence() {
        use crate::memcalls::sys as mem;
        // (One at a time with the other tests that number cards: in_place's
        // takes a number given back.)
        let _turn = crate::indirect::tests::warp_turn();
        let Some(host) = crate::host::host() else { return };
        let Ok(list) = host.new_list() else { return };
        const LEN: usize = 8 << 16;
        // SAFETY: private memory of the test's own above 4 GiB, as the
        // title's loose memory is, below the directory's end (2^21 pages of
        // 64 KiB: 128 GiB).
        let base = unsafe { mem::VirtualAlloc(0x1e_0000_0000usize as *const _, LEN, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as u64;
        if base == 0 {
            return;
        }
        let free = || {
            // SAFETY: the test's own allocation; nothing of ours copies it any more.
            unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
        };
        // From inside the first page: pages 1 to 7 are named.
        let Some(window) = crate::shadow::by_address(base + 0x100, LEN as u64 - 0x100) else {
            free();
            return;
        };
        let always = |w: &[Arc<Shadow>]| vec![true; w.len()];
        take_window(window.clone());
        let at = base + 3 * K64 + 0x40;
        assert!(lies_in_held(at, at + 256), "taken");
        assert!(lies_in_held(base + K64, base + LEN as u64));
        assert!(!lies_in_held(base + 0x100, base + 0x200), "the page it begins inside is left out");
        assert!(crate::memory::holds_card(&window.buffer), "named under the window's own copy");
        let number = |w: &Arc<Shadow>| state().as_ref().and_then(|s| s.held.values().find(|h| Arc::ptr_eq(&h.shadow, w)).map(|h| h.number));
        let first = number(&window).expect("held");
        // Read three times by one list: asked for whole once.
        assert!(asked(&list, at, 256));
        assert!(asked(&list, at + K64, 4));
        assert!(asked(&list, base + K64, LEN as u64 - K64));
        assert_eq!(list.refresh_steps_of(&window), 1, "asked for whole once");
        // Two windows one after the other, the first ending on a page's line:
        // a range from one into the other lies in held windows, and the list
        // asks for both.
        // SAFETY: as above.
        let pair = unsafe { mem::VirtualAlloc(0x1e_1000_0000usize as *const _, 2 * LEN, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as u64;
        let pair_windows = (pair != 0).then(|| (crate::shadow::by_address(pair, LEN as u64), crate::shadow::by_address(pair + LEN as u64, LEN as u64)));
        if let Some((Some(a), Some(b))) = &pair_windows {
            take_window(a.clone());
            take_window(b.clone());
            let Ok(list3) = host.new_list() else { return };
            let tail = pair + LEN as u64 - 0x100;
            assert!(asked(&list3, tail, K64), "runs from one held window into the next");
            assert_eq!((list3.refresh_steps_of(a), list3.refresh_steps_of(b)), (1, 1), "both asked for");
            assert!(!lies_in_held(tail, pair + 3 * LEN as u64), "not past the second");
        }
        let Ok(list2) = host.new_list() else { return };
        submit_now(0, 0, u64::MAX, &always);
        assert_eq!(list2.refresh_steps_of(&window), 0, "a submission asks for nothing");
        // Over the cap, but read lately: kept.
        submit_now(0, 0, 0, &always);
        assert!(lies_in_held(at, at + 256), "read within KEEP submissions");
        // Replaced in the table: let go; its entries stay for the lists
        // recorded before, marked as being let go.
        let page = at / K64;
        assert_eq!(crate::memory::named(page), Some((first as usize, false)));
        let replaced = |w: &[Arc<Shadow>]| w.iter().map(|w| !Arc::ptr_eq(w, &window)).collect();
        submit_now(0, 0, u64::MAX, &replaced);
        assert!(!lies_in_held(at, at + 256), "let go: read the old way");
        assert_eq!(crate::memory::named(page), Some((first as usize, true)), "named until the fence passes, marked");
        assert!(crate::memory::holds_card(&window.buffer), "numbered until the fence passes");
        // Taken again while let go: under its own number, held again.
        take_window(window.clone());
        assert_eq!(number(&window), Some(first));
        assert_eq!(crate::memory::named(page), Some((first as usize, false)));
        // Over the cap and unread for KEEP submissions.
        for _ in 0..KEEP {
            submit_now(0, 0, u64::MAX, &always);
        }
        assert!(lies_in_held(at, at + 256), "under the cap: kept");
        SUBMISSIONS.fetch_add(KEEP, Ordering::Relaxed);
        submit_now(0, 0, 0, &always);
        assert!(!lies_in_held(at, at + 256), "over the cap, unread");
        // Taken again, then unread for IDLE submissions: let go under the cap.
        take_window(window.clone());
        submit_now(0, 0, u64::MAX, &always);
        assert!(lies_in_held(at, at + 256), "read lately: kept");
        SUBMISSIONS.fetch_add(IDLE, Ordering::Relaxed);
        submit_now(0, 0, u64::MAX, &always);
        assert!(!lies_in_held(at, at + 256), "idle: let go, cap or not");
        // The fence passes: given back, its entries gone.
        submit_now(RETIRE, 0, 0, &always);
        assert!(!crate::memory::holds_card(&window.buffer));
        assert_eq!(crate::memory::named(page), None, "emptied when given back");
        assert!(state().as_ref().is_none_or(|s| s.retired.iter().all(|r| !Arc::ptr_eq(&r.0.shadow, &window))));
        drop((list, list2, window));
        free();
        if let Some(pair_windows) = pair_windows {
            assert!(pair_windows.0.as_ref().is_none_or(|a| !crate::memory::holds_card(&a.buffer)), "idle: let go and given back");
            drop(pair_windows);
            // SAFETY: the test's own allocation; nothing of ours copies it any more.
            unsafe { mem::VirtualFree(pair as *mut _, 0, mem::MEM_RELEASE) };
        }
    }
}
