//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`arden_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! Pages taken by a fault are kept under a byte budget
//! (`ARDEN_RT_FAULT_MB`): the oldest that no structure owns and no shader
//! has looked at lately go back first, so later faults can still be mapped.
//! `ARDEN_RT_FAULT_KEEP=0` keeps the old, once-only budget.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use arden_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;

/// Whether views are read by address in every stage
/// (`arden_shader::emit::arena_roots`, `arena_views`): then their pages
/// and faults are given only copies there are already
/// ([`Memory::map_existing`]).
fn arena_reads() -> bool {
    #[cfg(test)]
    if ARENA_READS_HERE.get() {
        return true;
    }
    arden_shader::emit::arena_roots() || arden_shader::emit::arena_views()
}

#[cfg(test)]
thread_local! {
    static ARENA_READS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes.
const ARENA: u64 = 64 << 20;
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
/// From a root view read by address (`ARDEN_ARENA_ROOTS`): what a root
/// constant buffer can hold. A root SRV read further finds the pages past it
/// by its faults.
pub(crate) const ROOT_VIEW: u64 = 64 << 10;
/// Of a view read by address (`ARDEN_ARENA_VIEWS`), at most so much is
/// made ready before the draw; pages past it come by its faults.
const READ_VIEW: u64 = 4 << 20;
const BUILT: u64 = 4 << 20;
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults in one frame, at most: a ray in a structure
/// that is not right goes anywhere.
const FAULTS: usize = 128;
/// The once-only budget, when recycling is switched off.
const FAULTS_ALL: usize = 2048;
/// Frames over which every page is looked at once.
const SWEEP: usize = 128;
/// The faulted pages' budget in MiB when none is given.
const FAULT_MB: u64 = 1024;

/// The number of pages `ARDEN_RT_FAULT_MB` asks for (1024 MiB by default).
fn fault_pages(value: Option<&str>) -> usize {
    let mb = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(FAULT_MB);
    (mb.saturating_mul(1 << 20) / PAGE) as usize
}

fn fault_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| fault_pages(std::env::var("ARDEN_RT_FAULT_MB").ok().as_deref()))
}

/// Whether faulted pages are recycled under a budget. `=0` keeps the old,
/// once-only budget ([`FAULTS_ALL`]).
fn recycle_faults(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

fn fault_recycle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| recycle_faults(std::env::var("ARDEN_RT_FAULT_KEEP").ok().as_deref()))
}

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory, and the arena's place in `copies`.
    at: usize,
    copy: usize,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, and the one it came in.
    looked: u64,
    born: u64,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// 64 KiB of zeros a root view read by address is bound to
    /// ([`Ready::unread`]): the shader reads it and keeps the other read.
    unread: (ID3D12Resource, u64),
    /// Copy `n` is `copies[n - 1]`.
    copies: Vec<Arc<Shadow>>,
    /// Sections' buffers in the card's own memory (`crate::arena_memory`):
    /// the `k`th is numbered `COPIES - 1 - k`, from the top of the numbers
    /// down, so that title buffers' copies keep theirs. Nothing here brings
    /// them up to date: their sender does, once per submission. A card let
    /// go ([`card_released`]) keeps its place and number, with no buffer:
    /// heaps made later show a null view there. Its number is given again
    /// ([`Memory::free_cards`]): every caller lets go only once no list in
    /// flight reads the card, and each heap's view of the place is made
    /// anew the next time the heap is bound ([`Memory::reissued`]). Held
    /// windows (`crate::arena_memory::loose`) come and go as the world
    /// streams; the 4,095 numbers would not last a drive.
    cards: Vec<(Option<ID3D12Resource>, u64)>,
    /// Places in `cards` let go, to be given again.
    free_cards: Vec<usize>,
    /// Places in `cards` given again, in order: a heap whose run was made
    /// before has its view of each made anew ([`Memory::run`]).
    reissued: Vec<usize>,
    /// Places in `cards` being let go ([`card_withdrawn`]): their entries
    /// stay for the lists recorded before, until [`card_released_in`]; a
    /// draw recorded since must not take them as current
    /// ([`Memory::letting_go`]), and another card may name their pages.
    letting_go: HashSet<usize>,
    /// Places of title buffers' copies among `copies`.
    numbers: HashMap<usize, usize>,
    /// Arenas: place in `copies`, address.
    arenas: Vec<(usize, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers in the order they came, and where the sweep is.
    order: Vec<u64>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free: the copy, the address in the arena.
    free: Vec<(usize, usize)>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Pages still held after a fault.
    fault_held: Faults,
    /// Per host view heap (by address): the first slot of its run, how
    /// many copies and cards have their view there, and how many of
    /// `reissued` it has seen.
    heaps: HashMap<usize, (u32, u32, u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    /// Looks put off while another asking held the range (ARDEN_MEMORY_NO_WAIT).
    put_off: u64,
    /// Pages read by address in any stage that have no copy to be found in
    /// ([`Memory::map_existing`]): they read zeros.
    no_copy: u64,
    /// Root views read by address ([`Ready::roots`]) and bound instead,
    /// their pages not all in a current copy.
    roots_read: u64,
    roots_bound: u64,
    /// Of `micros`, in the write watch's answer.
    asked: u64,
}

/// Pages taken from faults and still held. The order is only a hint: a page
/// given back with its packed structure leaves a stale entry, and one that is
/// protected goes to the back for the next pass.
#[derive(Default)]
struct Faults {
    live: HashSet<u64>,
    order: VecDeque<u64>,
}

impl Faults {
    fn add(&mut self, page: u64) {
        if self.live.insert(page) {
            self.order.push_back(page);
        }
    }

    fn forgot(&mut self, page: u64) {
        self.live.remove(&page);
    }

    fn len(&self) -> usize {
        self.live.len()
    }

    /// The oldest pages to let go while over `limit`, leaving the protected
    /// ones in the ring. Each page is looked at at most once per call.
    fn retire(&mut self, limit: usize, mut protected: impl FnMut(u64) -> bool) -> Vec<u64> {
        let mut gone = Vec::new();
        for _ in 0..self.order.len() {
            if self.live.len() <= limit {
                break;
            }
            let Some(page) = self.order.pop_front() else { break };
            if !self.live.contains(&page) {
                continue;
            }
            if protected(page) {
                self.order.push_back(page);
                continue;
            }
            self.live.remove(&page);
            gone.push(page);
        }
        gone
    }
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// Nanoseconds threads waited for [`MEMORY`] and held it, summed, since the
/// last report.
/// Bumped whenever what [`ready`] answers apart from the pages could change:
/// a copy or card numbered, a number let go or given back, a card marked as
/// being let go. A list that kept a [`Ready`] for a heap (arena-shader's
/// draws whose roots are all held, `crate::arena_memory::loose::held`) uses
/// it again with no lock while this is unchanged: read [`generation`] before
/// calling [`ready`], and keep that value with the answer.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// See [`GENERATION`].
// (Its reader, a draw's kept answer, is arena-shader's.)
#[allow(dead_code)]
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// [`GENERATION`] moves on: under the mutex, after the change.
fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

static WAITED: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);

/// [`MEMORY`] taken, timed.
struct Taken(std::sync::MutexGuard<'static, Option<Memory>>, std::time::Instant);

fn take() -> Taken {
    let asked = std::time::Instant::now();
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    WAITED.fetch_add(asked.elapsed().as_nanos() as u64, Relaxed);
    Taken(guard, std::time::Instant::now())
}

impl Drop for Taken {
    fn drop(&mut self) {
        HELD.fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl std::ops::Deref for Taken {
    type Target = Option<Memory>;
    fn deref(&self) -> &Option<Memory> {
        &self.0
    }
}

impl std::ops::DerefMut for Taken {
    fn deref_mut(&mut self) -> &mut Option<Memory> {
        &mut self.0
    }
}

/// Timings for the "title memory by address" line, taken (swapped to 0) when
/// it is written: calls of [`ready`] and the nanoseconds in them; the calls
/// that found [`MEMORY`] locked and the nanoseconds they waited for it (the
/// clock is read for the wait only when the lock is not free at once); the
/// arenas tried ([`Memory::another`] past its once-a-frame refusal) and their
/// nanoseconds; the deferred [`Memory::land`] calls at submissions, with
/// their own wait for the lock, and their nanoseconds; the
/// [`Memory::bring_up`] calls (refreshes of every copy recorded into a list)
/// and their nanoseconds.
mod timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) static READY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static WAIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static ANOTHER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static LAND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static BRING_UP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// Counts a call into `what` and its nanoseconds when it is dropped.
    pub(super) struct Timed(&'static [AtomicU64; 2], std::time::Instant);

    impl Timed {
        pub(super) fn new(what: &'static [AtomicU64; 2]) -> Timed {
            Timed(what, std::time::Instant::now())
        }
    }

    impl Drop for Timed {
        fn drop(&mut self) {
            self.0[0].fetch_add(1, Relaxed);
            self.0[1].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// `(calls, nanoseconds)` of `what` since it was last taken.
    pub(super) fn take(what: &[AtomicU64; 2]) -> (u64, u64) {
        (what[0].swap(0, Relaxed), what[1].swap(0, Relaxed))
    }
}

/// [`MEMORY`], locked; the wait counted in [`timing::WAIT`] when it was not
/// free at once.
#[allow(dead_code)]
fn lock_memory() -> std::sync::MutexGuard<'static, Option<Memory>> {
    match MEMORY.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let _waited = timing::Timed::new(&timing::WAIT);
            MEMORY.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

/// What a draw binds.
#[derive(Clone, Copy)]
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
    /// Bit `i`: every page of the `i`th root view [`ready`] was given has a
    /// current copy in the directory, so the shader reads it by address
    /// (`ARDEN_ARENA_ROOTS`); else its address is given as 0 and the view
    /// bound as without the switch.
    pub(crate) roots: u64,
    /// Where a root constant buffer read by address is bound (zeros).
    pub(crate) unread: u64,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        // Ours alone to write ([`fill`]): its writes are told, not asked for.
        crate::watch::own(entries, bytes as usize);
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        // A whole buffer of its own: on 64 KiB, as a constant buffer must be
        // on 256 bytes, and 64 KiB long, all a constant buffer can show.
        let (unread, zeros) = host.shared_buffer_own(ROOT_VIEW)?;
        crate::host::name(&unread, || "title memory by address: root constant buffers read by address".into());
        // SAFETY: a fresh mapping of that many bytes.
        unsafe { std::ptr::write_bytes(zeros, 0, ROOT_VIEW as usize) };
        // SAFETY: a live buffer.
        let unread_gpu = unsafe { unread.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            unread: (unread, unread_gpu),
            copies: Vec::new(),
            cards: Vec::new(),
            free_cards: Vec::new(),
            reissued: Vec::new(),
            letting_go: HashSet::new(),
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            fault_held: Faults::default(),
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether copy number `n` ([`Memory::copy_of`]) is a card being let go
    /// ([`card_withdrawn`]): its entries are there for lists recorded
    /// before, and nothing brings it up to date for a draw recorded now.
    pub(crate) fn letting_go(&self, n: usize) -> bool {
        (COPIES as usize - 1).checked_sub(n).is_some_and(|k| self.letting_go.contains(&k))
    }

    /// [`Memory::copy_of`], if that is a title buffer's or an arena's copy
    /// (not a section's buffer on the card, [`Memory::cards`]).
    fn shadow_of(&self, page: u64) -> Option<usize> {
        self.copy_of(page).filter(|&n| n < self.copies.len())
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() + self.cards.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        self.copies.push(shadow);
        changed();
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                return true;
            }
            return false;
        }
        if self.pages.len() >= MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(MOST, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if let Some((copy, at)) = self.free.pop() {
            self.hold(page, at, copy);
            return true;
        }
        if !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        true
    }

    /// Another arena's pages.
    ///
    /// After one that could not be made, no other is tried before
    /// the next frame. `ready` asks for one at every dispatch of the builder
    /// while the spares are low (thousands a frame); once the reservation
    /// failed every ask searched the address range again under this lock,
    /// and frames took 30 s until the title's watchdog ended the run (RTX
    /// 4090, 11-27: 19 arenas for minutes, the recording threads 70 % in
    /// the kernel under `upload::reserve`). A reservation whose copy could
    /// not be made is given back, not left behind.
    fn another(&mut self) -> bool {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static FAILED: AtomicU64 = AtomicU64::new(u64::MAX);
        static WHY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        let frame = crate::frame::current();
        if FAILED.load(Relaxed) == frame {
            return false;
        }
        let _timed = timing::Timed::new(&timing::ANOTHER);
        let arenas = self.arenas.len();
        let failed = |why: usize| {
            FAILED.store(frame, Relaxed);
            let n = WHY[why].fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    arenas,
                    times = n,
                    "title memory by address: no other arena ({}); none tried again this frame",
                    ["the address range has no room for one", "its copy could not be made"][why]
                );
            }
        };
        let Some(at) = crate::upload::reserve(ARENA as usize) else {
            failed(0);
            return false;
        };
        // Written here alone ([`Memory::bring`], [`Memory::take`]), and every
        // write told: the kernel is not asked about 64 MiB for each list
        // that brings the arenas up to date.
        crate::watch::own(at, ARENA as usize);
        let Some(n) = crate::shadow::by_address(at as u64, ARENA).and_then(|s| self.number(s)) else {
            failed(1);
            crate::watch::disown(at);
            // SAFETY: the reservation just made, which nothing else knows of.
            unsafe {
                crate::memcalls::sys::VirtualFree(at as *mut _, 0, crate::memcalls::sys::MEM_RELEASE)
            };
            return false;
        };
        self.arenas.push((n, at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
        true
    }

    /// `page` is held at `at` in the arena that is `copy`.
    fn hold(&mut self, page: u64, at: usize, copy: usize) {
        self.pages.insert(page, Held { at, copy, taken: 0, looked: u64::MAX, born: self.frame, owners: 0, theirs: false });
        self.order.push(page);
        fill(self.entry(page), copy, at as u64 - self.copies[copy].span().0);
    }

    /// Give `page`'s arena place back and clear its directory entry.
    fn release(&mut self, page: u64) {
        self.fault_held.forgot(page);
        let Some(held) = self.pages.remove(&page) else { return };
        self.free.push((held.copy, held.at));
        // SAFETY: an entry of the directory, under the mutex.
        unsafe { self.entry(page).write_volatile(0) };
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else { continue };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                self.release(page);
                crate::watch::owner_wrote(self.entry(page) as usize, 8);
            }
        }
        self.stats.gone += 1;
    }

    /// Faulted pages the builder may still store to stay: those of a packed
    /// structure, and ones taken or looked at in the last [`YOUNG`] frames.
    /// The rest go back oldest first until the budget is met.
    fn retire_faults(&mut self) {
        let frame = self.frame;
        let pages = &self.pages;
        let gone = self.fault_held.retire(fault_limit(), |page| {
            pages.get(&page).is_some_and(|held| {
                held.owners != 0
                    || held.theirs
                    || held.born.saturating_add(YOUNG) >= frame
                    || held.looked.saturating_add(YOUNG) >= frame
            })
        });
        for page in gone {
            self.release(page);
        }
    }

    /// The packed structure at `address` gave way to another one at the same
    /// address ([`Memory::land`]): as [`Memory::gone`], but its pages stay
    /// where they are, and the new structure takes them as they are.
    ///
    /// Given back and placed again, they would go to other places in the
    /// arenas (the free list hands them out last-in first), while the
    /// submission that lands the new structure has asked the write watch
    /// already: the card's directory would still name the old places when
    /// the builder unpacks the new structure there, and its packed bytes
    /// would go up to the new places, where nothing unpacks them again. Rays
    /// then walk packed bytes as nodes until their iteration limit: frames
    /// of seconds, for as long as such a structure stays in the scene (seen
    /// when streaming in fast, where new structures often reuse the
    /// addresses of ones streamed out).
    fn replaced(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            if let Some(held) = self.pages.get_mut(&page) {
                held.owners = held.owners.saturating_sub(1);
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(SWEEP) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.shadow_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        self.bring(first, end);
    }

    /// [`Memory::ready`] for what a view read by address in any stage names
    /// (`ARDEN_ARENA_ROOTS`, `ARDEN_ARENA_VIEWS`): its pages in the copy
    /// of them there is already, never in one of their own
    /// ([`Memory::map_existing`]). Those are brought up to date when the list
    /// is submitted (a title buffer's copy by [`Memory::bring_up`], a
    /// section's on the card by its sender), as the title writes them up to
    /// then: it writes its constants all frame long, each draw's before it
    /// records the draw, in pages the list's earlier draws read too.
    ///
    /// Run aroots1 (2026-12-03) took such pages into arenas instead: 2.4 GB
    /// of them beside the copies holding the same memory, the card full and
    /// textures not made; and an arena's page is taken from title memory
    /// when a draw is recorded, once a list, so every later draw of the list
    /// read the constants of an earlier one.
    fn ready_existing(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map_existing(end) {
            end += 1;
        }
        // The first that have none, at once and with what holds them (run
        // aroots2 lost the card 4 s into the world, before the counts'
        // first line: a loop whose bound the title keeps in constants that
        // read zeros spins).
        if end * PAGE < address + len {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 64 {
                let at = address.max(end * PAGE);
                tracing::warn!(
                    address = format_args!("{address:#x}"),
                    len,
                    page = format_args!("{:#x}", end * PAGE),
                    buffer = ?crate::shadow::in_buffer(at, 1).map(|(s, l)| format!("{s:#x}+{l:#x}")),
                    port_region = crate::port::wanted(at, 1),
                    "title memory by address: a view read by address in any stage has a page with no copy (a root view is bound instead; a table's view reads zeros)"
                );
            }
        }
    }

    /// [`Memory::map`] for a page read by address in any stage, and for its
    /// faults while one of those switches is on: the page in a copy it is in
    /// already (a section's on the card, `crate::arena_memory`), or in the
    /// copy of the title buffer that holds it, which draws read it through
    /// anyway; else none, and it reads zeros (counted, [`Stats::no_copy`]).
    /// Never an arena's page or a window of its own.
    /// Whether every page of `[address, address + len)` has a copy that is
    /// current when the list runs: a title buffer's (brought up at the
    /// submission) or a card's (its sender's), not an arena (taken when
    /// recorded).
    fn current(&self, address: u64, len: u64) -> bool {
        let (first, end) = (address / PAGE, (address + len.max(1)).div_ceil(PAGE));
        (first..end).all(|page| {
            // (Not a card being let go (`crate::arena_memory::loose`): its
            // entries stay until the lists that read it have run, and draws
            // recorded since bind as before.)
            self.copy_of(page)
                .is_some_and(|n| !self.arenas.iter().any(|a| a.0 == n) && !self.letting_go(n))
        })
    }

    fn map_existing(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            return true;
        }
        if self.possible(page) && crate::shadow::in_buffer(page * PAGE, PAGE).is_some() && self.map(page) {
            return true;
        }
        self.stats.no_copy += 1;
        false
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        // Not while a submission asks the write watch (seconds a frame in
        // longer play runs): every recording thread waits on the mutex. The
        // pages keep what they last took and a later draw looks again. A page
        // never taken waits.
        let never = (first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame && h.taken == 0));
        if !never && no_wait() && crate::watch::would_wait((first * PAGE) as usize, (end * PAGE) as usize, true) {
            self.stats.put_off += 1;
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        self.stats.asked += started.elapsed().as_micros() as u64;
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let shadow = &self.copies[held.copy];
            let base = held.at - shadow.span().0 as usize;
            let mut title = [0u8; PIECE];
            // The pieces that took something: from the first to past the last.
            let mut wrote = (usize::MAX, 0);
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let from = (page * PAGE) as usize + piece;
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held.at + piece) as *mut u8, PIECE) };
                let changed = merge(&title, ours, never);
                if changed != 0 {
                    wrote = (wrote.0.min(piece), piece + PIECE);
                }
                self.stats.changed += changed as u64 * 4;
            }
            if wrote.0 < wrote.1 {
                crate::watch::owner_wrote(held.at + wrote.0, wrote.1 - wrote.0);
            }
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.replaced(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else { return };
        let shadow = &self.copies[held.copy];
        let base = held.at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held.at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::owner_wrote(held.at + at, n);
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
    }

    /// The pages shaders found empty since the last frame.
    fn take_faults(&mut self) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(u64::from(page));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if pages.is_empty() {
            return;
        }
        pages.sort_unstable();
        let mut made = 0;
        let limit = if fault_recycle() { fault_limit() } else { FAULTS_ALL };
        // (With views read by address in every stage, a fault is as likely a
        // draw's as the structure builder's: the page in a copy there is of
        // it, never in an arena, [`Memory::map_existing`].)
        let existing = arena_reads();
        for &page in &pages {
            if existing {
                self.map_existing(page);
                continue;
            }
            if made < FAULTS
                && self.fault_held.len() < limit
                && self.copy_of(page).is_none()
                && self.map(page)
            {
                made += 1;
                if self.pages.contains_key(&page) {
                    self.fault_held.add(page);
                }
            }
            // A page may be faulted again before what it holds is on the
            // card. What the title wrote since it was taken goes up here.
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            }
        }
        if fault_recycle() {
            self.retire_faults();
        }
        self.stats.faults += pages.len() as u64;
        // Each is an access that read 0 or was dropped.
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if said < 40 || said.is_multiple_of(100) {
            let some: Vec<String> = pages
                .iter()
                .step_by(pages.len().div_ceil(12))
                .map(|&p| format!("{:#x}", p * PAGE))
                .collect();
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let mut seen = std::collections::HashSet::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) && seen.insert(word / PAGE) && self.map(word / PAGE) {
                let page = word / PAGE;
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.shadow_of(page)
                && !self.pages.contains_key(&page)
            {
                self.copies[k].refresh(list, at, n);
                self.copies[k].shader_writes(list, at, n, 1);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every entry of `pages` naming copy `n` is emptied.
    fn withdraw(&mut self, n: u32, pages: std::ops::Range<u64>) {
        for page in pages.start..pages.end.min(u64::from(MEMORY_PAGES) - 1) {
            if self.copy_of(page) == Some(n as usize) {
                let entry = self.entry(page);
                // SAFETY: an entry of the directory, under the mutex.
                unsafe {
                    entry.write_volatile(0);
                    entry.add(1).write_volatile(0);
                }
                crate::watch::owner_wrote(entry as usize, 8);
            }
        }
    }

    /// The first slot of `heap`'s run of views, made if it has none, with a
    /// view of every numbered copy and card.
    fn run(&mut self, heap: &HostHeap) -> Option<u32> {
        let key = std::ptr::from_ref(heap) as usize;
        let (base, made, cards, seen) = match self.heaps.get(&key) {
            Some(&run) => run,
            None => {
                // Held for the heap's life: not given back with a list's slots.
                let base = heap.dynamic(COPIES + 1)?;
                // Every slot of the run: a number shows no view of another kind.
                for n in 0..=COPIES {
                    heap.null_raw_uav_at(base + n);
                }
                // (A new run sees every card as it is now: nothing given again
                // before is owed to it.)
                (base, 0, 0, self.reissued.len() as u32)
            }
        };
        // Places given again since: those made in this heap before show the
        // old card. (Those past `cards` are made just below.)
        for &k in self.reissued.iter().skip(seen as usize) {
            if k < cards as usize
                && let (Some(buffer), len) = &self.cards[k]
            {
                heap.raw_uav_at(base + COPIES - k as u32, buffer, 0, *len);
            }
        }
        for (n, shadow) in self.copies.iter().enumerate().skip(made as usize) {
            let (_, len) = shadow.span();
            heap.raw_uav_at(base + 1 + n as u32, &shadow.buffer, 0, len);
        }
        // Card `k` is numbered `COPIES - 1 - k`: its view one further.
        for (k, (buffer, len)) in self.cards.iter().enumerate().skip(cards as usize) {
            if let Some(buffer) = buffer {
                heap.raw_uav_at(base + COPIES - k as u32, buffer, 0, *len);
            }
        }
        self.heaps.insert(key, (base, self.copies.len() as u32, self.cards.len() as u32, self.reissued.len() as u32));
        Some(base)
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    fn bring_up(&self, list: &HostList) {
        let _timed = timing::Timed::new(&timing::BRING_UP);
        let (start, len) = self.directory.1.span();
        self.directory.1.refresh(list, start, len);
        for shadow in &self.copies {
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let mut s = std::mem::take(&mut self.stats);
        if s.no_copy > 0 {
            tracing::info!(
                "title memory by address: {:.1} pages a frame read by address in any stage (ARDEN_ARENA_ROOTS, ARDEN_ARENA_VIEWS) had no copy to be found in and read zeros",
                s.no_copy as f64 / frames
            );
        }
        s.roots_read += ROOTS_KEPT.swap(0, std::sync::atomic::Ordering::Relaxed);
        if s.roots_read + s.roots_bound > 0 {
            tracing::info!(
                "title memory by address: root views {:.0} a frame read by address, {:.0} bound (a page with no current copy: ARDEN_ARENA_ROOTS)",
                s.roots_read as f64 / frames,
                s.roots_bound as f64 / frames
            );
        }
        let (on_card, spilled, most) = crate::shadow::arena_bytes();
        let ms = |(_, nanos): (u64, u64)| nanos as f64 / 1e6 / frames;
        let calls = |(calls, _): (u64, u64)| calls as f64 / frames;
        let (ready, wait, another, land, bring_up) = (
            timing::take(&timing::READY),
            timing::take(&timing::WAIT),
            timing::take(&timing::ANOTHER),
            timing::take(&timing::LAND),
            timing::take(&timing::BRING_UP),
        );
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas ({} MB on the card of at most {}, {} MB in shared memory), {} copies in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms ({:.2} ms asking the write watch), {:.1} looks put off; the mutex held {:.2} ms and waited for {:.2} ms over all threads; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}; \
             timings per frame: {:.3} ms in ready over {:.0} calls, of it {:.3} ms waiting for the lock ({:.1} waits), \
             {:.3} ms making arenas ({:.2} tried), {:.3} ms in bring-ups ({:.1}), {:.3} ms landing at submissions ({:.0})",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            on_card >> 20,
            most >> 20,
            spilled >> 20,
            self.copies.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            s.asked as f64 / 1000.0 / frames,
            s.put_off as f64 / frames,
            HELD.swap(0, Relaxed) as f64 / 1e6 / frames,
            WAITED.swap(0, Relaxed) as f64 / 1e6 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.fault_held.len(),
            ms(ready),
            calls(ready),
            ms(wait),
            calls(wait),
            ms(another),
            calls(another),
            ms(bring_up),
            calls(bring_up),
            ms(land),
            calls(land)
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`ARDEN_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_MEMORY_NO_WAIT").is_some_and(|v| v == "1"))
}

fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// The 4 KiB pages the builder's programs of a size store in
/// (`ARDEN_BVH_SIZE_COPY=1`, `crate::host::place::late_size_copy`).
static SIZE_PAGES: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

fn size_page(at: u64) {
    SIZE_PAGES.lock().unwrap_or_else(|e| e.into_inner()).insert(at / 4096);
}

/// Whether `[at, at + len)` lies in pages the builder's programs of a size
/// store in.
pub(crate) fn in_size_pages(at: u64, len: u64) -> bool {
    let pages = SIZE_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    len > 0 && (at / 4096..=(at + len - 1) / 4096).all(|p| pages.contains(&p))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
    crate::watch::owner_wrote(entry as usize, 8);
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module; `roots`: the root views and table views it reads by address with
/// `ARDEN_ARENA_ROOTS` and `ARDEN_ARENA_VIEWS`, and their bytes,
/// [`Memory::ready_existing`]), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    roots: &[(u64, u64)],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let _timed = timing::Timed::new(&timing::READY);
    // (Diagnostics, `ARDEN_CALL_STATS=1`: its parts as `ready.*`.)
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    let mut guard = take();
    if guard.is_none() {
        *guard = Memory::new();
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.lock", &mut mark);
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
        m.look_again();
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    if builds && crate::host::place::by_address_sources() && asks_size(written, constants, threads) {
        size_page(written[0]);
    }
    while builds && m.free.len() < SPARE && m.pages.len() + m.free.len() < MOST && m.another() {}
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.constants", &mut mark);
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && crate::shadow::in_buffer(at, 1).is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                let _timed = timing::Timed::new(&timing::LAND);
                if let Some(m) = take().as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = crate::shadow::in_buffer(at, 1)
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && crate::shadow::in_buffer(at, 1).is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, BUILT);
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match crate::shadow::in_buffer(at, 1) {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    // Root views and table views read by address (`ARDEN_ARENA_ROOTS`,
    // `ARDEN_ARENA_VIEWS`), their bytes up to [`READ_VIEW`], once a list
    // and page: in the copies there are of them ([`Memory::ready_existing`]),
    // brought up to date when the list is submitted ([`Memory::bring_up`]
    // below, and a section's on the card by its sender).
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.addresses", &mut mark);
    if !roots.is_empty() && !crate::arena_memory::on() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "views read by address in every stage (ARDEN_ARENA_ROOTS, ARDEN_ARENA_VIEWS) without ARDEN_ARENA_MEMORY=1: those outside title buffers (the title's ring of constants) have no copy to be read in and read zeros"
            )
        });
    }
    for &(at, len) in roots.iter().filter(|r| r.0 >= 1 << 16 && r.1 > 0) {
        if list.first_use(usize::MAX - (7 << 33) - (at / PAGE) as usize) {
            m.ready_existing(at, len.min(READ_VIEW));
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.roots_existing", &mut mark);
    let mut current = 0u64;
    for (i, &(at, len)) in roots.iter().enumerate().take(64) {
        if at >= 1 << 16 && len > 0 && m.current(at, len.min(READ_VIEW)) {
            current |= 1 << i;
            m.stats.roots_read += 1;
        } else {
            m.stats.roots_bound += 1;
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.current", &mut mark);
    let base = m.run(heap)?;
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.run", &mut mark);
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    if list.first_use(usize::MAX - (6 << 33) - m.copies.len()) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        list.keep(&m.unread.0);
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("ready.bring_up", &mut mark);
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        faults: m.faults.2,
        base,
        roots: current,
        unread: m.unread.1,
    })
}

/// Root views read by address by draws that took a list's kept [`Ready`]
/// (`crate::draw`, without [`ready`]): counted with those [`ready`] found
/// current.
static ROOTS_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`ROOTS_KEPT`]: `n` more.
pub(crate) fn roots_kept(n: u64) {
    ROOTS_KEPT.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ready`] of a draw that names nothing to make ready: with
/// `ARDEN_ARENA_MEMORY` what it reads is in the directory already
/// (`crate::arena_memory` fills it when the title maps its views, and sends
/// what the CPU wrote once per submission). No page is looked at; the views
/// of every copy are in `heap`'s run, and the directory goes up with `list`.
#[allow(dead_code)]
pub(crate) fn bind(list: &HostList, heap: &HostHeap) -> Option<Ready> {
    ready(list, heap, &[], &[], &[], &[], Use::Reads, None)
}

/// [`MEMORY`], made if it is not yet.
fn made() -> Taken {
    let mut guard = take();
    if guard.is_none() {
        *guard = Memory::new();
    }
    guard
}

/// `ARDEN_ROOTS_CENSUS=1` (off): a count of the title's root SRVs as
/// draws bind them, by stage and below or above 4 GiB, by what title memory
/// by address could read them from ([`census_root`]). Reads change nothing.
pub(crate) fn roots_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ARDEN_ROOTS_CENSUS").is_ok_and(|v| v.trim() == "1"))
}

/// What a root view's first 64 KiB (to its title buffer's end) lies in, for
/// [`census_root`]: 0 every page has a copy current when the list runs (a
/// title buffer's or a card's, as [`Memory::current`]); 1 every page that
/// has none lies wholly in one title buffer, so it can be given one
/// ([`Memory::map_existing`]); 2 the view is in a title buffer but a page of
/// it holds other memory too (no page's copy can be the buffer's); 3 no
/// title buffer holds it.
fn census_kind(m: &Memory, address: u64) -> u8 {
    let Some((start, len)) = crate::shadow::in_buffer(address, 1) else {
        return 3;
    };
    let end = (start + len).min(address + ROOT_VIEW);
    if m.current(address, end - address) {
        return 0;
    }
    let mappable = (address / PAGE..end.div_ceil(PAGE)).all(|page| {
        m.current(page * PAGE, 1)
            || page < u64::from(MEMORY_PAGES) - 1 && crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
    });
    if mappable { 1 } else { 2 }
}

/// [`roots_census`]: one root SRV at `address` bound for a program of
/// `stage`. Every ten seconds a line per stage.
pub(crate) fn census_root(address: u64, stage: arden_shader::HwStage) {
    type Counts = std::collections::BTreeMap<(arden_shader::HwStage, bool), [u64; 4]>;
    static COUNTS: Mutex<Option<(std::time::Instant, u64, Counts)>> = Mutex::new(None);
    let kind = {
        let guard = made();
        let Some(m) = guard.as_ref() else {
            return;
        };
        census_kind(m, address)
    };
    let frame = crate::frame::current();
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, first, counts) = c.get_or_insert_with(|| (std::time::Instant::now(), frame, Counts::new()));
    counts.entry((stage, address >= 1 << 32)).or_default()[usize::from(kind)] += 1;
    if since.elapsed().as_secs_f64() < 10.0 {
        return;
    }
    let frames = frame.wrapping_sub(*first).max(1) as f64;
    for ((stage, high), n) in std::mem::take(counts) {
        tracing::info!(
            "root SRV census (ARDEN_ROOTS_CENSUS): {stage:?} {}: per frame {:.0} bound, {:.0} in a current copy, {:.0} could be given one (pages wholly in a title buffer), {:.0} in a title buffer sharing a page, {:.0} in no title buffer",
            if high { "above 4 GiB" } else { "below 4 GiB" },
            n.iter().sum::<u64>() as f64 / frames,
            n[0] as f64 / frames,
            n[1] as f64 / frames,
            n[2] as f64 / frames,
            n[3] as f64 / frames,
        );
    }
    *since = std::time::Instant::now();
    *first = frame;
}

/// [`roots_census`]: a root view a program of `stage` reads by address
/// (`ARDEN_ARENA_ROOTS`) that is bound all the same, `len` bytes from
/// `address` having a page with no current copy, told by why
/// `crate::arena_memory::loose` held no window for it. Every ten seconds a
/// line per stage, per frame.
pub(crate) fn census_unheld(address: u64, len: u64, stage: arden_shader::HwStage) {
    const WHY: [&str; 8] = [
        "below 4 GiB in a title buffer",
        "below 4 GiB in none",
        "in no window",
        "in a window whose copy is in the PC's memory",
        "in a window on the card not plain (in place, in tiles or in pages)",
        "in the page its window begins inside",
        "running past its window's end",
        "in a plain window on the card wholly (not held: the cap, or let go)",
    ];
    type Counts = std::collections::BTreeMap<arden_shader::HwStage, [u64; 8]>;
    static COUNTS: Mutex<Option<(std::time::Instant, u64, Counts)>> = Mutex::new(None);
    let why = if address < 1 << 32 {
        if crate::shadow::in_buffer(address, 1).is_some() { 0 } else { 1 }
    } else {
        match crate::shadow::find_stream(address) {
            Some(s) if s.offset_in(address).is_some() => {
                let (start, len_of) = s.span();
                if !s.on_card() {
                    3
                } else if !s.plain_card_window() {
                    4
                } else if address < start.next_multiple_of(PAGE) {
                    5
                } else if address + len > start + len_of {
                    6
                } else {
                    7
                }
            }
            _ => 2,
        }
    };
    let frame = crate::frame::current();
    let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, first, counts) = c.get_or_insert_with(|| (std::time::Instant::now(), frame, Counts::new()));
    counts.entry(stage).or_default()[why] += 1;
    if since.elapsed().as_secs_f64() < 10.0 {
        return;
    }
    let frames = frame.wrapping_sub(*first).max(1) as f64;
    for (stage, n) in std::mem::take(counts) {
        let parts: Vec<String> = WHY.iter().zip(n).filter(|&(_, k)| k > 0).map(|(w, k)| format!("{:.0} {w}", k as f64 / frames)).collect();
        tracing::info!(
            "root views read by address but bound (ARDEN_ROOTS_CENSUS): {stage:?}: per frame {:.0}: {}",
            n.iter().sum::<u64>() as f64 / frames,
            parts.join(", "),
        );
    }
    *since = std::time::Instant::now();
    *first = frame;
}

/// A number for a section's buffer in the card's memory
/// (`crate::arena_memory`), `len` bytes: the same for the same buffer.
pub(crate) fn card_copy(buffer: &ID3D12Resource, len: u64) -> Option<u32> {
    use windows::core::Interface;
    let mut guard = made();
    let m = guard.as_mut()?;
    if let Some(k) = m.cards.iter().position(|c| c.0.as_ref().is_some_and(|b| b.as_raw() == buffer.as_raw())) {
        return Some(COPIES - 1 - k as u32);
    }
    if let Some(k) = m.free_cards.pop() {
        m.cards[k] = (Some(buffer.clone()), len);
        m.reissued.push(k);
        changed();
        return Some(COPIES - 1 - k as u32);
    }
    if m.copies.len() + m.cards.len() >= COPIES as usize {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for a section's buffer on the card; its pages read zeros"));
        return None;
    }
    m.cards.push((Some(buffer.clone()), len));
    changed();
    Some(COPIES - m.cards.len() as u32)
}

/// Card copy `n` ([`card_copy`]) is let go: no entry names it any more, and
/// this module holds its buffer no longer; its number may be given again.
/// Before what keeps the buffer's memory goes (`crate::arena_memory::in_place`:
/// a heap over a view of ours, unmapped after this), and only once no list
/// in flight reads it.
pub(crate) fn card_released(n: u32) {
    card_released_in(n, 0..u64::from(MEMORY_PAGES) - 1);
}

/// [`card_released`] of a card whose entries all lie in the title `pages`
/// (only those are looked at: the whole directory is 2^21 entries).
pub(crate) fn card_released_in(n: u32, pages: std::ops::Range<u64>) {
    let mut guard = take();
    let Some(m) = guard.as_mut() else { return };
    let Some(k) = COPIES.checked_sub(n + 1).map(|k| k as usize).filter(|&k| k < m.cards.len()) else { return };
    if m.cards[k].0.take().is_none() {
        return;
    }
    m.withdraw(n, pages);
    m.letting_go.remove(&k);
    m.free_cards.push(k);
    changed();
}

/// Card copy `n` is being let go: its entries stay, so lists recorded
/// before and submitted after still read their pages there (emptied at
/// once, they read zeros: arenaroots2's pages that had no copy), but a draw
/// recorded from now on does not take it as current
/// ([`Memory::letting_go`]), and another card may name its pages
/// ([`card_pages`]). Its entries go with [`card_released_in`], once no list
/// in flight reads it. Named again ([`card_pages`]), it is held again.
pub(crate) fn card_withdrawn(n: u32) {
    let mut guard = take();
    if let Some(m) = guard.as_mut()
        && let Some(k) = COPIES.checked_sub(n + 1).map(|k| k as usize).filter(|&k| k < m.cards.len())
    {
        m.letting_go.insert(k);
        changed();
    }
}

/// Title pages are in card copy `n` at these byte offsets: `(page, offset)`,
/// only where a page has no entry yet or names a card being let go (a copy
/// that holds a page for this module's own reasons keeps it). `read_only`:
/// shaders' stores there are dropped (a copy of the CPU's bytes, where what
/// shaders write would be lost; not for title memory in place). A card
/// being let go ([`card_withdrawn`]) is held again.
pub(crate) fn card_pages(n: u32, pages: impl Iterator<Item = (u64, u64)>, read_only: bool) {
    let mut guard = made();
    let Some(m) = guard.as_mut() else { return };
    if let Some(k) = COPIES.checked_sub(n + 1)
        && m.letting_go.remove(&(k as usize))
    {
        changed();
    }
    for (page, offset) in pages {
        // (Not the last entry: addresses past the directory read it.)
        if page < u64::from(MEMORY_PAGES) - 1 && offset <= u64::from(u32::MAX) {
            let entry = m.entry(page);
            // SAFETY: an entry of the directory, under the mutex.
            let free = unsafe { entry.read_volatile() } == 0 || m.copy_of(page).is_some_and(|c| c != n as usize && m.letting_go(c));
            if free {
                if read_only {
                    close(entry, n as usize, offset);
                } else {
                    fill(entry, n as usize, offset);
                }
            }
        }
    }
}

/// The title pages `[first, end)` that are in a card copy are held no more.
pub(crate) fn cards_gone(first: u64, end: u64) {
    let mut guard = take();
    let Some(m) = guard.as_mut() else { return };
    for page in first..end.min(u64::from(MEMORY_PAGES) - 1) {
        if m.copy_of(page).is_some_and(|n| n >= m.copies.len()) {
            let entry = m.entry(page);
            // SAFETY: an entry of the directory, under the mutex.
            unsafe {
                entry.write_volatile(0);
                entry.add(1).write_volatile(0);
            }
            crate::watch::owner_wrote(entry as usize, 8);
        }
    }
}

/// Drops the per-heap slot record when its host view heap is released.
pub(crate) fn release_heap(key: usize) {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = guard.as_mut() {
        m.heaps.remove(&key);
    }
}

/// Whether a card copy of `buffer` is held ([`card_copy`], not yet
/// [`card_released`]).
#[cfg(test)]
pub(crate) fn holds_card(buffer: &ID3D12Resource) -> bool {
    use windows::core::Interface;
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|m| m.cards.iter().any(|c| c.0.as_ref().is_some_and(|b| b.as_raw() == buffer.as_raw())))
}

/// The copy number title `page`'s entry names, and whether that is a card
/// being let go ([`card_withdrawn`]).
#[cfg(test)]
pub(crate) fn named(page: u64) -> Option<(usize, bool)> {
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let m = guard.as_ref()?;
    m.copy_of(page).map(|n| (n, m.letting_go(n)))
}

#[cfg(test)]
pub(crate) fn has_heap(key: usize) -> bool {
    let guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|m| m.heaps.contains_key(&key))
}

/// `ARDEN_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
        /// By structure, where its compacted size was last asked to go.
        slots: HashMap<u64, u64>,
        /// The copies of the last frames to a place of a size seen: frame,
        /// where, how big (to find copies that land on each other).
        recent: std::collections::VecDeque<(u64, u64, u64)>,
        /// Since the last summary ([`Tally`]).
        tally: Tally,
    }

    /// What the copies to a place of the compacted size came to, summed
    /// over [`SUMMARY`] frames: the line "bvh trace summary" (not bounded by
    /// the per-event lines' count, so the whole run is seen).
    #[derive(Default)]
    struct Tally {
        since: u64,
        copies: u64,
        /// Copies of a structure whose size never came to title memory.
        unseen: u64,
        /// Copies made while the size's place held another value than the
        /// one that came: what the title read there was not the size.
        stale: u64,
        /// Copies that land on another copy of the same frame, or of the
        /// [`NEAR`] frames before, and the bytes written over.
        same: u64,
        near: u64,
        over: u64,
    }

    const SUMMARY: u64 = 600;
    const NEAR: u64 = 10;

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("ARDEN_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
            while self.recent.front().is_some_and(|r| r.0 + NEAR < frame) {
                self.recent.pop_front();
            }
            let t = &mut self.tally;
            if t.since == 0 {
                t.since = frame;
            } else if frame >= t.since + SUMMARY {
                tracing::info!(
                    "bvh trace summary: frames {}-{frame}: {} copies to a place of the compacted size, {} of a structure whose size never came, \
                     {} made while the size's place held another value (read stale), {} landing on a copy of the same frame and {} on one of the {NEAR} before \
                     ({} KB written over)",
                    t.since,
                    t.copies,
                    t.unseen,
                    t.stale,
                    t.same,
                    t.near,
                    t.over >> 10
                );
                self.tally = Tally { since: frame, ..Tally::default() };
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                    self.slots.insert(structure, at);
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                // The copies to a place of the compacted size (the third
                // constant 0xc in every run looked at).
                if constants.get(2) == Some(&0xc) {
                    let t = &mut self.tally;
                    t.copies += 1;
                    match known {
                        None => t.unseen += 1,
                        Some((size, _)) => {
                            if self.slots.get(&from).is_some_and(|&at| value(at) != size) {
                                t.stale += 1;
                            }
                            for &(then, there, len) in &self.recent {
                                // (The same place again is a structure made
                                // anew where it was: not one on another.)
                                let over = (to + size).min(there + len).saturating_sub(to.max(there));
                                if over > 0 && there != to {
                                    if then == frame {
                                        t.same += 1;
                                    } else {
                                        t.near += 1;
                                    }
                                    t.over += over;
                                }
                            }
                            self.recent.push_back((frame, to, size));
                        }
                    }
                }
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `ARDEN_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("ARDEN_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self.arenas.iter().position(|a| a.0 == held.copy).unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for &(n, _) in &self.arenas {
                let buffer = &self.copies[n].buffer;
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    crate::barstat::rb(&list.list, &[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    crate::tail::note(&list.list, crate::tail::Kind::CopyBuffer);
                    list.list.CopyBufferRegion(&to, 0, buffer, 0, ARENA);
                    crate::barstat::rb(&list.list, &[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    /// With views read by address in every stage (`ARDEN_ARENA_ROOTS`,
    /// `ARDEN_ARENA_VIEWS`), a page of title memory in no copy that a root
    /// view names, or that a fault notes, gets no copy of its own: it
    /// reads zeros and is counted (run aroots1, 12-03: 38,045 such pages,
    /// 2.4 GB, beside the copies that held the same memory, the card full).
    /// Without them the same fault gives it an arena's page, as the
    /// structure builder needs: the page is one that could be given one.
    #[test]
    fn views_read_by_address_take_no_copy_of_their_own() {
        use super::*;
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 2 * (COPIES + 1)) else {
            return;
        };
        // Write-watched memory where the directory reaches, in no title buffer.
        let Some(at) = crate::upload::reserve(PAGE as usize) else {
            eprintln!("no memory where the directory reaches; skipped");
            return;
        };
        let page = at as u64 / PAGE;
        let note_fault = |m: &mut Memory| {
            // SAFETY: inside the faults' mapping, under the mutex.
            unsafe { m.faults.1.add(1 + (page % u64::from(MEMORY_FAULTS - 1)) as usize).write_volatile(page as u32) };
            m.take_faults();
        };
        ARENA_READS_HERE.set(true);
        let arenas = made().as_ref().map(|m| m.arenas.len());
        let r = ready(&list, &heap, &[], &[(at as u64 + 0x100, ROOT_VIEW)], &[], &[], Use::Reads, None)
            .expect("the directory and the heap's run of copies");
        assert_eq!(r.roots, 0, "a root view with no copy is bound, its address not given");
        assert_ne!(r.unread, 0, "and one read by address is bound to the zeros");
        {
            let mut guard = take();
            let m = guard.as_mut().expect("made by ready");
            assert_eq!(m.copy_of(page), None, "named by a root view, it has no copy");
            note_fault(m);
            assert_eq!(m.copy_of(page), None, "nor after a fault");
            assert_eq!(Some(m.arenas.len()), arenas, "no arena was made");
        }
        ARENA_READS_HERE.set(false);
        let mut guard = take();
        let m = guard.as_mut().expect("made by ready");
        note_fault(m);
        assert!(m.copy_of(page).is_some(), "without the switches a fault takes the page into an arena");
        assert!(!m.current(at as u64 + 0x100, 0x100), "an arena's copy, taken when recorded, is not read by address");
    }

    #[test]
    fn size_pages_are_recorded_and_found_by_the_page() {
        // (Addresses of their own: the pages are kept for the process.)
        assert!(!super::in_size_pages(0x7777_1000, 8));
        super::size_page(0x7777_1234);
        assert!(super::in_size_pages(0x7777_1230, 8));
        assert!(super::in_size_pages(0x7777_1000, 4096));
        assert!(!super::in_size_pages(0x7777_1ffc, 8));
        assert!(!super::in_size_pages(0x7777_1230, 0));
        super::size_page(0x7777_2000);
        assert!(super::in_size_pages(0x7777_1ffc, 8));
        assert!(!super::in_size_pages(0x7777_2ffc, 8));
    }

    use super::*;

    /// A timed call is counted once with its time, and taking the numbers
    /// leaves them at zero for the next line.
    #[test]
    fn timings_are_taken_once() {
        use std::sync::atomic::AtomicU64;
        static WHAT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        drop(timing::Timed::new(&WHAT));
        {
            let _timed = timing::Timed::new(&WHAT);
            std::hint::black_box(0);
        }
        let (calls, _nanos) = timing::take(&WHAT);
        assert_eq!(calls, 2);
        assert_eq!(timing::take(&WHAT), (0, 0));
    }

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn fault_budget_and_switch_have_sane_defaults() {
        assert_eq!(fault_pages(None), 16 << 10);
        assert_eq!(fault_pages(Some(" 2 ")), 32);
        assert_eq!(fault_pages(Some("0")), 16 << 10);
        assert_eq!(fault_pages(Some("nope")), 16 << 10);
        assert!(recycle_faults(None));
        assert!(recycle_faults(Some("1")));
        assert!(!recycle_faults(Some(" 0 ")));
    }

    #[test]
    fn the_oldest_idle_fault_pages_go_back_first() {
        let mut held = Faults::default();
        for page in 1..=4 {
            held.add(page);
        }
        let gone = held.retire(2, |page| page == 2);
        assert_eq!(gone, [1, 3]);
        assert_eq!(held.len(), 2);
        assert!(held.live.contains(&2) && held.live.contains(&4));

        // A page given back with its packed structure is not counted twice.
        held.forgot(4);
        held.add(5);
        let gone = held.retire(1, |page| page == 5);
        assert_eq!(gone, [2]);
        assert_eq!(held.len(), 1);
        assert!(held.live.contains(&5));
    }
}
