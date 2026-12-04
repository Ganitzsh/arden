//! `SLOT_MEMORY`'s directory over the title's graphics memory below 4 GiB
//! (`ARDEN_ARENA_MEMORY=1`: in place, [`in_place`]; `=2`: in copies in the
//! card's memory, this file; off by default).
//!
//! Why two: with renderer port 1 on, the old path has almost no CPU work for
//! this memory (the OFF run of 12-03: per frame 12 fills of 6.5 KB and 6
//! buffer copies of 37 KB touch it), so copies (`=2`) can only add to the
//! CPU: arena2 added 13-15 ms a frame to the submitting thread (20.7 fps
//! against 23.2), for constants read from the card's memory instead of over
//! the bus. `=1` gives the directory at no cost; `=2` stays for a comparison
//! where the card is what is short.
//!
//! The title's GPU-visible memory as copies in the card's own memory, indexed
//! by physical page and kept current once per submission, for what shaders
//! READ (`=2`). Workstream 2 of
//! the parent fork's `ARENA-WORK.md`, step 1 of the parent fork's `ARCHITECTURE-NEXT.md`
//! ("constants first"): the title's graphics reservation below 4 GiB,
//! where its ring of constants lies.
//!
//! What was done with that memory: with renderer port 1 (`crate::port`,
//! `ARDEN_PORT_CONSTANTS=1`) the card reads and writes it in place, in the
//! PC's memory over the bus; without it, every title buffer there has a host
//! copy that each draw finds and refreshes.
//!
//! What is done here, beside that (title buffers stay as they were: in place
//! with the port, copies without it):
//!
//! - Each section of physical pages the title shows below 4 GiB gets one heap
//!   in the card's memory of the section's size, and one buffer over all of
//!   it ([`Card`]). A page's place there is its offset in the section, so
//!   every view of one page reaches the same bytes. The heap is made once per
//!   section: nothing is mapped per frame (`crate::arena_probe`: scattered
//!   tiles cost about 40 us each to map).
//! - Constant buffers in that memory are read from it ([`constant`]: tables,
//!   records and root views), and `SLOT_MEMORY`'s directory names it for every
//!   page of every view that has no entry yet, read-only
//!   (`crate::memory::card_pages`): no draw looks anything up or copies
//!   anything.
//! - What the title's CPU wrote goes up in one list of copies ahead of each
//!   submission ([`prepare`]). The write watch says which 64 KiB pages were
//!   written (guards: these are views, which the kernel cannot write-watch);
//!   their bytes are read through a view of ours of the whole section (by
//!   section offset: no title mapping is read, and nothing faults), and the
//!   dwords that differ from a mirror of what was last sent go up. A thread of
//!   ours does the asking and comparing ahead ([`helper`], every [`TICK`]);
//!   the submission does what was written since, and records the copies.
//!
//! Shaders never write these copies, and nothing here is fetched back: what
//! shaders write goes where it went before (title memory in place, or a host
//! copy that lands). arena1 placed the title's buffers in the copies, and the
//! skinning passes wrote there: the title read a null pointer that shaders had
//! written where it could not see it (a crash 105 s into the world), and the
//! sends wrote the CPU's old bytes over the skinning's (grey faces, run
//! 20261203-142644).
//!
//! What shaders write into title memory in place, DirectStorage's writes
//! through views of its own, and the landings of host copies are not seen by
//! the guards: a sweep ([`Arena::sweep`], [`SWEEP`] bytes a round of the
//! helper) compares the held pages constants were read from with their
//! mirrors in turn and sends what differs. Its line says how much it found:
//! what constants could have read stale before it came by.
//!
//! Locks, in the order they may be taken: [`ARENA`] (the views, the mirrors,
//! the lists; the submitting thread and the helper), then [`CARDS`],
//! `crate::memory`'s and [`READS`] (written under [`ARENA`], read by the
//! recording threads, which hold nothing of this module's then). [`TOLD`] and
//! [`MAPS`] are held only to push or take: the runtime tells while it remaps,
//! and asking the write watch may wait for that.
//!
//! The switch is read once, not through `crate::asked_for!`: the guards and
//! the views of ours are made for the run. Compare whole runs.
//!
//! shortcut: only sections with a view below 4 GiB, of at most [`MOST`] bytes,
//! [`ALL`] in all, are held; the rest of the title's GPU-visible memory is as
//! before (the next step).
//! shortcut: changed dwords less than [`GAP`] bytes apart go up as one run,
//! the unchanged bytes between from the mirror (they are the card's); a 4 KiB
//! part with more than [`RUNS`] runs left goes up from its first change to its
//! last. A copy costs the card about what 256 bytes do (the card test: 69,632
//! copies of 4 bytes took 17 ms, 4,352 of them 1 ms).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

pub(crate) mod census;
mod in_place;
pub(crate) mod loose;
pub(crate) use in_place::{region_gone, region_opened};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

const K64: u64 = 64 << 10;
/// The kernel's page: the unit the write watch's parts are in.
const PART: usize = 4096;
/// The title's 32-bit graphics memory lies below this.
const LOW: u64 = 1 << 32;
/// The most bytes of one section held, and of all of them.
const MOST: u64 = 1 << 30;
const ALL: u64 = 3 << 30;
/// Lists of copies in the air, at most; with none free the submission sends
/// nothing and the next one sends what this one would have.
const SLOTS: usize = 64;
/// More runs of changed dwords than this in one 4 KiB part: sent whole from
/// the first change to the last.
const RUNS: usize = 4;
/// Runs closer than this are sent as one (see the module).
const GAP: usize = 256;
/// Upload memory a list keeps between uses, at most; more is let go once a
/// smaller send comes.
const KEEP: u64 = 16 << 20;
/// The helper's pause between rounds.
const TICK: Duration = Duration::from_millis(2);
/// Bytes the sweep compares in one round of the helper: about 1.8 GB a second
/// (the card test: a whole sweep of a reservation of that size took 7.5 ms, so 0.16 ms a round).
const SWEEP: usize = 4 << 20;
/// A card whose section is gone is let go once the fence passed this many
/// values more (lists recorded before may still name it).
const RETIRE: u64 = 256;

/// What `ARDEN_ARENA_MEMORY` asks for. Read once (see the module).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Off,
    /// `1`: `SLOT_MEMORY`'s directory over the title's memory in place
    /// ([`in_place`]).
    InPlace,
    /// `2`: copies in the card's memory, kept by page (arena2).
    Copies,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("ARDEN_ARENA_MEMORY").ok().as_deref().map(str::trim) {
            Some("1") => Mode::InPlace,
            Some("2") => Mode::Copies,
            _ => Mode::Off,
        };
        match mode {
            Mode::InPlace => tracing::info!("arena memory (ARDEN_ARENA_MEMORY=1): SLOT_MEMORY's directory names the title's graphics memory in place, where renderer port 1 opened it (nothing copied, watched or sent)"),
            Mode::Copies => tracing::info!("arena memory (ARDEN_ARENA_MEMORY=2): the title's memory below 4 GiB is copied to the card's memory by physical page, kept at every submission, for constants and SLOT_MEMORY reads"),
            Mode::Off => {}
        }
        mode
    })
}

/// `ARDEN_ARENA_MEMORY=1` or `2`.
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// `ARDEN_ARENA_MEMORY=2`: the copies.
fn copies() -> bool {
    mode() == Mode::Copies
}

/// What the runtime told of its views, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Told {
    /// A view of `section` from `offset`; `base`: our view of the whole
    /// section (0: none).
    View { at: usize, len: usize, section: usize, offset: u64, base: usize },
    Gone { at: usize, len: usize },
    /// `ours`: `base` was made by this module, which unmaps it.
    SectionGone { section: usize, base: usize, ours: bool },
}

static TOLD: Mutex<Vec<Told>> = Mutex::new(Vec::new());

fn tell(told: Told) {
    TOLD.lock().unwrap_or_else(|e| e.into_inner()).push(told);
}

/// Our views of whole sections, by handle: mapped when the runtime tells of a
/// view (its handle is open then), unmapped when the section's gone is applied
/// ([`Arena::apply`], under [`ARENA`]: nothing reads through it then).
static MAPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Our view of the whole of `section`, made if there is none (0 if it cannot
/// be).
fn map_of(section: usize) -> usize {
    use crate::memcalls::sys as mem;
    let mut maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, base)) = maps.iter().find(|m| m.0 == section) {
        return base;
    }
    let Some(bytes) = crate::inplace::section_bytes(section).filter(|&b| b > 0 && b <= MOST) else { return 0 };
    // SAFETY: the handle of a section the runtime made and is showing a view
    // of; read access, the whole of it.
    let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_READ, 0, 0, bytes as usize) }.Value as usize;
    if base == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "arena memory: no view of ours of a section; it is not held");
    }
    maps.push((section, base));
    base
}

/// A section's copy in the card's memory.
pub(crate) struct Card {
    /// The runtime's handle of the section, and its bytes (a 64 KiB multiple).
    handle: usize,
    bytes: u64,
    #[allow(dead_code)]
    heap: ID3D12Heap,
    /// One buffer over the whole heap: what is sent up goes here, and
    /// constants and `SLOT_MEMORY` read through it.
    whole: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Card {}
// SAFETY: as above; nothing in it changes after it is made.
unsafe impl Sync for Card {}

/// The cards there are; bytes held in all; sections turned down (by handle).
struct Cards {
    held: Vec<Arc<Card>>,
    bytes: u64,
    refused: Vec<usize>,
}

static CARDS: Mutex<Cards> = Mutex::new(Cards { held: Vec::new(), bytes: 0, refused: Vec::new() });

fn cards() -> std::sync::MutexGuard<'static, Cards> {
    CARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The card of the section with this handle, made if there is none and it may
/// be held.
fn card_for(device: &ID3D12Device, handle: usize, bytes: u64) -> Option<Arc<Card>> {
    let mut c = cards();
    if let Some(card) = c.held.iter().find(|k| k.handle == handle) {
        return Some(card.clone());
    }
    let bytes = bytes.next_multiple_of(K64);
    if c.refused.contains(&handle) {
        return None;
    }
    if bytes == 0 || bytes > MOST || c.bytes + bytes > ALL {
        c.refused.push(handle);
        tracing::warn!(bytes, held = c.bytes, "arena memory: a section below 4 GiB is not held (too big, or over the most in all), its memory as before");
        return None;
    }
    match Card::new(device, handle, bytes) {
        Ok(card) => {
            c.bytes += bytes;
            tracing::info!(
                section = format_args!("{handle:#x}"),
                bytes,
                held = c.bytes,
                "arena memory: a section of the title's physical pages is copied to the card's memory"
            );
            let card = Arc::new(card);
            c.held.push(card.clone());
            Some(card)
        }
        Err(e) => {
            c.refused.push(handle);
            tracing::warn!(%e, bytes, "arena memory: no heap in the card's memory for a section, its memory as before");
            None
        }
    }
}

/// The card of the section with this handle is let go: one made later for the
/// same handle (a number given out again) is another.
fn card_gone(handle: usize) {
    let mut c = cards();
    if let Some(i) = c.held.iter().position(|k| k.handle == handle) {
        let card = c.held.swap_remove(i);
        c.bytes = c.bytes.saturating_sub(card.bytes);
    }
    c.refused.retain(|&h| h != handle);
}

/// A view constants may be read through: `[at, at + len)` is in `card` from
/// `offset` on.
struct Read {
    at: usize,
    len: usize,
    card: Arc<Card>,
    offset: u64,
}

/// The views constants are read through ([`constant`]); written under
/// [`ARENA`], once a view's bytes are staged for the next list of copies.
static READS: RwLock<Vec<Read>> = RwLock::new(Vec::new());

/// Where a constant buffer of `size` bytes at title address `address` is on
/// the card: the section's buffer, and the byte in it. `None` if it is not in
/// a held view (the caller does as before). Its bytes are those the title's
/// CPU wrote before the submission the reading list goes with.
pub(crate) fn constant(address: u64, size: u64) -> Option<(ID3D12Resource, u64)> {
    if !copies() || size == 0 || address.checked_add(size).is_none_or(|end| end > LOW) {
        return None;
    }
    let found = read_at(address as usize, size as usize);
    if found.is_some() {
        STATS[0].fetch_add(1, Relaxed);
        mark_read(address as usize, size as usize);
    }
    found
}

/// A bit for each 64 KiB page below 4 GiB: a constant buffer was read from it
/// since the sweep last came by.
static CONSTANT_PAGES: [AtomicU64; (LOW / K64 / 64) as usize] = [const { AtomicU64::new(0) }; (LOW / K64 / 64) as usize];

/// Constants are read from `[at, at + size)`.
fn mark_read(at: usize, size: usize) {
    for page in at / K64 as usize..=(at + size.max(1) - 1) / K64 as usize {
        let word = &CONSTANT_PAGES[page / 64];
        let bit = 1u64 << (page % 64);
        // (A load first: most reads are of pages already marked.)
        if word.load(Relaxed) & bit == 0 {
            word.fetch_or(bit, Relaxed);
        }
    }
}

/// Whether constants were read from the page at `at` since the last call
/// for it.
fn read_since(at: usize) -> bool {
    let page = at / K64 as usize;
    let Some(word) = CONSTANT_PAGES.get(page / 64) else { return false };
    let bit = 1u64 << (page % 64);
    word.load(Relaxed) & bit != 0 && word.fetch_and(!bit, Relaxed) & bit != 0
}

/// [`constant`]'s look in [`READS`].
fn read_at(at: usize, size: usize) -> Option<(ID3D12Resource, u64)> {
    let end = at.checked_add(size)?;
    let reads = READS.read().unwrap_or_else(|e| e.into_inner());
    let r = reads.iter().find(|r| r.at <= at && end <= r.at + r.len)?;
    Some((r.card.whole.clone(), r.offset + (at - r.at) as u64))
}

/// Since the last line: constant buffers read from the copies.
static STATS: [AtomicU64; 1] = [const { AtomicU64::new(0) }; 1];

/// A section's mirror of what was sent.
struct Section {
    card: Arc<Card>,
    /// Our view of the whole section ([`map_of`]).
    base: usize,
    /// What was last sent, by section offset (empty once the section is gone).
    mirror: Box<[u8]>,
    /// Per 64 KiB page of the section: the write watch's asking after which it
    /// was last sent (0: never).
    taken: Box<[u64]>,
}

impl Section {
    fn live(&self) -> bool {
        !self.mirror.is_empty()
    }
}

/// A title view of a held section.
#[derive(Debug, Clone, Copy, PartialEq)]
struct View {
    len: usize,
    /// The section's place in [`Arena::sections`], and the view's offset in it.
    section: usize,
    offset: u64,
    /// Not taken yet: its pages are compared (or sent whole, those never sent)
    /// at the next round.
    fresh: bool,
}

/// A slot's value while the fence value of the submission its list went with
/// is not known yet ([`Arena::sent_before`]).
const PENDING: u64 = u64::MAX;

/// A list of copies with its upload memory, free once the fence passed `value`.
struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    upload: Option<(ID3D12Resource, *mut u8, u64)>,
    value: u64,
}

/// A run to send: the section's place, the offset in it, the bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Run {
    section: usize,
    offset: u64,
    len: u64,
}

/// Directory work, done under [`ARENA`] after the views' work, in the order
/// it was found (a fill done after a later clear would leave a view that is
/// gone). `crate::memory`'s lock is taken inside [`ARENA`]: no thread that
/// holds it takes a lock of this module.
enum Directory {
    /// The pages of `[at, at + len)` are in `card` from `offset` on.
    Fill { card: Arc<Card>, at: usize, len: usize, offset: u64 },
    /// The pages of `[at, at + len)` are held no more.
    Clear { at: usize, len: usize },
}

/// Where the write watch's answers come from (the kernel and the guards in a
/// run; a book of the test's in tests).
trait Watch {
    /// The 64 KiB pages of `[start, end)` written since tracking began, each with
    /// the asking that last found it written, and this asking's number
    /// (`crate::watch::writes`).
    fn writes(&mut self, start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)>;
    /// Of a page written after `taken`, the 4 KiB parts written since, a bit each.
    fn parts(&mut self, page: usize, taken: u64) -> u16;
    /// Whether asking about `[start, end)` now would wait for another thread.
    fn would_wait(&mut self, start: usize, end: usize) -> bool;
}

struct Kernel;

impl Watch for Kernel {
    fn writes(&mut self, start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
        crate::watch::writes(start, end, true)
    }

    fn parts(&mut self, page: usize, taken: u64) -> u16 {
        crate::watch::parts_written(&[(page, taken)]).first().copied().unwrap_or(u16::MAX)
    }

    fn would_wait(&mut self, start: usize, end: usize) -> bool {
        crate::watch::would_wait(start, end, true)
    }
}

#[derive(Default)]
struct Stats {
    since: Option<(Instant, u64)>,
    /// Submissions, those that sent anything, runs and bytes sent, pages
    /// compared at submissions and ahead of them, askings that had no answer,
    /// nanoseconds in [`prepare`] and in the helper's rounds, asking the write
    /// watch, submissions with no list free, bytes the sweep compared and the
    /// bytes it found changed.
    submissions: u64,
    sending: u64,
    runs: u64,
    bytes: u64,
    pages: u64,
    pages_ahead: u64,
    unanswered: u64,
    nanos: u64,
    nanos_ahead: u64,
    asking: u64,
    no_slot: u64,
    swept: u64,
    found: u64,
}

struct Arena {
    sections: Vec<Section>,
    /// By address.
    views: BTreeMap<usize, View>,
    slots: Vec<Slot>,
    /// Runs taken into the mirrors and not sent yet (their bytes are read from
    /// the mirrors when they are: the latest).
    staged: Vec<Run>,
    /// The title address the sweep goes on from.
    sweep: usize,
    /// Cards of sections gone, and the fence value after which they may go.
    retired: Vec<(Arc<Card>, u64)>,
    /// Views taken the first time since the caller last looked: their
    /// directory entries and constants, filled once the round's work is done.
    fills: Vec<Directory>,
    stats: Stats,
}

// SAFETY: the upload mappings are of memory the struct owns; all access is
// under the mutex. D3D12 objects are free-threaded.
unsafe impl Send for Arena {}

static ARENA: Mutex<Option<Arena>> = Mutex::new(None);

/// The runtime mapped `[at, at + len)` as a view of `section` from `offset`
/// (`crate::inplace::title_memory_view`).
pub(crate) fn view_mapped(at: usize, len: usize, section: usize, offset: u64) {
    if copies() && (at as u64).saturating_add(len as u64) <= LOW {
        let base = map_of(section);
        tell(Told::View { at, len, section, offset, base });
    }
}

/// What `[at, at + len)` showed is gone (`crate::inplace::views_gone`).
pub(crate) fn views_gone(at: usize, len: usize) {
    if copies() && (at as u64) < LOW {
        tell(Told::Gone { at, len });
    }
}

/// The runtime let go of `section` (`crate::inplace::title_memory_section_gone`),
/// or gives its handle to a section made anew (`title_memory_section`).
pub(crate) fn section_gone(section: usize) {
    if !copies() {
        return;
    }
    let base = {
        let mut maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = maps.iter().position(|m| m.0 == section) else { return };
        maps.swap_remove(i).1
    };
    card_gone(section);
    tell(Told::SectionGone { section, base, ours: true });
}

/// At a submission, under its lock, before its lists are gathered: what the
/// runtime told of views is applied, and what the title's CPU changed in held
/// memory since the helper last looked is taken; all that was taken and not
/// sent is recorded into a list of copies, which goes ahead of the
/// submission's lists. `last`: the last fence value given out (`fence`
/// signals it once every submission before this one has run).
///
/// A list recorded here learns its fence value at the next submission's call:
/// `last` then. The submission it went with may raise the value more than
/// once after this (a settle's fetch of what shaders wrote signals one of its
/// own), and is sent later still when it is published.
pub(crate) fn prepare(device: &ID3D12Device, fence: &ID3D12Fence, last: u64) -> Option<ID3D12CommandList> {
    match mode() {
        Mode::Off => return None,
        Mode::InPlace => {
            in_place::prepare(device, fence, last);
            return None;
        }
        Mode::Copies => {}
    }
    static HELPER: OnceLock<()> = OnceLock::new();
    HELPER.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("arden-arena-up".into()).spawn(helper) {
            tracing::warn!(%e, "arena memory: no helper thread; the submissions do all the work");
        }
    });
    let started = Instant::now();
    let host = crate::host::host()?;
    // SAFETY: a live fence.
    let completed = unsafe { fence.GetCompletedValue() };
    let mut upload = |size: u64| host.upload_buffer_own(size);
    let mut guard = ARENA.lock().unwrap_or_else(|e| e.into_inner());
    let list = {
        let a = guard.get_or_insert_with(Arena::new);
        a.sent_before(last);
        a.retire(completed, last);
        let told = std::mem::take(&mut *TOLD.lock().unwrap_or_else(|e| e.into_inner()));
        let mut directory = a.apply(device, told);
        let runs = a.collect(&mut Kernel, false);
        a.staged.extend(runs);
        directory.append(&mut a.fills);
        let list = a.send(device, completed, &mut upload);
        directory_work(directory);
        a.stats.nanos += started.elapsed().as_nanos() as u64;
        a.report();
        list
    };
    drop(guard);
    list
}

/// The helper: every [`TICK`], what the runtime told is applied, what the
/// title's CPU wrote is taken into the mirrors and staged, and the sweep goes
/// on; so the submission finds most of its work done. It does not wait for
/// the submitting thread, nor for a write watch's asking held by another.
fn helper() {
    loop {
        std::thread::sleep(TICK);
        let Some(host) = crate::host::host() else { continue };
        let started = Instant::now();
        {
            let mut guard = match ARENA.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => continue,
            };
            let Some(a) = guard.as_mut() else { continue };
            let told = std::mem::take(&mut *TOLD.lock().unwrap_or_else(|e| e.into_inner()));
            let mut directory = a.apply(&host.device, told);
            let runs = a.collect(&mut Kernel, true);
            a.staged.extend(runs);
            directory.append(&mut a.fills);
            a.sweep(SWEEP);
            directory_work(directory);
            a.stats.nanos_ahead += started.elapsed().as_nanos() as u64;
        }
    }
}

fn directory_work(directory: Vec<Directory>) {
    for work in directory {
        match work {
            Directory::Fill { card, at, len, offset } => {
                if let Some(n) = crate::memory::card_copy(&card.whole, card.bytes) {
                    let first = at as u64 / K64;
                    crate::memory::card_pages(n, (0..len as u64 / K64).map(|k| (first + k, offset + k * K64)), true);
                }
                let mut reads = READS.write().unwrap_or_else(|e| e.into_inner());
                reads.retain(|r| r.at + r.len <= at || at + len <= r.at);
                reads.push(Read { at, len, card, offset });
            }
            Directory::Clear { at, len } => {
                READS.write().unwrap_or_else(|e| e.into_inner()).retain(|r| r.at + r.len <= at || at + len <= r.at);
                crate::memory::cards_gone(at as u64 / K64, (at + len) as u64 / K64);
            }
        }
    }
}

impl Arena {
    fn new() -> Arena {
        Arena {
            sections: Vec::new(),
            views: BTreeMap::new(),
            slots: Vec::new(),
            staged: Vec::new(),
            sweep: 0,
            retired: Vec::new(),
            fills: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// Lists recorded at an earlier submission ([`PENDING`]) went with one
    /// whose fence value is `last` or below.
    fn sent_before(&mut self, last: u64) {
        for slot in &mut self.slots {
            if slot.value == PENDING {
                slot.value = last;
            }
        }
    }

    /// Cards of sections gone whose time passed are let go; those retired
    /// since the last submission learn theirs.
    fn retire(&mut self, completed: u64, last: u64) {
        for r in &mut self.retired {
            if r.1 == PENDING {
                r.1 = last + RETIRE;
            }
        }
        self.retired.retain(|r| r.1 > completed);
    }

    /// The place of `card`'s mirror in [`Arena::sections`], made if it has none.
    fn section(&mut self, card: Arc<Card>, base: usize) -> usize {
        if let Some(i) = self.sections.iter().position(|s| s.live() && Arc::ptr_eq(&s.card, &card)) {
            return i;
        }
        let bytes = card.bytes;
        self.sections.push(Section {
            card,
            base,
            mirror: vec![0u8; bytes as usize].into_boxed_slice(),
            taken: vec![0u64; (bytes / K64) as usize].into_boxed_slice(),
        });
        self.sections.len() - 1
    }

    /// Takes the views out that touch `[at, at + len)`; directory work for each.
    fn forget(&mut self, at: usize, len: usize, directory: &mut Vec<Directory>) {
        let end = at.saturating_add(len);
        let first = self.views.range(..=at).next_back().filter(|(base, v)| *base + v.len > at).map(|(base, _)| *base);
        let gone: Vec<usize> = first.into_iter().chain(self.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
        for base in gone {
            if let Some(view) = self.views.remove(&base) {
                directory.push(Directory::Clear { at: base, len: view.len });
            }
        }
    }

    /// What the runtime told since the last round.
    fn apply(&mut self, device: &ID3D12Device, told: Vec<Told>) -> Vec<Directory> {
        let mut directory = Vec::new();
        for told in told {
            match told {
                Told::View { at, len, section, offset, base } => {
                    self.forget(at, len, &mut directory);
                    let bytes = crate::inplace::section_bytes(section).unwrap_or(0);
                    if base == 0
                        || !at.is_multiple_of(K64 as usize)
                        || !len.is_multiple_of(K64 as usize)
                        || !offset.is_multiple_of(K64)
                        || offset + len as u64 > bytes.next_multiple_of(K64)
                    {
                        continue;
                    }
                    let Some(card) = card_for(device, section, bytes) else { continue };
                    let i = self.section(card, base);
                    self.views.insert(at, View { len, section: i, offset, fresh: true });
                }
                Told::Gone { at, len } => self.forget(at, len, &mut directory),
                Told::SectionGone { section, base, ours } => {
                    if let Some(i) = self.sections.iter().position(|s| s.live() && s.card.handle == section) {
                        let views: Vec<(usize, usize)> = self.views.iter().filter(|(_, v)| v.section == i).map(|(&at, v)| (at, v.len)).collect();
                        for (at, len) in views {
                            self.forget(at, len, &mut directory);
                        }
                        let s = &mut self.sections[i];
                        s.mirror = Box::new([]);
                        s.taken = Box::new([]);
                        s.base = 0;
                        self.retired.push((s.card.clone(), PENDING));
                        // (The place is not used again: places are named by
                        // views, and staged runs of it are dropped.)
                    }
                    if ours && base != 0 {
                        use crate::memcalls::sys as mem;
                        // SAFETY: our view of the section, made by `map_of`;
                        // nothing reads through it now (under the lock, and
                        // its section's place holds 0).
                        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ }) };
                    }
                }
            }
        }
        directory
    }

    /// Of every held view, what the title's CPU changed since it was last
    /// taken, as runs (and the mirror brought up to date). `ahead`: by the
    /// helper, which leaves a view whose asking would wait. A view taken the
    /// first time is filled in the directory and the constants' list.
    fn collect(&mut self, watch: &mut dyn Watch, ahead: bool) -> Vec<Run> {
        let mut runs: Vec<Run> = Vec::new();
        let mut part = vec![0u8; PART];
        let mut fills = Vec::new();
        for (&at, view) in self.views.iter_mut() {
            if ahead && watch.would_wait(at, at + view.len) {
                continue;
            }
            let asked = Instant::now();
            let answer = watch.writes(at, at + view.len);
            self.stats.asking += asked.elapsed().as_nanos() as u64;
            let Some((now, written)) = answer else {
                self.stats.unanswered += 1;
                continue;
            };
            let s = &mut self.sections[view.section];
            if !s.live() {
                continue;
            }
            let (first, pages, base) = (at / K64 as usize, view.len / K64 as usize, (view.offset / K64) as usize);
            let counted = if ahead { &mut self.stats.pages_ahead } else { &mut self.stats.pages };
            if view.fresh {
                for k in 0..pages {
                    let never = s.taken[base + k] == 0;
                    take(s, &mut part, &mut runs, Page { section: view.section, sp: base + k, parts: u16::MAX, never }, now);
                }
                *counted += pages as u64;
                view.fresh = false;
                fills.push(Directory::Fill { card: s.card.clone(), at, len: view.len, offset: view.offset });
                continue;
            }
            for (title_page, w) in written {
                let Some(k) = title_page.checked_sub(first).filter(|&k| k < pages) else { continue };
                let taken = s.taken[base + k];
                if w <= taken {
                    continue;
                }
                *counted += 1;
                let parts = if taken == 0 { u16::MAX } else { watch.parts(title_page, taken) };
                take(s, &mut part, &mut runs, Page { section: view.section, sp: base + k, parts, never: taken == 0 }, now);
            }
        }
        self.fills.append(&mut fills);
        runs
    }

    /// Up to [`SWEEP`] bytes more of the held pages that constants were read
    /// from since the sweep last came by ([`mark_read`]), compared with their
    /// mirrors whatever the write watch says: what differs was written where
    /// the guards do not see (shaders in place, DirectStorage, landings) and is
    /// staged. Pages no constant reads are left: the skinning passes' output,
    /// written in place every frame, is read by no constant buffer.
    fn sweep(&mut self, bytes: usize) {
        let Some(&first) = self.views.keys().next() else { return };
        let mut part = vec![0u8; PART];
        let mut left = bytes.div_ceil(K64 as usize);
        let mut visits: usize = self.views.values().map(|v| v.len / K64 as usize).sum();
        let mut at = self.sweep;
        while left > 0 && visits > 0 {
            // The view `at` is in, or the next; past the last, the first.
            let found = self
                .views
                .range(..=at)
                .next_back()
                .filter(|(b, v)| at < **b + v.len)
                .or_else(|| self.views.range(at..).next())
                .map(|(b, v)| (*b, *v));
            let Some((b, view)) = found else {
                at = first;
                continue;
            };
            let page = at.max(b);
            at = page + K64 as usize;
            visits -= 1;
            if !read_since(page) {
                continue;
            }
            let s = &mut self.sections[view.section];
            let sp = (view.offset / K64) as usize + (page - b) / K64 as usize;
            // (A page never taken is not sent: the next asking takes it whole.)
            if !s.live() || s.taken[sp] == 0 {
                continue;
            }
            left -= 1;
            let mut runs = Vec::new();
            sweep_page(s, &mut part, &mut runs, view.section, sp);
            self.stats.swept += K64;
            self.stats.found += runs.iter().map(|r| r.len).sum::<u64>();
            self.staged.extend(runs);
        }
        self.sweep = at;
    }

    /// The staged runs, recorded into a free list of copies. With no list or no
    /// upload memory they stay staged for the next submission.
    fn send(
        &mut self,
        device: &ID3D12Device,
        completed: u64,
        upload: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>,
    ) -> Option<ID3D12CommandList> {
        self.stats.submissions += 1;
        let sections = &self.sections;
        self.staged.retain(|r| sections[r.section].live());
        if self.staged.is_empty() {
            return None;
        }
        let Some(i) = self.free_slot(device, completed) else {
            self.stats.no_slot += 1;
            return None;
        };
        let runs = std::mem::take(&mut self.staged);
        let total: u64 = runs.iter().map(|r| r.len).sum();
        let slot = &mut self.slots[i];
        let fits = slot.upload.as_ref().is_some_and(|u| u.2 >= total && (u.2 <= KEEP || total > KEEP / 4));
        if !fits {
            slot.upload = None;
            let size = total.next_power_of_two().max(1 << 20);
            let Some((buffer, data)) = upload(size) else {
                self.staged = runs;
                return None;
            };
            slot.upload = Some((buffer, data, size));
        }
        let (buffer, data, _) = slot.upload.as_ref()?;
        // SAFETY: the slot's list ran (its fence value passed); live buffers of
        // the sizes the copies reach (the runs lie in their sections, the
        // upload memory holds `total`); the mirror bytes are ours.
        let closed = unsafe {
            (|| -> windows::core::Result<()> {
                slot.allocator.Reset()?;
                slot.list.Reset(&slot.allocator, None)?;
                crate::tail::note(&slot.list, crate::tail::Kind::CopyBuffer);
                let mut cursor = 0u64;
                let mut touched = Vec::new();
                for run in &runs {
                    let s = &self.sections[run.section];
                    let from = &s.mirror[run.offset as usize..(run.offset + run.len) as usize];
                    std::ptr::copy_nonoverlapping(from.as_ptr(), data.add(cursor as usize), from.len());
                    slot.list.CopyBufferRegion(&s.card.whole, run.offset, buffer, cursor, run.len);
                    cursor += run.len;
                    if !touched.contains(&run.section) {
                        touched.push(run.section);
                    }
                }
                let barriers: Vec<D3D12_RESOURCE_BARRIER> = touched
                    .iter()
                    .map(|&i| turn(&self.sections[i].card.whole, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON))
                    .collect();
                crate::barstat::rb(&slot.list, &barriers);
                slot.list.Close()
            })()
        };
        if let Err(e) = closed {
            tracing::warn!(%e, "arena memory: the list of copies could not be recorded; its runs wait for the next submission");
            self.staged = runs;
            return None;
        }
        slot.value = PENDING;
        self.stats.sending += 1;
        self.stats.runs += runs.len() as u64;
        self.stats.bytes += total;
        slot.list.cast().ok()
    }

    /// A list whose last run has finished, made if none is and there may be more.
    fn free_slot(&mut self, device: &ID3D12Device, completed: u64) -> Option<usize> {
        // (One recorded and then not sent is free again once a later value
        // passed: [`Arena::sent_before`].)
        if let Some(i) = self.slots.iter().position(|s| s.value <= completed) {
            return Some(i);
        }
        if self.slots.len() >= SLOTS {
            return None;
        }
        // SAFETY: plain creation.
        let slot = unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            list.Close().ok()?;
            Slot { allocator, list, upload: None, value: 0 }
        };
        crate::host::name(&slot.list, || "arena memory: what the title's CPU changed".into());
        self.slots.push(slot);
        Some(self.slots.len() - 1)
    }

    /// Every ten seconds or so, what was done.
    fn report(&mut self) {
        let now = Instant::now();
        let frame = crate::frame::current();
        let (since, from) = *self.stats.since.get_or_insert((now, frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = frame.wrapping_sub(from).max(1) as f64;
        let s = std::mem::take(&mut self.stats);
        let per = |n: u64| n as f64 / frames;
        let (held, bytes) = {
            let c = cards();
            (c.held.len(), c.bytes)
        };
        let constants = STATS[0].swap(0, Relaxed);
        tracing::info!(
            "arena memory (ARDEN_ARENA_MEMORY=1): {} sections held ({} MB on the card), {} views; per frame {:.0} constant buffers read from it; \
             {:.1} submissions, {:.1} that sent, {:.0} runs, {:.1} KB sent; pages compared {:.0} at submissions and {:.0} ahead; \
             the submitting thread {:.3} ms, the helper {:.3} ms ({:.3} ms asking the write watch in all); \
             the sweep compared {:.1} MB and found {:.1} KB changed behind the guards; {:.2} askings unanswered, {:.2} submissions with no list free; {} lists",
            held,
            bytes >> 20,
            self.views.len(),
            per(constants),
            per(s.submissions),
            per(s.sending),
            per(s.runs),
            per(s.bytes) / 1024.0,
            per(s.pages),
            per(s.pages_ahead),
            per(s.nanos) / 1e6,
            per(s.nanos_ahead) / 1e6,
            per(s.asking) / 1e6,
            per(s.swept) / 1048576.0,
            per(s.found) / 1024.0,
            per(s.unanswered),
            per(s.no_slot),
            self.slots.len()
        );
        self.stats.since = Some((now, frame));
    }
}

impl Card {
    fn new(device: &ID3D12Device, handle: usize, bytes: u64) -> windows::core::Result<Card> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: a plain heap description.
        unsafe { device.CreateHeap(&desc, &mut heap)? };
        let heap = heap.ok_or_else(windows::core::Error::empty)?;
        let whole = placed(device, &heap, 0, bytes)?;
        crate::host::name(&whole, || format!("arena memory: section {handle:#x}, {bytes:#x} bytes"));
        Ok(Card { handle, bytes, heap, whole })
    }
}

/// A buffer of `size` bytes at `offset` of `heap`, in the common state (raw
/// views of it are unordered-access views: `SLOT_MEMORY`'s, read-only by its
/// directory).
fn placed(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap, inside it.
    unsafe { device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the same pointer, not counted; the barrier is used
                // while the buffer lives.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A 64 KiB page of a section to take: its section's place, its page in the
/// section, the 4 KiB parts written, whether it was never sent (all of it
/// goes, compared with nothing).
struct Page {
    section: usize,
    sp: usize,
    parts: u16,
    never: bool,
}

/// A 4 KiB part of section `s` at byte `at` of it, read through our view.
fn read_part(s: &Section, part: &mut [u8], at: usize) {
    // SAFETY: our view of the whole section, mapped while the section is held
    // (it is unmapped under the arena's lock, which the caller holds); the
    // page is in a view of the title's, so committed. The title's threads may
    // write it meanwhile: the bytes are taken as they are, and a write after
    // is found by the next asking.
    unsafe { std::ptr::copy_nonoverlapping((s.base + at) as *const u8, part.as_mut_ptr(), part.len()) };
}

/// The written parts of `page` into the mirror, and what changed into `runs`;
/// the page counts as taken after asking `now`.
fn take(s: &mut Section, part: &mut [u8], runs: &mut Vec<Run>, page: Page, now: u64) {
    for (a, b) in crate::watch::part_runs(page.parts) {
        for p in a..b {
            let mo = page.sp * K64 as usize + p * PART;
            read_part(s, part, mo);
            let mirror = &mut s.mirror[mo..mo + PART];
            if page.never {
                mirror.copy_from_slice(part);
                push(runs, Run { section: page.section, offset: mo as u64, len: PART as u64 });
                continue;
            }
            for (x, y) in changed(part, mirror) {
                push(runs, Run { section: page.section, offset: (mo + x) as u64, len: (y - x) as u64 });
            }
        }
    }
    s.taken[page.sp] = now;
}

/// Every part of page `sp` of section `s` (place `section`) compared with the
/// mirror; what differs into `runs`. The page's asking is left as it is.
fn sweep_page(s: &mut Section, part: &mut [u8], runs: &mut Vec<Run>, section: usize, sp: usize) {
    for p in 0..(K64 as usize / PART) {
        let mo = sp * K64 as usize + p * PART;
        read_part(s, part, mo);
        for (x, y) in changed(part, &mut s.mirror[mo..mo + PART]) {
            push(runs, Run { section, offset: (mo + x) as u64, len: (y - x) as u64 });
        }
    }
}

/// Adds `run`, joined to the last one if it follows it within [`GAP`] bytes.
fn push(runs: &mut Vec<Run>, run: Run) {
    match runs.last_mut() {
        Some(last)
            if last.section == run.section
                && run.offset >= last.offset + last.len
                && run.offset - (last.offset + last.len) < GAP as u64 =>
        {
            last.len = run.offset + run.len - last.offset;
        }
        _ => runs.push(run),
    }
}

/// The runs of dwords in which `title` differs from `mirror` (byte offsets,
/// from and to; within [`GAP`] bytes of each other joined), with `mirror` made
/// equal to `title` there. With more than [`RUNS`] of them, one from the first
/// to the last.
fn changed(title: &[u8], mirror: &mut [u8]) -> Vec<(usize, usize)> {
    if title == mirror {
        return Vec::new();
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, (t, m)) in title.chunks_exact(4).zip(mirror.chunks_exact_mut(4)).enumerate() {
        if t != m {
            m.copy_from_slice(t);
            match runs.last_mut() {
                Some(last) if i * 4 - last.1 < GAP => last.1 = i * 4 + 4,
                _ => runs.push((i * 4, i * 4 + 4)),
            }
        }
    }
    if runs.len() > RUNS {
        let (first, last) = (runs[0].0, runs[runs.len() - 1].1);
        return vec![(first, last)];
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_dwords_are_found_in_runs_and_taken_into_the_mirror() {
        let title = [1u8; 64];
        let mut mirror = [1u8; 64];
        assert!(changed(&title, &mut mirror).is_empty());
        let mut title = title;
        title[5] = 9;
        title[6] = 9;
        title[8] = 7;
        title[40] = 3;
        assert_eq!(changed(&title, &mut mirror), [(4, 44)], "28 bytes apart: one run");
        assert_eq!(mirror, title);
        assert!(changed(&title, &mut mirror).is_empty());
        let (mut title, mut mirror) = ([1u8; 1024], [1u8; 1024]);
        title[5] = 9;
        title[8] = 7;
        title[12 + GAP] = 3;
        assert_eq!(changed(&title, &mut mirror), [(4, 12), (12 + GAP, 16 + GAP)], "far apart: two");
        assert_eq!(mirror, title);
    }

    #[test]
    fn many_runs_in_a_part_go_up_as_one() {
        let mut title = [0u8; 4096];
        let mut mirror = [0u8; 4096];
        for i in 0..=RUNS {
            title[i * 2 * GAP] = 1;
        }
        assert_eq!(changed(&title, &mut mirror), [(0, RUNS * 2 * GAP + 4)]);
        assert_eq!(mirror, title);
    }

    #[test]
    fn runs_that_follow_each_other_are_joined() {
        let mut runs = Vec::new();
        push(&mut runs, Run { section: 0, offset: 0, len: 4096 });
        push(&mut runs, Run { section: 0, offset: 4096, len: 8 });
        push(&mut runs, Run { section: 1, offset: 4104, len: 8 });
        push(&mut runs, Run { section: 1, offset: 4200, len: 8 });
        push(&mut runs, Run { section: 1, offset: 5000, len: 8 });
        assert_eq!(
            runs,
            [
                Run { section: 0, offset: 0, len: 4104 },
                Run { section: 1, offset: 4104, len: 104 },
                Run { section: 1, offset: 5000, len: 8 }
            ]
        );
    }

    /// The test's write watch: the pages it says were written, and its asking.
    struct Book {
        now: u64,
        written: Vec<(usize, u64)>,
    }

    impl Watch for Book {
        fn writes(&mut self, start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
            let (first, last) = (start / K64 as usize, end / K64 as usize);
            Some((self.now, self.written.iter().copied().filter(|&(p, _)| (first..last).contains(&p)).collect()))
        }

        fn parts(&mut self, _: usize, _: u64) -> u16 {
            u16::MAX
        }

        fn would_wait(&mut self, _: usize, _: usize) -> bool {
            false
        }
    }

    /// A queue of the test's own: runs `list` and waits for it.
    fn run(device: &ID3D12Device, list: &ID3D12CommandList) {
        // SAFETY: objects of the test's own; one run, waited for.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.clone())]);
            queue.Signal(&fence, 1).unwrap();
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            assert_eq!(windows::Win32::System::Threading::WaitForSingleObject(event, 10_000).0, 0, "the list ran");
            let _ = windows::Win32::Foundation::CloseHandle(event);
            device.GetDeviceRemovedReason().unwrap();
        }
    }

    /// Upload memory on `device`, mapped.
    fn upload(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and a mapping of the whole buffer, kept.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer)
                .ok()?;
            buffer.as_ref()?.Map(0, None, Some(&mut data)).ok()?;
        }
        Some((buffer?, data.cast()))
    }

    /// Memory of the test's own standing for a section, filled with a pattern.
    fn section_memory(bytes: usize, seed: usize) -> (usize, &'static mut [u8]) {
        use crate::memcalls::sys as mem;
        // SAFETY: memory of the test's own, 64 KiB aligned.
        let at = unsafe { mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: as above, the test's until it frees it.
        let memory = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, bytes) };
        for (i, b) in memory.iter_mut().enumerate() {
            *b = (i * seed + 5) as u8;
        }
        (at, memory)
    }

    /// Two views of a section as the runtime tells of them, copied to the
    /// section's copy on the software adapter: every byte lands at its offset
    /// in the section, a page no view shows stays empty, and constants are
    /// found there by title address. Then the dwords the CPU changed in a page
    /// the watch names go up and nothing else; a change the watch does not see
    /// goes up once the sweep comes to it.
    #[test]
    fn warp_views_are_copied_by_section_offset_and_the_sweep_finds_what_the_watch_does_not() {
        use crate::memcalls::sys as mem;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        const HANDLE: usize = 0x5eed_a3e1;
        const BYTES: u64 = 4 * K64;
        const A: usize = 0x2a00_0000;
        const B: usize = 0x2b00_0000;
        crate::inplace::title_memory_section(HANDLE, BYTES, false);
        let (base, section) = section_memory(BYTES as usize, 13);
        // View A shows section pages 1 and 2, view B page 3; page 0 no view.
        let told = vec![
            Told::View { at: A, len: 2 * K64 as usize, section: HANDLE, offset: K64, base },
            Told::View { at: B, len: K64 as usize, section: HANDLE, offset: 3 * K64, base },
        ];
        let mut a = Arena::new();
        assert!(a.apply(&device, told).is_empty());
        let runs = a.collect(&mut Book { now: 1, written: Vec::new() }, false);
        a.staged.extend(runs);
        let fills: Vec<(usize, usize, u64)> = a
            .fills
            .iter()
            .filter_map(|d| match d {
                Directory::Fill { at, len, offset, .. } => Some((*at, *len, *offset)),
                Directory::Clear { .. } => None,
            })
            .collect();
        assert_eq!(fills, [(A, 2 * K64 as usize, K64), (B, K64 as usize, 3 * K64)]);
        let whole = a.sections[0].card.whole.clone();
        let mut rig = crate::inplace::Rig::new(&device).unwrap();
        // (The software adapter gives a new heap memory another test's
        // buffers had, not always zeroed: page 0 is cleared here, to see
        // that nothing is copied there.)
        rig.store(&whole, 0, &[0; K64 as usize]).unwrap();
        let mut up = |size: u64| upload(&device, size);
        let list = a.send(&device, 0, &mut up).expect("a list of copies");
        run(&device, &list);
        let card = rig.fetch(&whole, 0, BYTES as usize).unwrap();
        assert!(card[..K64 as usize].iter().all(|&b| b == 0), "no view shows page 0");
        assert!(card[K64 as usize..] == section[K64 as usize..], "every view's bytes at their section offset");
        // The constants' look: by title address, at the section offset.
        directory_work(std::mem::take(&mut a.fills));
        let (buffer, first) = read_at(A + K64 as usize + 16, 64).expect("a constant in view A");
        assert_eq!((buffer.as_raw(), first), (whole.as_raw(), 2 * K64 + 16));
        assert_eq!(read_at(B + 8, 16).map(|r| r.1), Some(3 * K64 + 8));
        assert!(read_at(B + K64 as usize - 8, 16).is_none(), "past the view's end");
        // Nothing written: nothing goes.
        a.sent_before(1);
        let runs = a.collect(&mut Book { now: 2, written: Vec::new() }, false);
        assert!(runs.is_empty());
        assert!(a.send(&device, 1, &mut up).is_none());
        // The CPU changes two dwords of view A's first page: they alone go.
        section[K64 as usize + 8..K64 as usize + 16].copy_from_slice(&[0x55; 8]);
        let runs = a.collect(&mut Book { now: 3, written: vec![(A / K64 as usize, 3)] }, false);
        a.staged.extend(runs);
        let before = a.stats.bytes;
        let list = a.send(&device, 1, &mut up).expect("a list of copies");
        assert_eq!(a.stats.bytes - before, 8, "the changed dwords alone");
        run(&device, &list);
        // Written behind the watch (a shader in place, a landing): not seen at
        // a submission, found by the sweep.
        section[3 * K64 as usize + 100..3 * K64 as usize + 104].copy_from_slice(&[0xAB; 4]);
        a.sent_before(2);
        let runs = a.collect(&mut Book { now: 4, written: Vec::new() }, false);
        assert!(runs.is_empty(), "the watch saw nothing");
        a.sweep(BYTES as usize);
        assert!(a.staged.is_empty(), "no constant was read there: not compared");
        mark_read(B + 64, 16);
        a.sweep(BYTES as usize);
        assert_eq!(a.staged, [Run { section: 0, offset: 3 * K64 + 100, len: 4 }]);
        assert_eq!(a.stats.found, 4);
        let list = a.send(&device, 2, &mut up).expect("a list of copies");
        run(&device, &list);
        let card = rig.fetch(&whole, 0, BYTES as usize).unwrap();
        assert!(card[K64 as usize..] == section[K64 as usize..], "the card holds what the title has");
        // The views gone: their directory entries and constants go.
        let mut directory = Vec::new();
        a.forget(A, K64 as usize, &mut directory);
        a.forget(B, K64 as usize, &mut directory);
        assert!(matches!(directory[..], [Directory::Clear { at, len }, Directory::Clear { at: b, .. }] if at == A && len == 2 * K64 as usize && b == B));
        directory_work(directory);
        assert!(read_at(A + 16, 16).is_none());
        // (The software adapter's buffer out of the directory's copies, so
        // that no later test's heap on the card makes a view of it.)
        let n = crate::memory::card_copy(&whole, BYTES).unwrap();
        crate::memory::card_released(n);
        assert!(!crate::memory::holds_card(&whole));
        card_gone(HANDLE);
        crate::inplace::title_memory_section_gone(HANDLE);
        // SAFETY: the test's own allocation.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
    }

    /// Our view of a section reads what the title's view of it shows, by
    /// section offset, and goes once the section is gone.
    #[test]
    fn our_view_of_a_section_reads_its_pages() {
        use crate::memcalls::sys as mem;
        let Some(device) = crate::inplace::tests::warp() else { return };
        const LEN: usize = 2 * K64 as usize;
        // SAFETY: a section of the test's own and a view of it, as the runtime
        // makes them.
        let (section, title) = unsafe {
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            (section, mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, LEN).Value as usize)
        };
        assert_ne!(title, 0);
        crate::inplace::title_memory_section(section as usize, LEN as u64, true);
        // SAFETY: the test's view.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title as *mut u8, LEN) };
        bytes[K64 as usize + 12] = 0x7e;
        let base = map_of(section as usize);
        assert_ne!(base, 0);
        assert_eq!(map_of(section as usize), base, "one view of ours a section");
        let mut part = vec![0u8; PART];
        let card = Arc::new(Card::new(&device, 0x5eed_a3e3, K64).unwrap());
        let s = Section { card, base, mirror: Box::new([0]), taken: Box::new([]) };
        read_part(&s, &mut part, K64 as usize);
        assert_eq!(part[12], 0x7e, "the title's byte, at its section offset");
        // (`section_gone` does this with the switch on.)
        let (handle, ours) = MAPS.lock().unwrap().iter().copied().find(|m| m.0 == section as usize).unwrap();
        MAPS.lock().unwrap().retain(|m| m.0 != handle);
        // SAFETY: views and a handle of the test's own (ours made by `map_of`).
        unsafe {
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: ours as *mut _ });
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: title as *mut _ });
            crate::inplace::title_memory_section_gone(section as usize);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// What a submission costs, on the card: the reservation sent whole
    /// once, then what a frame of the ring of constants is (17 MB of pages
    /// written, the old copies' count for this memory: STATUS.md), every dword
    /// changed, one dword in 64 and one in 1,024: the time to take and record
    /// (the submitting thread's, or the helper's), and to run the list (the
    /// card's, with the wait); then a whole sweep.
    ///
    /// `cargo test --release -p arden-gpu --lib arena_memory_costs -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a card"]
    fn arena_memory_costs_per_submission() {
        use crate::memcalls::sys as mem;
        let Some(device) = crate::arena_probe::tests::card() else { return };
        const HANDLE: usize = 0x5eed_a3e2;
        const BYTES: u64 = 185 << 20;
        const FRAME: usize = 17 << 20;
        const AT: usize = 0x1_0000;
        crate::inplace::title_memory_section(HANDLE, BYTES, false);
        let (base, bytes) = section_memory(BYTES as usize, 7);
        let mut a = Arena::new();
        a.apply(&device, vec![Told::View { at: AT, len: BYTES as usize, section: HANDLE, offset: 0, base }]);
        let mut up = |size: u64| upload(&device, size);
        // One queue for the test, made before the clock starts.
        // SAFETY: plain creations.
        let (queue, fence, event) = unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            (queue, fence, windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap())
        };
        let mut value = 0u64;
        let mut timed = |a: &mut Arena, book: &mut Book, up: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, *mut u8)>, done: u64| {
            a.sent_before(done);
            let (before, runs) = (a.stats.bytes, a.stats.runs);
            let started = Instant::now();
            let taken = a.collect(book, false);
            a.staged.extend(taken);
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let list = a.send(&device, done, up);
            let prepared = started.elapsed().as_secs_f64() * 1000.0 - took;
            let started = Instant::now();
            if let Some(list) = &list {
                value += 1;
                // SAFETY: objects of the test's own; the list is closed.
                unsafe {
                    queue.ExecuteCommandLists(&[Some(list.clone())]);
                    queue.Signal(&fence, value).unwrap();
                    fence.SetEventOnCompletion(value, event).unwrap();
                    windows::Win32::System::Threading::WaitForSingleObject(event, windows::Win32::System::Threading::INFINITE);
                }
            }
            let ran = started.elapsed().as_secs_f64() * 1000.0;
            (took, prepared, ran, a.stats.bytes - before, a.stats.runs - runs)
        };
        let (took, prepared, ran, sent, runs) = timed(&mut a, &mut Book { now: 1, written: Vec::new() }, &mut up, 0);
        eprintln!("whole, once: {sent} bytes in {runs} runs: {took:.2} ms taking, {prepared:.2} ms recording, {ran:.2} ms on the card (with the wait)");
        let mut start = 0usize;
        for (round, every) in [(2u64, 4usize), (3, 4), (4, 256), (5, 256), (6, 4096), (7, 4096)] {
            // The ring goes on where it was: a frame's bytes, written.
            for i in (start..start + FRAME).step_by(every) {
                let at = i % BYTES as usize;
                bytes[at] = bytes[at].wrapping_add(1);
            }
            let written: Vec<(usize, u64)> =
                (start / K64 as usize..(start + FRAME).div_ceil(K64 as usize)).map(|p| (AT / K64 as usize + p % (BYTES / K64) as usize, round)).collect();
            start = (start + FRAME) % BYTES as usize;
            let (took, prepared, ran, sent, runs) = timed(&mut a, &mut Book { now: round, written }, &mut up, round - 1);
            eprintln!(
                "a frame of the ring, one dword in {}: {sent} bytes in {runs} runs: {took:.2} ms taking, {prepared:.2} ms recording, {ran:.2} ms on the card (with the wait)",
                every / 4
            );
        }
        mark_read(AT, BYTES as usize);
        let started = Instant::now();
        a.sweep(BYTES as usize);
        eprintln!(
            "a whole sweep, nothing changed: {:.2} ms for {} MB ({} runs found)",
            started.elapsed().as_secs_f64() * 1000.0,
            BYTES >> 20,
            a.staged.len()
        );
        assert!(a.staged.is_empty());
        assert_eq!(a.stats.swept, BYTES, "every page constants were read from, once");
        let mut rig = crate::inplace::Rig::new(&device).unwrap();
        let card = rig.fetch(&a.sections[0].card.whole, 0, BYTES as usize).unwrap();
        assert!(card == *bytes, "the card holds what the title has");
        card_gone(HANDLE);
        crate::inplace::title_memory_section_gone(HANDLE);
        // SAFETY: the test's own allocation.
        unsafe { mem::VirtualFree(base as *mut _, 0, mem::MEM_RELEASE) };
    }
}
