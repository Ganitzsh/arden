//! Light tables (`ARDEN_TABLES_LIGHT=1`, off by default; read in
//! `arden_shader::emit::tables_light`, so the shaders' side and the host's
//! follow one switch): the buffer views and constant buffers of a draw's
//! descriptor tables reach its shaders as data, not as descriptors.
//!
//! What the title does: it writes a descriptor table for every draw, in a
//! ring of its heap, and what differs between two of them is where the
//! draw's constants and the records of its structures lie this time. On a
//! street of the city (2026-11-30, Ryzen 7 7800X3D, Radeon RX 7900 XTX,
//! Series X with a 1920x1080 scene, some 10,000 draws a frame, 38 ms a
//! frame) `ARDEN_TABLE_CENSUS=1` counted 10,000 to 11,500 tables a frame
//! made afresh of 5.8 slots: 21 % constant buffers, 68 % other buffer views,
//! 11 % textures; 9,500 of them distinct by all their records, 7,000 with
//! the constant buffers left out, 250 with every buffer view left out.
//!
//! What the layer did with it: a host descriptor for every one of those
//! slots, for every draw (`crate::draw`'s tables: the view looked up, its
//! host copy found, the copy's range asked to be brought up to date, the
//! descriptor and its raw twin made, the buffer kept by the slot). 17,200
//! tables a frame at 5.7 us each: 99 ms of the 144 the eight list threads
//! work in a frame, where every busy processor costs the frame 2.4 ms.
//! `ARDEN_CBV_ROOT=1` (from another fork) took the constant buffers out of the
//! tables and was slower (45 ms a frame): a table without them is read from
//! the title's own slots, which are brought up to date entry by entry, and
//! 7,000 of 9,500 still differed by their other buffer views.
//!
//! What is done here instead: a program reads such a view through a record
//! of four dwords (`arden_shader::emit::SLOT_LIGHT_VIEWS`): a slot of the
//! view heap that shows, as raw bytes, the whole host buffer the view's
//! bytes lie in; the view's first byte there; its bytes. The slot is made
//! once for a host buffer in a list (a **home**), however many views of
//! however many draws lie in that buffer: the title's big ring of
//! constants in place (renderer port 1) is one buffer. So a draw's part is
//! to find where each view lies ([`place`]; once for a record of the title's
//! in a list, while nothing changes in the list) and to write 16 bytes for
//! it into upload memory. The table itself no longer holds those views: what
//! is left of it (its textures, and whatever buffer view the program reads
//! by its descriptor) is the title's own slots, as for any table without a
//! constant buffer.
//!
//! What a draw's part costs, and what was done about it (2026-12-01, the same
//! view, the switch on: the frame 33.3 ms for 39 to 41, the list threads 2.5
//! processors for 3.7; the record sets 1.6 us each, 13,000 a frame of nine
//! views, 21 ms of the list threads a frame, and 2,100 homes a frame). Each
//! with a switch of its own, on unless `=0`:
//! - a home is one for all lists (`ARDEN_TABLES_LIGHT_HOMES`, [`Shared`]):
//!   made by the first list that needs it and kept while lists use it;
//! - what a list knows of a record it keeps for its whole recording where an
//!   epoch cannot make it stale (`ARDEN_TABLES_LIGHT_KEEP`,
//!   [`Records::begin`] says what can);
//! - a whole set the list has written for the same title records is not
//!   written again (`ARDEN_TABLES_LIGHT_SETS`, [`Records::set`]): the
//!   records say where the bytes lie, not where the draw's table does.
//!
//! What stays as it was:
//! - the range a view reads of a host copy is asked to be brought up to
//!   date when the list is submitted, once per record and list epoch
//!   (`Shadow::refresh`), and through the copy [`crate::descriptor::host::buffer_copy`]
//!   names, the one `crate::draw`'s `readable` brings up to date;
//! - a view that begins off a dword of its copy reads a copy of its own
//!   bytes (`crate::shadow::exact`), as a view off its elements did;
//! - a constant buffer outside the title's graphics memory in place
//!   (renderer port 1) is a copy of its bytes taken at submission, in the
//!   list's scratch memory, as promoted constant buffers and root constant
//!   buffers are; the record names its place in a scratch chunk;
//! - views shaders write through (unordered access) are never given records:
//!   they are the tables', found and copied back as before.
//!
//! What differs, and is to be watched:
//! - a constant buffer in title memory in place is read by the card where
//!   it is (as renderer port 5 does, and as every other buffer view in place
//!   is read already), not from a copy taken at submission: what the title
//!   writes there after it submitted is what a draw still in the air reads.
//!   The title writes its constants into a ring it waits on its fences for.
//!   `ARDEN_TABLES_LIGHT_SNAP=1` copies them at submission as before;
//! - a view that is not what the program expects (no view, a stale one, a
//!   texture, a sampler) reads zeros: its record has no bytes. The table's
//!   slot read whatever view was there, as whatever kind it was;
//! - a read past a view's bytes gives zeros where its last dword begins
//!   outside them; a load of several dwords across the end gives zeros for
//!   all of them, where the console gave each dword its own answer.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::View;
use crate::host::HostList;

/// Whether light tables are on: the shaders' side
/// (`arden_shader::emit::tables_light`) and the host's follow the same
/// switch. (The host's work follows from what a translation holds, its
/// `light_views`; this is for what is counted beside it.)
#[cfg(feature = "diagnostics")]
pub(crate) fn on() -> bool {
    arden_shader::emit::tables_light()
}

/// `ARDEN_TABLES_LIGHT_SNAP=1` (off; with `ARDEN_AB` in diagnostics
/// builds, on and off while the title runs): a constant buffer in title
/// memory in place is copied at the list's submission, as a table's was
/// before, instead of being read where it is.
fn snapshots() -> bool {
    crate::asked_for!("ARDEN_TABLES_LIGHT_SNAP")
}

/// A record's first three dwords: the home's slot, the first byte, the bytes.
pub(crate) type Record = [u32; 3];

/// Where a view's bytes lie on the host: the buffer, the first byte in it,
/// the bytes, and what kind of place it is (for the counts).
pub(crate) struct Place {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) first: u32,
    pub(crate) bytes: u32,
    pub(crate) kind: Count,
}

/// What is counted (diagnostics builds; [`stats`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Count {
    /// Record sets bound (one for each stage with records, at each draw).
    Sets,
    /// Views in them.
    Views,
    /// Of those: known already in the list (nothing done but 16 bytes written).
    Known,
    /// Found now: in title memory in place, in a host copy, a copy of a
    /// constant buffer taken at submission.
    InPlace,
    Copy,
    Snapshot,
    /// Read as zeros: the root parameter holds no table; the table's entry
    /// holds no view (none, or a stale one); the view is no buffer view (a
    /// texture, a sampler); no host copy of its memory, or the view lies past
    /// what a record can say; no slot or scratch memory for it.
    NoTable,
    NoView,
    NotBuffer,
    NoCopy,
    NoRoom,
    /// Homes made (a slot of the heap showing a whole host buffer).
    Homes,
    /// Homes a list took from the shared ones (made by another list, or by
    /// an earlier recording: no descriptor made).
    HomesShared,
    /// Record sets bound that the list had written already (nothing written).
    SetsAgain,
    /// Record sets bound that were the stage's last set, no record of it
    /// another (`ARDEN_BIND_SAME`: nothing written), and views of the sets
    /// written that were as in the stage's last set (nothing looked up).
    SetsSame,
    ViewsSame,
    /// Tables read at the place of another table of the same views
    /// (`ARDEN_TABLES_LIGHT_SAME`: none of their entries gone through).
    TablesSame,
    /// Tables still made afresh for a draw while the switch is on: all of
    /// them; those whose program reads a constant buffer through the table;
    /// their slots; of those, slots holding a buffer view or constant buffer.
    #[cfg(feature = "diagnostics")]
    Fresh,
    #[cfg(feature = "diagnostics")]
    FreshConstants,
    #[cfg(feature = "diagnostics")]
    FreshSlots,
    #[cfg(feature = "diagnostics")]
    FreshBufferSlots,
    /// Nanoseconds the list threads spent making record sets.
    #[cfg(feature = "diagnostics")]
    Nanos,
}

#[cfg(feature = "diagnostics")]
const COUNTS: usize = Count::Nanos as usize + 1;

/// `ARDEN_LIGHT_FOUND=1` (off by default; with `ARDEN_AB` on and off while
/// the title runs): a list thread remembers where the buffer views it found
/// lie ([`place_found`]), across lists, so that a view a list does not know
/// yet is not looked up again.
///
/// Why: on the drive (bind12diag, 2026-12-03, Ryzen 7 7800X3D, Radeon RX 7900
/// XTX) the light record sets were the list threads' largest single cost,
/// and their largest part the views found afresh: 650,000 a second (424,000
/// in title memory in place, 225,000 in a host copy), each 0.9 us in the
/// diagnostics build, against 0.1 us for one its list knew. A list knows only
/// what it found itself in its recording (and a copy's place only for an
/// epoch), and some 200 lists a frame each find their few hundred views
/// again: the view's record under the views' lock (`descriptor::view`), its
/// range, its buffer's copy (`shadow::find`, the buffers' map) and its home
/// in that copy. What is remembered is the copy and the range, by the view's
/// record; what a list must do itself is still done each time: the ask that
/// the range be brought up to date at its submission (`Shadow::refresh`).
///
/// What holds an answer good: the record names the same view (its words say
/// so for good, or its entry of the views' table is still at that
/// generation: `descriptor::lasting`), the buffers' map is as it was when the
/// answer was found (`shadow::changes`, as `shadow`'s own remembered finds),
/// and the copy is still held by someone.
pub(crate) fn found_kept() -> bool {
    crate::asked_for!("ARDEN_LIGHT_FOUND")
}

/// What a thread remembers of a buffer view found ([`found_kept`]): its
/// record's key, the buffers' map count it was found at, the copy, and the
/// range's first byte and length.
type Found = (u64, u64, std::sync::Weak<crate::shadow::Shadow>, u64, u64);

/// Views a thread remembers ([`found_kept`]), by a hash of the record.
const FOUND_MOST: usize = 4096;

thread_local! {
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn found_at(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % FOUND_MOST
}

/// [`place`] of the buffer view whose title record is `words`, if this thread
/// found it and the answer holds ([`found_kept`]); `None`: look it up.
pub(crate) fn place_found(list: &HostList, words: [u32; 3]) -> Option<Result<Place, Count>> {
    if !found_kept() || !crate::descriptor::lasting(words[1], words[2]) {
        return None;
    }
    let key = key(words);
    let changed = crate::shadow::changes();
    let (shadow, address, len) = FOUND.with(|f| {
        let f = f.borrow();
        let (k, at, shadow, address, len) = f.get(found_at(key))?;
        ((*k, *at) == (key, changed)).then(|| Some((shadow.upgrade()?, *address, *len))).flatten()
    })?;
    // (As `shadow`'s own: a copy let go of meanwhile was counted as a change.)
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if crate::shadow::changes() != changed {
        return None;
    }
    Some(place_in(list, shadow, address, len, Some(words)))
}

/// Where the bytes buffer view or constant buffer `view` reads lie, their
/// range asked to be brought up to date when `list` is submitted; or why it
/// reads zeros (a [`Count`]).
/// With `words` (the view's title record), a buffer view's answer is
/// remembered ([`found_kept`]).
pub(crate) fn place(list: &HostList, view: &View, words: Option<[u32; 3]>) -> Result<Place, Count> {
    // (Diagnostics, `ARDEN_CALL_STATS=1`: its parts, `light.place.*`.)
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    if let View::Constant(address, size) = *view {
        #[cfg(feature = "diagnostics")]
        let _constant = Staged("light.place.constant", mark);
        if address == 0 || size == 0 {
            return Err(Count::NoView);
        }
        // In its section's copy on the card (`ARDEN_ARENA_MEMORY=1`), as the
        // title's CPU wrote it before the list's submission.
        if !snapshots()
            && let Some((buffer, first)) = crate::arena_memory::constant(address, u64::from(size))
        {
            crate::census::count(crate::census::Site::light(words), crate::census::Lies::Arena);
            return within(&buffer, first, u64::from(size), Count::InPlace);
        }
        // In the title's graphics memory the card reads in place (renderer
        // port 1) only: asked anywhere, a constant buffer on the title's
        // stack or heap would take a window of host memory around it that
        // nothing then reads. (So `ARDEN_INPLACE`'s windows elsewhere are
        // not used for constants.)
        if !snapshots()
            && crate::port::wanted(address, u64::from(size))
            && let Some(shadow) = crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place())
        {
            // (Nothing is copied for memory in place; the ask keeps the
            // placed buffer for the list.)
            crate::census::count(crate::census::Site::light(words), crate::census::lies(&shadow, address));
            shadow.read_by_draw();
            shadow.refresh(list, address, u64::from(size));
            return within(&shadow.buffer, shadow.offset(address), u64::from(size).min(shadow.left(address)), Count::InPlace);
        }
        // Its bytes as of the list's submission, one copy for every ask
        // until the list next writes title memory: on the card where the
        // list itself wrote them there (`HostList::place_copy`), else in its
        // scratch memory, as a promoted constant buffer's are
        // (`State::promoted_snapshot`).
        let (buffer, first) = match list.place_constant(address as usize, size as usize) {
            Some((buffer, gpu)) => {
                list.keep(&buffer);
                // SAFETY: a live buffer.
                let base = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, gpu.checked_sub(base).ok_or(Count::NoCopy)?)
            }
            None => {
                let gpu = list
                    .fill_scratch_as(address as *const u8, u64::from(size), crate::toggled!("ARDEN_CBV_CARD"))
                    .ok_or(Count::NoRoom)?;
                list.scratch_home(gpu).ok_or(Count::NoRoom)?
            }
        };
        crate::census::count(crate::census::Site::light(words), crate::census::Lies::Scratch);
        return within(&buffer, first, u64::from(size), Count::Snapshot);
    }
    if crate::descriptor::host::buffer_range(view).is_none() {
        return Err(Count::NotBuffer);
    }
    // (Before the lookup: a change of the map during it makes the answer one
    // of before.)
    let remembered = words.filter(|w| found_kept() && crate::descriptor::lasting(w[1], w[2]));
    let changed = crate::shadow::changes();
    let Some((mut shadow, address, len)) = crate::descriptor::host::buffer_copy(view) else {
        return Err(Count::NoCopy);
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("light.place.copy", &mut mark);
    // A record's first byte is any dword of the home; a view that begins
    // between two reads a copy of its own bytes.
    if !shadow.offset(address).is_multiple_of(4) {
        shadow = crate::shadow::exact(address, len).ok_or(Count::NoCopy)?;
    }
    if let Some(words) = remembered {
        let key = key(words);
        FOUND.with(|f| {
            let mut f = f.borrow_mut();
            if f.is_empty() {
                f.resize_with(FOUND_MOST, || (0, 0, std::sync::Weak::new(), 0, 0));
            }
            f[found_at(key)] = (key, changed, std::sync::Arc::downgrade(&shadow), address, len);
        });
    }
    let place = place_in(list, shadow, address, len, words);
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("light.place.refresh", &mut mark);
    place
}

/// [`place`] of a buffer view whose bytes, `len` from `address`, lie in
/// `shadow`: the range asked to be brought up to date when `list` is
/// submitted.
fn place_in(list: &HostList, shadow: std::sync::Arc<crate::shadow::Shadow>, address: u64, len: u64, words: Option<[u32; 3]>) -> Result<Place, Count> {
    crate::census::count(crate::census::Site::light(words), crate::census::lies(&shadow, address));
    shadow.read_by_draw();
    shadow.refresh(list, address, len);
    let kind = if shadow.in_place() { Count::InPlace } else { Count::Copy };
    within(&shadow.buffer, shadow.offset(address), len.min(shadow.left(address)), kind)
}

/// Diagnostics: the time from its mark to its drop, counted as its stage (`crate::copystat::stage`).
#[cfg(feature = "diagnostics")]
struct Staged(&'static str, Option<std::time::Instant>);

#[cfg(feature = "diagnostics")]
impl Drop for Staged {
    fn drop(&mut self) {
        crate::copystat::stage(self.0, &mut self.1);
    }
}

/// [`place`]'s answer, if a record can say it.
fn within(buffer: &ID3D12Resource, first: u64, bytes: u64, kind: Count) -> Result<Place, Count> {
    let (first, bytes) = fits(first, bytes).ok_or(Count::NoCopy)?;
    Ok(Place { buffer: buffer.clone(), first, bytes, kind })
}

/// A view's first byte in its home and its bytes as a record says them: the
/// first byte on a dword, and the end no further than
/// `arden_shader::emit::LIGHT_OUTSIDE` (a read is made at the first byte
/// plus an offset below the bytes, in 32 bits: never there).
pub(crate) fn fits(first: u64, bytes: u64) -> Option<(u32, u32)> {
    let end = first.checked_add(bytes)?;
    (first.is_multiple_of(4) && end <= u64::from(arden_shader::emit::LIGHT_OUTSIDE)).then_some((first as u32, bytes as u32))
}

/// A list's upload memory for its record sets, handed out front to back.
struct Page {
    gpu: u64,
    data: usize,
    used: u32,
    size: u32,
}

/// A page's bytes at first, and at most: each page a list fills without
/// anything changing in it is followed by one twice as long.
const PAGE_FIRST: u32 = 512;
const PAGE_MOST: u32 = 16 << 10;

/// `ARDEN_TABLES_LIGHT_HOMES=0`: every list makes the homes it needs for
/// itself, as at first. On, one home serves every list ([`shared_home`]).
pub(crate) fn homes_shared() -> bool {
    crate::toggled!("ARDEN_TABLES_LIGHT_HOMES")
}

/// `ARDEN_TABLES_LIGHT_KEEP=0`: what a list knows of its records is
/// forgotten at every change of its epoch, as at first. On, what cannot go
/// stale by such a change is kept for the list's recording ([`Records::begin`]).
fn keeps() -> bool {
    crate::toggled!("ARDEN_TABLES_LIGHT_KEEP")
}

/// `ARDEN_TABLES_LIGHT_SETS=0`: every draw writes its record sets, as at
/// first. On, a set whose title records a list has written a set for already
/// is that set again ([`Records::set`]).
pub(crate) fn sets_shared() -> bool {
    crate::toggled!("ARDEN_TABLES_LIGHT_SETS")
}

/// `ARDEN_BIND_SAME=0`: a draw's record set is made from the title's
/// records each time, as before. On, a stage's set is made from its last one
/// ([`Memo`]).
pub(crate) fn bind_same() -> bool {
    crate::toggled!("ARDEN_BIND_SAME")
}

/// A stage's last record set in a list (`ARDEN_BIND_SAME`): what the title's
/// record of each view was, the record written for it, and where the set
/// lies. A run of draws of one material binds the same views but for one
/// or two (the draw's own constants): of 4,613,188 views a second in the
/// sets written at the street's heaviest view, 3,683,414 were known in
/// their list already, each looked up by its record (2026-12-01; 1.7 us a
/// set of 8.2 views in the diagnostics build, 34 ms of the list threads a
/// frame). With the last set at hand a view whose title record is the one
/// it was is the record it was, with nothing looked up, and a set none of
/// whose records changed is bound again as it lies. What holds a record of
/// the last set good is what holds one the list knows good
/// ([`Records::begin`]): the same epoch, or the same recording for a view
/// kept for it.
pub(crate) struct Memo {
    /// The stage: the address of its list of views (two stages that came to
    /// share one would only compare records neither wrote).
    pub(crate) stage: usize,
    /// The list's epoch the set was made at.
    pub(crate) epoch: u64,
    /// Where the set lies (0: nowhere yet).
    pub(crate) gpu: u64,
    /// For each view: the title record it was made from ([`NO_TABLE`],
    /// [`NO_RECORD`]), whether the record written is kept for the
    /// recording, and the record written.
    pub(crate) from: Vec<(u64, bool)>,
    pub(crate) set: Vec<[u32; 4]>,
}

/// In [`Memo::from`]: the root parameter held no table; the table's place
/// held no record of a view. (No record's words: a kind of 3 is none.)
pub(crate) const NO_TABLE: u64 = u64::MAX;
pub(crate) const NO_RECORD: u64 = u64::MAX - 1;

/// The stages a list keeps the last set of.
const MEMOS: usize = 8;

/// A home every list may use: (title heap, host heap id, host buffer) → its
/// dynamic slot, the lists using it now, and the frame the last of them let
/// go of it. One list made it and every other finds it here, so a host
/// buffer has one descriptor while it is in use, not one a list: 59,517 homes
/// a second were made at the street's heaviest view (2026-12-01, 28 frames a
/// second, some 2,100 a frame for a few hundred host buffers). It goes back
/// (the slot, and the buffer it keeps) once no list has used it for
/// [`HOME_IDLE`] frames: until then the buffer stays, as a slot a list held
/// kept it until the list had run.
struct Shared {
    slot: u32,
    users: u32,
    idle_since: u64,
}

type SharedKey = (usize, u64, usize);

static HOMES: std::sync::Mutex<Option<std::collections::HashMap<SharedKey, Shared, std::hash::BuildHasherDefault<crate::host::AddressHash>>>> =
    std::sync::Mutex::new(None);

/// The frame the shared homes were last looked through for idle ones.
static HOMES_SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Frames a shared home no list uses is kept for the next one.
const HOME_IDLE: u64 = 2;

/// The shared home of `key`, now used by one list more.
fn shared_home(key: SharedKey) -> Option<u32> {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    let home = homes.as_mut()?.get_mut(&key)?;
    home.users += 1;
    Some(home.slot)
}

/// `slot`, which a list just made for `key`, is the shared home of it, used
/// by that list; false if another list's is there already (the list keeps
/// its own slot then, with its other dynamic slots).
fn share_home(key: SharedKey, slot: u32) -> bool {
    let mut homes = HOMES.lock().unwrap_or_else(|e| e.into_inner());
    match homes.get_or_insert_with(Default::default).entry(key) {
        std::collections::hash_map::Entry::Occupied(_) => false,
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(Shared { slot, users: 1, idle_since: 0 });
            true
        }
    }
}

/// A list lets go of the shared homes it used; once a frame, those no list
/// has used for [`HOME_IDLE`] frames go back to their heaps.
fn shared_let_go(keys: &mut Vec<SharedKey>) {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = crate::frame::current();
    let sweep = HOMES_SWEPT.load(Relaxed) != frame;
    if keys.is_empty() && !sweep {
        return;
    }
    let mut gone = Vec::new();
    {
        let mut guard = HOMES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(homes) = guard.as_mut() else {
            keys.clear();
            return;
        };
        for key in keys.drain(..) {
            if let Some(home) = homes.get_mut(&key) {
                home.users = home.users.saturating_sub(1);
                home.idle_since = frame;
            }
        }
        if sweep {
            HOMES_SWEPT.store(frame, Relaxed);
            homes.retain(|&(heap, id, _), home| {
                let idle = home.users == 0 && frame.saturating_sub(home.idle_since) >= HOME_IDLE;
                if idle {
                    gone.push((heap, id, home.slot));
                }
                !idle
            });
        }
    }
    // (With the lock let go: what the slots keep is retired there.)
    for (heap, id, slot) in gone {
        crate::descriptor::release_dynamic(heap, id, slot, 1, true);
    }
}

/// What a list knows of its light tables.
pub(crate) struct Records {
    /// The list's recording and epoch (`HostList::recording`, `HostList::epoch`)
    /// and the title heap that what follows holds for.
    at: (u64, u64, usize),
    /// A title record of a view (its two words) → the record written for it,
    /// in two tables: what holds for the recording, and what holds for the
    /// epoch alone ([`Records::begin`]).
    kept: std::collections::HashMap<u64, Record, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    known: std::collections::HashMap<u64, Record, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The title records of a whole set (a hash of them, [`Records::set`]) →
    /// the host address of the set written for them, in two tables likewise.
    sets_kept: std::collections::HashMap<u64, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    sets: std::collections::HashMap<u64, u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// (Title heap, host buffer) → the dynamic slot that shows the whole
    /// buffer as raw bytes: the list's own (among its dynamic slots, and
    /// given back with them) or a shared one it uses (`shared`).
    homes: std::collections::HashMap<(usize, usize), u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The shared homes this list uses ([`shared_home`]), let go of when its
    /// dynamic slots go back.
    shared: Vec<SharedKey>,
    /// The last set of the stages bound last ([`Memo`]), newest last.
    memos: Vec<Memo>,
    /// (Title heap, the dynamic slot that reads zeros): the home of a record
    /// without bytes.
    zeros: Option<(usize, u32)>,
    page: Option<Page>,
    next_page: u32,
}

impl Default for Records {
    fn default() -> Self {
        Records {
            at: (0, 0, 0),
            kept: Default::default(),
            known: Default::default(),
            sets_kept: Default::default(),
            sets: Default::default(),
            homes: Default::default(),
            shared: Vec::new(),
            memos: Vec::new(),
            zeros: None,
            page: None,
            next_page: PAGE_FIRST,
        }
    }
}

impl Drop for Records {
    fn drop(&mut self) {
        shared_let_go(&mut self.shared);
    }
}

impl Records {
    /// A draw of `list` with title view heap `heap` bound.
    ///
    /// What the list knows holds for one recording of it and one heap: with
    /// another recording its upload memory is gone, and the steps that kept
    /// alive what its records named. Within a recording the epoch moves when
    /// something changes that a draw's reads depend on, and then:
    /// - a view in a host COPY must be asked to be brought up to date again
    ///   (the list may have written title memory since), and found again (a
    ///   longer window may have taken its copy's place);
    /// - a constant buffer's copy taken at submission is another one after a
    ///   write of title memory (`HostList::fill_scratch`);
    /// - a view that read zeros for want of a copy, a slot or memory may find
    ///   them now.
    ///
    /// Those are forgotten. What an epoch cannot make stale is kept
    /// ([`keeps`]): a view of title memory IN PLACE (nothing is copied for
    /// it: its record is a place in the title's own bytes, which the ask of
    /// this recording keeps alive, and reads whatever is there when the card
    /// comes to it, at any epoch), and a record that names no buffer view at
    /// all (no view, a stale one, a texture: its words say so for good). A
    /// set is kept if every record of it is. The upload memory of the sets is
    /// the recording's too.
    pub(crate) fn begin(&mut self, list: &HostList, heap: usize) {
        self.begin_at((list.recording(), list.epoch(), heap));
    }

    /// [`Records::begin`], by the recording, the epoch and the heap.
    fn begin_at(&mut self, at: (u64, u64, usize)) {
        if self.at == at {
            return;
        }
        if (self.at.0, self.at.2) != (at.0, at.2) {
            if self.at.0 != at.0 {
                self.page = None;
                self.next_page = PAGE_FIRST;
            }
            self.kept.clear();
            self.sets_kept.clear();
            self.memos.clear();
        } else if !keeps() {
            self.kept.clear();
            self.sets_kept.clear();
            self.memos.clear();
            self.page = None;
            self.next_page = PAGE_FIRST;
        }
        self.known.clear();
        self.sets.clear();
        self.at = at;
    }

    /// The record written for the title record `words`, if the list knows it,
    /// and whether for its whole recording ([`Records::begin`]).
    pub(crate) fn known(&self, words: [u32; 3]) -> Option<(Record, bool)> {
        let key = key(words);
        match self.kept.get(&key) {
            Some(&record) => Some((record, true)),
            None => self.known.get(&key).map(|&record| (record, false)),
        }
    }

    /// `record` is what the title record `words` reads; `stable`: whatever
    /// changes in the list ([`Records::begin`]).
    pub(crate) fn note(&mut self, words: [u32; 3], record: Record, stable: bool) {
        if stable && keeps() {
            self.kept.insert(key(words), record);
        } else {
            self.known.insert(key(words), record);
        }
    }

    /// The host address of the set the list wrote for title records that
    /// hash to `contents` ([`sets_shared`]): a draw whose views' title
    /// records are those of an earlier draw of the list reads the same
    /// places, so its set is the earlier one, wherever its own table lies.
    pub(crate) fn set(&self, contents: u64) -> Option<u64> {
        self.sets_kept.get(&contents).or_else(|| self.sets.get(&contents)).copied()
    }

    /// The set at host address `gpu` was written for title records that hash
    /// to `contents`; `stable`: every record of it is ([`Records::note`]).
    pub(crate) fn note_set(&mut self, contents: u64, gpu: u64, stable: bool) {
        if stable && keeps() {
            self.sets_kept.insert(contents, gpu);
        } else {
            self.sets.insert(contents, gpu);
        }
    }

    /// The slot this list reads `buffer` through in title heap `heap` (host
    /// heap `id`): one it has, or the shared one, which it then uses.
    pub(crate) fn home(&mut self, heap: usize, id: u64, buffer: &ID3D12Resource) -> Option<u32> {
        let buffer = windows::core::Interface::as_raw(buffer) as usize;
        if let Some(&slot) = self.homes.get(&(heap, buffer)) {
            return Some(slot);
        }
        if !homes_shared() {
            return None;
        }
        let slot = shared_home((heap, id, buffer))?;
        self.shared.push((heap, id, buffer));
        self.homes.insert((heap, buffer), slot);
        count(Count::HomesShared, 1);
        Some(slot)
    }

    /// The list made `slot` a view of all of `buffer`. True: the slot is the
    /// shared home now and not the list's to give back; false: it is the
    /// list's own, one of its dynamic slots.
    pub(crate) fn note_home(&mut self, heap: usize, id: u64, buffer: &ID3D12Resource, slot: u32) -> bool {
        let buffer = windows::core::Interface::as_raw(buffer) as usize;
        self.homes.insert((heap, buffer), slot);
        count(Count::Homes, 1);
        let shared = homes_shared() && share_home((heap, id, buffer), slot);
        if shared {
            self.shared.push((heap, id, buffer));
        }
        shared
    }

    pub(crate) fn zeros(&self, heap: usize) -> Option<u32> {
        self.zeros.filter(|z| z.0 == heap).map(|z| z.1)
    }

    pub(crate) fn note_zeros(&mut self, heap: usize, slot: u32) {
        self.zeros = Some((heap, slot));
    }

    /// `bytes` (a multiple of 16) of the list's upload memory for a record
    /// set: the host address and where to write.
    pub(crate) fn room(&mut self, list: &HostList, bytes: u32) -> Option<(u64, *mut u8)> {
        if let Some(page) = &mut self.page
            && page.used + bytes <= page.size
        {
            let at = page.used;
            page.used += bytes;
            return Some((page.gpu + u64::from(at), (page.data + at as usize) as *mut u8));
        }
        let size = self.next_page.max(bytes.next_multiple_of(256));
        let (gpu, data) = list.scratch(u64::from(size))?;
        self.page = Some(Page { gpu, data: data as usize, used: bytes, size });
        self.next_page = (size * 2).min(PAGE_MOST);
        Some((gpu, data))
    }

    /// The last set of the stage whose views lie at `stage`, of `n` views,
    /// taken out for a draw to bring up to date ([`Records::keep_memo`] puts
    /// it back): the one kept, or an empty one.
    pub(crate) fn memo(&mut self, stage: usize, n: usize) -> Memo {
        match self.memos.iter().position(|m| m.stage == stage && m.set.len() == n) {
            Some(i) => self.memos.remove(i),
            None => Memo { stage, epoch: 0, gpu: 0, from: vec![(NO_TABLE, false); n], set: vec![[0; 4]; n] },
        }
    }

    /// See [`Records::memo`]: the newest of at most [`MEMOS`].
    pub(crate) fn keep_memo(&mut self, memo: Memo) {
        if self.memos.len() >= MEMOS {
            self.memos.remove(0);
        }
        self.memos.push(memo);
    }

    /// The list's epoch as [`Records::begin`] saw it.
    pub(crate) fn epoch(&self) -> u64 {
        self.at.1
    }

    /// The list's dynamic slots went back (it ran, or was reset): its homes
    /// with them, the shared ones it used are let go of, and what was known
    /// by them is forgotten.
    pub(crate) fn slots_gone(&mut self) {
        self.kept.clear();
        self.known.clear();
        self.sets_kept.clear();
        self.sets.clear();
        self.memos.clear();
        self.homes.clear();
        self.zeros = None;
        shared_let_go(&mut self.shared);
    }
}

/// A title record's two words that tell views apart (its first is the tag).
fn key(words: [u32; 3]) -> u64 {
    u64::from(words[1]) << 32 | u64::from(words[2])
}

/// Counts `n` of `what` (diagnostics builds; nothing otherwise).
#[inline]
pub(crate) fn count(what: Count, n: u64) {
    #[cfg(feature = "diagnostics")]
    stats::add(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}

/// Since the start, of the programs translated or read from the cache while
/// the switch is on: all; those with records; the views in them; and of the
/// table entries the tables still hold, constant buffers and other buffer
/// views (entries of four dwords: a texture's has eight).
#[cfg(feature = "diagnostics")]
static PROGRAMS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A program was translated (or read from the cache): `used` its console
/// resources.
#[cfg(feature = "diagnostics")]
pub(crate) fn translated(host: &arden_shader::emit::HostShader, used: &[arden_shader::UsedResource]) {
    use arden_shader::{ResourceType, RootType};
    if !on() {
        return;
    }
    PROGRAMS[0].fetch_add(1, Relaxed);
    PROGRAMS[1].fetch_add(u64::from(!host.light_views.is_empty()), Relaxed);
    PROGRAMS[2].fetch_add(host.light_views.len() as u64, Relaxed);
    let left = |u: &&arden_shader::UsedResource| {
        u.root == RootType::Table
            && !host.light_views.iter().any(|l| l.table_slot == u.slot && l.table_offset_dwords == u.table_offset_dwords)
    };
    for u in used.iter().filter(left) {
        match u.kind {
            ResourceType::Cbv => PROGRAMS[3].fetch_add(1, Relaxed),
            ResourceType::Srv | ResourceType::Uav if u.dwords == 4 => PROGRAMS[4].fetch_add(1, Relaxed),
            _ => 0,
        };
    }
}

#[cfg(feature = "diagnostics")]
mod stats {
    use super::*;

    static COUNTED: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
    static LOGGED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn add(what: Count, n: u64) {
        COUNTED[what as usize].fetch_add(n, Relaxed);
        if what != Count::Sets && what != Count::Fresh {
            return;
        }
        let now = crate::host::now_ms();
        let last = LOGGED.load(Relaxed);
        if now < last + 1000 || LOGGED.compare_exchange(last, now, Relaxed, Relaxed).is_err() || last == 0 {
            return;
        }
        let c = COUNTED.each_ref().map(|a| a.swap(0, Relaxed));
        let of = |what: Count| c[what as usize];
        let programs = PROGRAMS.each_ref().map(|a| a.load(Relaxed));
        let lowered = arden_shader::emit::light_counts();
        tracing::info!(
            "light tables per second (ARDEN_TABLES_LIGHT): {} record sets bound, {} of them sets their list had written already, {} their stage's last set \
             unchanged; {} views in those written, {} of them as in their stage's last set: \
             {} known in their list, found {} in title memory in place, \
             {} in a host copy, {} as a constant buffer's copy at submission; read as zeros: {} no table, {} no view, {} not a buffer, {} no host copy, \
             {} no slot or memory; {} homes made, {} taken from the shared ones; {:.1} ms of the list threads",
            of(Count::Sets),
            of(Count::SetsAgain),
            of(Count::SetsSame),
            of(Count::Views),
            of(Count::ViewsSame),
            of(Count::Known),
            of(Count::InPlace),
            of(Count::Copy),
            of(Count::Snapshot),
            of(Count::NoTable),
            of(Count::NoView),
            of(Count::NotBuffer),
            of(Count::NoCopy),
            of(Count::NoRoom),
            of(Count::Homes),
            of(Count::HomesShared),
            of(Count::Nanos) as f64 / 1e6,
        );
        tracing::info!(
            "light tables, what fell back, per second (ARDEN_TABLES_LIGHT): {} tables read at another table of the same views; {} tables still made afresh ({} of programs that read a constant buffer through \
             their table), {} slots, {} of them buffer views; since the start: {} programs, {} with records, {} views in records, left to the tables {} \
             constant buffers and {} other buffer views; of the programs translated in this run: {} lowered, {} with records, {} without room for them in \
             the root signature, {} views left because their table is picked from at computed places, {} because they are also read by their descriptor",
            of(Count::TablesSame),
            of(Count::Fresh),
            of(Count::FreshConstants),
            of(Count::FreshSlots),
            of(Count::FreshBufferSlots),
            programs[0],
            programs[1],
            programs[2],
            programs[3],
            programs[4],
            lowered[0],
            lowered[1],
            lowered[2],
            lowered[3],
            lowered[4],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a list knows of a record holds for one recording and one heap
    /// if nothing in the list can make it stale, for one epoch otherwise;
    /// and so its sets. Its homes hold until its slots go back.
    #[test]
    fn what_is_known_is_forgotten_when_it_may_be_stale() {
        let mut r = Records::default();
        let (a, b, c) = ([7, 1, 2], [7, 1, 3], [7, 1, 4]);
        r.begin_at((1, 10, 0x1000));
        assert_eq!(r.known(a), None);
        r.note(a, [5, 16, 48], false);
        r.note(c, [6, 32, 64], true);
        r.note_set(77, 0x9000, false);
        r.note_set(78, 0x9100, true);
        r.note_zeros(0x1000, 9);
        assert_eq!(r.known(a), Some(([5, 16, 48], false)));
        assert_eq!(r.known(b), None, "another record");
        r.begin_at((1, 10, 0x1000));
        assert_eq!((r.known(a), r.set(77)), (Some(([5, 16, 48], false)), Some(0x9000)), "the same epoch and heap");
        r.begin_at((1, 11, 0x1000));
        assert_eq!((r.known(a), r.set(77)), (None, None), "something changed in the list: a copy may be stale");
        if keeps() {
            assert_eq!((r.known(c), r.set(78)), (Some(([6, 32, 64], true)), Some(0x9100)), "memory in place is not");
        }
        r.begin_at((1, 11, 0x2000));
        assert_eq!((r.known(c), r.set(78)), (None, None), "another heap's slots");
        assert_eq!(r.zeros(0x2000), None);
        assert_eq!(r.zeros(0x1000), Some(9), "the first heap's slot is still the list's");
        r.note(c, [6, 32, 64], true);
        r.begin_at((2, 12, 0x2000));
        assert_eq!(r.known(c), None, "another recording: what kept the memory for the list is gone");
        r.note(c, [6, 32, 64], true);
        r.slots_gone();
        assert_eq!((r.known(c), r.zeros(0x1000)), (None, None));
    }

    /// A shared home is one slot for every list that asks, taken by the
    /// list that made it first; it stays while a list uses it and for
    /// [`HOME_IDLE`] frames after, then goes.
    #[test]
    fn a_shared_home_is_kept_while_lists_use_it() {
        // (A title heap and a buffer no one else has: addresses of this test's.)
        let key = (0x7e57_0000usize, u64::MAX - 7, 0x7e57_1000usize);
        assert_eq!(shared_home(key), None);
        assert!(share_home(key, 41), "the first list's slot is the home");
        assert!(!share_home(key, 42), "a second list's is not");
        assert_eq!(shared_home(key), Some(41));
        let users = |key| HOMES.lock().unwrap().as_ref().and_then(|h| h.get(&key).map(|home| home.users));
        assert_eq!(users(key), Some(2));
        shared_let_go(&mut vec![key]);
        shared_let_go(&mut vec![key, key]);
        assert_eq!(users(key), Some(0), "never below none");
        assert_eq!(shared_home(key), Some(41), "kept for the next list");
        HOMES.lock().unwrap().as_mut().unwrap().remove(&key);
    }

    /// A record says a first byte on a dword and an end below the byte reads
    /// outside a view are made at.
    #[test]
    fn a_record_holds_only_what_its_dwords_can_say() {
        assert_eq!(fits(16, 48), Some((16, 48)));
        assert_eq!(fits(0x0a00_0004, 0), Some((0x0a00_0004, 0)));
        assert_eq!(fits(18, 48), None, "not on a dword");
        let most = u64::from(arden_shader::emit::LIGHT_OUTSIDE);
        assert_eq!(fits(most - 64, 64), Some(((most - 64) as u32, 64)));
        assert_eq!(fits(most - 64, 68), None, "past what a read can reach");
        assert_eq!(fits(u64::MAX - 8, 64), None);
    }

    /// A constant buffer outside the memory the card reads in place is a
    /// copy of its bytes in the list's scratch memory, taken when the list is
    /// submitted: one for every ask of the same bytes, at the place in a
    /// scratch chunk that the record names.
    #[test]
    fn a_constant_buffer_outside_the_ports_memory_is_a_copy_taken_at_submission() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let words: Vec<u32> = (0..48u32).map(|i| 0x0101_0101u32.wrapping_mul(i + 3) ^ 0x4000_0000).collect();
        let (address, size) = (words.as_ptr() as u64 + 16, 96u32);
        if crate::port::wanted(address, u64::from(size)) {
            return; // (this test's memory is none of the title's)
        }
        let list = host.new_list().expect("host list");
        let view = View::Constant(address, size);
        let first = place(&list, &view, None).unwrap_or_else(|why| panic!("no copy in scratch memory: {why:?}"));
        assert_eq!((first.kind, first.bytes, first.first % 4), (Count::Snapshot, size, 0));
        let again = place(&list, &view, None).unwrap_or_else(|why| panic!("no copy the second time: {why:?}"));
        assert_eq!(windows::core::Interface::as_raw(&again.buffer), windows::core::Interface::as_raw(&first.buffer));
        assert_eq!(again.first, first.first, "one copy for every ask");
        assert_eq!(place(&list, &View::Constant(0, 0), None).err(), Some(Count::NoView), "a null constant buffer view");
        list.close();
        host.execute(&[&list]);
        let mut data = std::ptr::null_mut();
        // SAFETY: a mapped scratch chunk of the list, read after its
        // submission ran; the record's bytes lie inside it.
        let got = unsafe {
            first.buffer.Map(0, None, Some(&mut data)).expect("the chunk's mapping");
            std::slice::from_raw_parts(data.cast::<u8>().add(first.first as usize).cast::<u32>(), size as usize / 4).to_vec()
        };
        assert_eq!(got, words[4..28], "the bytes as of the submission");
    }

    /// A found view is remembered by its record (`ARDEN_LIGHT_FOUND`): a
    /// constant buffer's or a placed view's record names its view for good,
    /// an entry of the views' table only while it is at the record's
    /// generation; and every record has a place among those remembered.
    #[test]
    fn a_found_view_is_remembered_while_its_record_names_it() {
        assert!(crate::descriptor::lasting(12, 1 << 30), "a constant buffer's");
        assert!(crate::descriptor::lasting(12, 2 << 30), "a placed view's");
        assert!(!crate::descriptor::lasting(u32::MAX - 1, 5), "no such entry of the views' table");
        for k in [0, 1, u64::MAX, key([7, 0x8000_0001, 0xC000_0002])] {
            assert!(found_at(k) < FOUND_MOST);
        }
    }

    /// What a list knows of a title record is found by the two words that
    /// name its view.
    #[test]
    fn the_keys_of_title_records_are_their_two_words() {
        assert_ne!(key([7, 1, 2]), key([7, 2, 1]));
        assert_eq!(key([7, 1, 2]), key([9, 1, 2]), "the tag tells nothing apart");
        assert_eq!(key([7, 0x8000_0001, 0xC000_0002]), 0x8000_0001_C000_0002);
    }
}
