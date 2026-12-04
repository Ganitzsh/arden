//! `ARDEN_ARENA_MEMORY=1`: `SLOT_MEMORY`'s directory over the title's
//! graphics memory where renderer port 1 (`crate::port`) opened it in place.
//!
//! The port opens the title's graphics reservation below 4 GiB as a heap over a
//! view of ours of its pages, and places title buffers there: the card reads
//! and writes the title's bytes where the title has them, with no copy. Here
//! one more buffer is placed over the whole of each such region, and the
//! directory names it for every page of the region: a shader that reads
//! through `SLOT_MEMORY` (workstream 1, `ARDEN_ARENA_ROOTS`) finds the same
//! bytes as a draw's views do, and what it stores is the title's at once.
//! Nothing is copied, watched or sent, and no thread of ours runs for it.
//!
//! Why not copies in the card's memory (`=2`, the parent module): with the port
//! on, the old path has almost nothing to do for this memory, so copies only
//! add (arena2: 13-15 ms a frame on the submitting thread, 20.7 fps against
//! 23.2, run of 12-03 15:08).
//!
//! The port tells of its regions as they are opened and forgotten
//! ([`region_opened`], [`region_gone`]); the directory follows at the next
//! submission ([`prepare`]). Until then a page of a region gone still reads
//! the region's old pages through our view (as the port's own placed buffers
//! do until they are let go): never another process's memory, nor freed.
//!
//! shortcut: the port's regions only (below 4 GiB, one stretch of one
//! section); the rest of the directory is as before.

use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use super::{K64, Mode, PENDING, RETIRE, mode};

/// What the port told of its regions, in order.
enum Told {
    Opened { start: u64, end: u64, heap: ID3D12Heap, view: Arc<crate::inplace::SectionView> },
    Gone { start: u64, end: u64 },
}

// SAFETY: D3D12 heaps are free-threaded; the view is a mapping of ours that
// nothing here writes through.
unsafe impl Send for Told {}

static TOLD: Mutex<Vec<Told>> = Mutex::new(Vec::new());

/// The port opened `[start, end)` of title memory as `heap`, over `view`
/// (`crate::port::place_in`).
pub(crate) fn region_opened(start: u64, end: u64, heap: &ID3D12Heap, view: &Arc<crate::inplace::SectionView>) {
    if mode() == Mode::InPlace {
        TOLD.lock().unwrap_or_else(|e| e.into_inner()).push(Told::Opened { start, end, heap: heap.clone(), view: view.clone() });
    }
}

/// The port forgot `[start, end)` (other pages mapped there, or the section
/// gone).
pub(crate) fn region_gone(start: u64, end: u64) {
    if mode() == Mode::InPlace {
        TOLD.lock().unwrap_or_else(|e| e.into_inner()).push(Told::Gone { start, end });
    }
}

/// A region the directory names: its buffer, and what keeps its bytes.
struct Held {
    start: u64,
    end: u64,
    /// Kept while the directory's views name it (read by the tests alone).
    #[cfg_attr(not(test), allow(dead_code))]
    buffer: ID3D12Resource,
    /// Its number in the directory (`crate::memory::card_copy`).
    number: u32,
    _heap: ID3D12Heap,
    _view: Arc<crate::inplace::SectionView>,
    /// For a region gone: the fence value after which it may go ([`PENDING`]
    /// until the next submission says it).
    retire: u64,
}

struct State {
    held: Vec<Held>,
    retired: Vec<Held>,
}

// SAFETY: as [`Told`]; only under the mutex.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { held: Vec::new(), retired: Vec::new() });

/// At a submission: what the port told is put in the directory. `last`: the
/// last fence value given out.
pub(super) fn prepare(device: &ID3D12Device, fence: &ID3D12Fence, last: u64) {
    let told = std::mem::take(&mut *TOLD.lock().unwrap_or_else(|e| e.into_inner()));
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !st.retired.is_empty() {
        // SAFETY: a live fence.
        let completed = unsafe { fence.GetCompletedValue() };
        for r in &mut st.retired {
            if r.retire == PENDING {
                r.retire = last + RETIRE;
            }
        }
        let (done, kept): (Vec<Held>, Vec<Held>) = std::mem::take(&mut st.retired).into_iter().partition(|r| r.retire <= completed);
        st.retired = kept;
        release(done);
    }
    for told in told {
        match told {
            Told::Opened { start, end, heap, view } => {
                if let Some(held) = hold(device, start, end, heap, view) {
                    st.held.push(held);
                }
            }
            Told::Gone { start, end } => {
                crate::memory::cards_gone(start / K64, end.div_ceil(K64));
                let (gone, kept): (Vec<Held>, Vec<Held>) = std::mem::take(&mut st.held).into_iter().partition(|h| h.start < end && start < h.end);
                st.held = kept;
                st.retired.extend(gone.into_iter().map(|h| Held { retire: PENDING, ..h }));
            }
        }
    }
}

/// A buffer over the whole region, named in the directory for each of its
/// pages that has no entry yet, writable.
fn hold(device: &ID3D12Device, start: u64, end: u64, heap: ID3D12Heap, view: Arc<crate::inplace::SectionView>) -> Option<Held> {
    let len = end - start;
    if !start.is_multiple_of(K64) || !len.is_multiple_of(K64) || len == 0 {
        return None;
    }
    let buffer = match crate::inplace::place(device, &heap, 0, len) {
        Ok(buffer) => buffer,
        Err(e) => {
            tracing::warn!(%e, start = format_args!("{start:#x}"), len, "arena memory: no buffer over a region in place; the directory is as before there");
            return None;
        }
    };
    crate::host::name(&buffer, || format!("arena memory: title memory in place at {start:#x}, {len:#x} bytes"));
    let Some(n) = crate::memory::card_copy(&buffer, len) else {
        tracing::warn!("arena memory: the directory has no number left for a region in place");
        return None;
    };
    crate::memory::card_pages(n, (0..len / K64).map(|k| (start / K64 + k, k * K64)), false);
    tracing::info!(
        start = format_args!("{start:#x}"),
        len,
        copy = n,
        "arena memory (ARDEN_ARENA_MEMORY=1): SLOT_MEMORY names title memory in place, where renderer port 1 opened it"
    );
    Some(Held { start, end, buffer, number: n, _heap: heap, _view: view, retire: 0 })
}

/// Regions gone whose fence has passed: out of the directory's list of
/// copies first, then their buffer, heap and view go (the view unmapped:
/// `crate::memory` must hold no buffer over it by then, or a heap's views
/// made later would be over memory that is no longer there).
fn release(done: Vec<Held>) {
    for held in done {
        crate::memory::card_released(held.number);
        drop(held);
    }
}

/// The buffer over the region in place that holds `[at, at + len)`, and the
/// byte of `at` in it.
#[cfg(test)]
fn held_at(at: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
    let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let h = st.held.iter().find(|h| h.start <= at && at + len <= h.end)?;
    Some((h.buffer.clone(), at - h.start))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A region as the port opens one (a heap over a view of ours of a
    /// section) on the software adapter: the buffer over all of it reads the
    /// title's bytes where the title has them, and the card's stores are the
    /// title's at once. Gone, it is held until the fence passes.
    #[test]
    fn warp_a_region_in_place_is_read_and_written_where_the_title_has_it() {
        use crate::memcalls::sys as mem;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        const LEN: usize = 2 * K64 as usize;
        const START: u64 = 0x2c00_0000;
        // SAFETY: a section of the test's own and the title's view of it, as
        // the runtime makes them.
        let (section, title) = unsafe {
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            (section, mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, LEN).Value as usize)
        };
        crate::inplace::title_memory_section(section as usize, LEN as u64, true);
        // SAFETY: the test's view.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title as *mut u8, LEN) };
        bytes[K64 as usize + 40..K64 as usize + 44].copy_from_slice(&[1, 2, 3, 4]);
        let Some(view) = crate::inplace::SectionView::map(section as usize, 0, LEN) else { return };
        let Ok(heap) = crate::inplace::open(&device, crate::inplace::From::Part(view.base(), LEN)) else {
            return; // (a host that opens no heap from memory: the port is never on there)
        };
        let held = hold(&device, START, START + LEN as u64, heap, view).expect("a buffer over the region");
        STATE.lock().unwrap().held.push(held);
        let (buffer, first) = held_at(START + K64 + 40, 4).expect("held");
        assert_eq!(first, K64 + 40);
        let mut rig = crate::inplace::Rig::new(&device).unwrap();
        assert_eq!(rig.fetch(&buffer, first, 4).unwrap(), [1, 2, 3, 4], "the title's bytes, read in place");
        rig.store(&buffer, 8, &[9; 4]).unwrap();
        assert_eq!(bytes[8..12], [9; 4], "the card's store is the title's at once");
        // Gone: out of the directory's list at once, held until the fence passes.
        region_gone_now(START, START + LEN as u64);
        assert!(held_at(START + 8, 4).is_none());
        assert_eq!(STATE.lock().unwrap().retired.iter().filter(|h| h.start == START).count(), 1);
        let done: Vec<Held> = {
            let mut st = STATE.lock().unwrap();
            let (done, kept) = std::mem::take(&mut st.retired).into_iter().partition(|h| h.start == START);
            st.retired = kept;
            done
        };
        let number = done[0].number;
        release(done);
        // Out of the directory's copies before our view is unmapped: no heap
        // made later has a view over memory that is gone (nor, here, of the
        // software adapter's buffer on the card's heaps).
        assert!(!crate::memory::holds_card(&buffer));
        // Its number is given again (held windows come and go,
        // `super::super::loose`), to the next buffer numbered.
        let again = crate::memory::card_copy(&buffer, LEN as u64).unwrap();
        assert_eq!(again, number, "a number let go is given again");
        assert!(crate::memory::holds_card(&buffer));
        crate::memory::card_released(again);
        assert!(!crate::memory::holds_card(&buffer));
        drop((buffer, rig));
        // SAFETY: the test's view and handle.
        unsafe {
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: title as *mut _ });
            crate::inplace::title_memory_section_gone(section as usize);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// What `=1` costs the submitting thread at a submission with nothing told:
    /// two locks, nothing else (arena2's prepare was 0.7 ms a submission).
    #[test]
    fn a_submission_with_nothing_told_costs_next_to_nothing() {
        let Some(device) = crate::inplace::tests::warp() else { return };
        // SAFETY: plain creation.
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        const N: u32 = 10_000;
        let started = std::time::Instant::now();
        for i in 0..N {
            prepare(&device, &fence, u64::from(i));
        }
        let each = started.elapsed() / N;
        eprintln!("ARDEN_ARENA_MEMORY=1 at a submission with nothing told: {each:?}");
        assert!(each < std::time::Duration::from_micros(50), "{each:?} a submission");
    }

    /// [`prepare`]'s handling of a region gone, without a fence.
    fn region_gone_now(start: u64, end: u64) {
        crate::memory::cards_gone(start / K64, end.div_ceil(K64));
        let mut st = STATE.lock().unwrap();
        let (gone, kept): (Vec<Held>, Vec<Held>) = std::mem::take(&mut st.held).into_iter().partition(|h| h.start < end && start < h.end);
        st.held = kept;
        st.retired.extend(gone.into_iter().map(|h| Held { retire: PENDING, ..h }));
    }
}
