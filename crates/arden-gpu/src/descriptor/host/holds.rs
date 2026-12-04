//! A list holds what the buffer views of its fresh tables show, one
//! reference to each resource (`ARDEN_LIST_HOLDS=1`; off unless set;
//! `ARDEN_AB` can flip it while the title runs).
//!
//! From MTrv0's fork (e923457e3, after ReTerryDavis's fork), where it was
//! run with three other switches in turns in 78e32066a: 1.1 ms a frame less
//! on their RX 9070 XT. Their numbers; not measured here.
//!
//! Without it each dynamic slot of a table made afresh from a list's views
//! ([`HostHeap::make_listed`], `ARDEN_LIST_VIEWS`) keeps its own resource
//! ([`HostHeap::keep_ref`]): the slot's lock, a reference to the same few
//! host copies of title memory taken from every translating thread at once,
//! and a retirement of what the slot showed for the list before, for every
//! entry of every such table (18,000 tables a frame there, tens of entries
//! each). With it the list holds one reference per resource until it has run
//! ([`Held`], on `crate::draw::State`); the slots it made so keep whatever
//! they kept before until something makes them otherwise.
//!
//! What keeps it right: a dynamic slot the list made so shows a resource the
//! slot itself does not hold. While the list may run, the list holds it.
//! Once it has run its slots are made null views ([`HostHeap::null_range`])
//! BEFORE they are given back, and only then is what the list held retired
//! (dropped when the submissions running by then have finished): a shader
//! that picks a slot by a wrong index reads a null view, never freed memory
//! (without the nulls the other tree lost the device so). The three steps go
//! in that order on a thread of their own ([`let_go`]): nulling on the
//! landing or submitting thread was a fifth of that thread's time there. A
//! slot nulled after it was given back would wipe the table of the list that
//! took it next, so the slots are given back only after the nulls. A table
//! made so is never shared with other lists (`ARDEN_SHARED_TABLES`): they
//! would give its slots back without the nulls, and do not hold what it
//! shows.
//!
//! Here only views that are not textures are held so; a texture's slot keeps
//! it as before. Texture residency and the eviction of slots find what shows
//! a texture by what each slot keeps ([`HostHeap::slots_showing`],
//! [`HostHeap::slots_stamped`]): a texture only a list held would look shown
//! by no slot, and could be let go from under a list that runs. Their fork
//! holds textures too.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

use super::{HostHeap, host, null_buffer_view};

/// The resources a list's fresh tables show, one reference each, by address.
pub(crate) type Held = std::collections::HashMap<usize, ID3D12Resource, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

/// A list's runs of dynamic slots: title heap, host heap id, first, count.
pub(crate) type Runs = Vec<(usize, u64, u32, u32)>;

/// Whether lists hold what their tables' buffer views show ([`Held`]). Read
/// once for each table made: the table's slots are nulled when they are
/// given back if it was on then, whatever it is by that time.
pub(crate) fn list_holds() -> bool {
    crate::asked_for!("ARDEN_LIST_HOLDS")
}

/// `resource` held by `held`, a reference taken the first time.
pub(super) fn hold(held: &mut Held, resource: Option<&ID3D12Resource>) {
    if let Some(r) = resource {
        held.entry(windows::core::Interface::as_raw(r) as usize).or_insert_with(|| r.clone());
    }
}

/// A block of null buffer views in a heap the card does not see, copied over
/// ranges of slots ([`HostHeap::null_range`]).
fn nulls() -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, u32)> {
    const N: u32 = 4096;
    struct Block {
        _heap: ID3D12DescriptorHeap,
        start: usize,
    }
    // SAFETY: descriptor heaps are free-threaded; the block is only read
    // once it is made.
    unsafe impl Send for Block {}
    // SAFETY: as above.
    unsafe impl Sync for Block {}
    static BLOCK: OnceLock<Option<Block>> = OnceLock::new();
    let block = BLOCK.get_or_init(|| {
        let host = host()?;
        // SAFETY: plain object creation; views made in its own slots.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: N,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            for i in 0..N as usize {
                null_buffer_view(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step });
            }
            Some(Block { _heap: heap, start })
        }
    });
    block.as_ref().map(|b| (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.start }, N))
}

impl HostHeap {
    /// Slot `index` (a dynamic one) shows `resource` from a list's view
    /// ([`HostHeap::make_listed`]): held by the list if it holds (`held`)
    /// and the view is no texture's, else kept by the slot as before.
    pub(super) fn keep_listed(&self, index: u32, resource: Option<&ID3D12Resource>, texture: bool, held: Option<&mut Held>) {
        match held {
            Some(held) if !texture => hold(held, resource),
            _ => self.keep_ref(index, resource),
        }
    }

    /// Slots `first..first + n` (dynamic ones) and their raw twins are null
    /// views, and their strides 0 (a list's, before they are given back:
    /// [`Held`]). What the slots keep is left as it is: given back, they
    /// retire it as before.
    pub(crate) fn null_range(&self, first: u32, n: u32) {
        if self.sampler || n == 0 || first < self.count {
            return;
        }
        let (Some(host), Some((nulls, most))) = (host(), nulls()) else {
            return;
        };
        let end = first.saturating_add(n).min(self.count + self.dynamic);
        if first >= end {
            return;
        }
        let copy = |to: u32, count: u32| {
            let mut done = 0;
            while done < count {
                let k = (count - done).min(most);
                // SAFETY: slots of our heap, and null views of a heap the
                // card does not see.
                unsafe {
                    host.device.CopyDescriptorsSimple(k, self.cpu(to + done), nulls, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                };
                done += k;
            }
        };
        copy(first, end - first);
        for index in first..end {
            self.write_stride(index, 0);
        }
        let twins = end.min(self.twins.len() as u32);
        if first < twins {
            for made in &self.twins[first as usize..twins as usize] {
                made.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            copy(self.raw + first, twins - first);
        }
    }
}

/// What a list lets go of when it has run, is reset or released: the runs
/// its tables made under [`list_holds`] (`nulled`), all its runs (`dynamic`,
/// given back retiring what the slots keep if `retire_resources`, as
/// `crate::descriptor::release_dynamic_batch` does) and what it held. With
/// nothing to null, as without the switch: the runs given back here and now.
/// Else on [`later`]'s thread, in this order: the nulls, the runs given
/// back, what was held retired.
pub(crate) fn let_go(nulled: Runs, dynamic: Runs, held: Held, retire_resources: bool) {
    if nulled.is_empty() {
        crate::descriptor::release_dynamic_batch(&dynamic, retire_resources);
        if !held.is_empty() {
            crate::host::retire(held);
        }
        return;
    }
    let work = Work { nulled, dynamic, held, retire_resources };
    match later() {
        // (Only if the thread is gone does the work come back.)
        Some(sender) => {
            if let Err(std::sync::mpsc::SendError(work)) = sender.send(work) {
                work.run();
            }
        }
        None => work.run(),
    }
}

struct Work {
    nulled: Runs,
    dynamic: Runs,
    held: Held,
    retire_resources: bool,
}

// SAFETY: D3D12 objects are free-threaded; each held reference is let go
// once, by whichever thread runs the work.
unsafe impl Send for Work {}

impl Work {
    fn run(self) {
        crate::descriptor::null_dynamic_all(&self.nulled);
        crate::descriptor::release_dynamic_batch(&self.dynamic, self.retire_resources);
        if !self.held.is_empty() {
            crate::host::retire(self.held);
        }
        #[cfg(feature = "diagnostics")]
        LET_GO.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Lists let go of on [`later`]'s thread since the start (tests).
#[cfg(feature = "diagnostics")]
static LET_GO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The thread lists' nulls and slots go to (`arden-holds`), made on first
/// use; `None` if it could not be made (the work is done where it is asked).
fn later() -> Option<&'static std::sync::mpsc::Sender<Work>> {
    static LATER: OnceLock<Option<std::sync::mpsc::Sender<Work>>> = OnceLock::new();
    LATER
        .get_or_init(|| {
            let (sender, receiver) = std::sync::mpsc::channel::<Work>();
            std::thread::Builder::new()
                .name("arden-holds".into())
                .spawn(move || {
                    for work in receiver {
                        work.run();
                    }
                })
                .ok()?;
            Some(sender)
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer for slots to show.
    fn buffer() -> Option<ID3D12Resource> {
        host()?.upload_buffer(256).map(|(b, _)| b)
    }

    /// The list holds each resource once, however many slots show it.
    #[test]
    fn a_list_holds_one_reference_per_resource() {
        let (Some(a), Some(b)) = (buffer(), buffer()) else {
            eprintln!("no host GPU; skipped");
            return;
        };
        let before = crate::host::references(&a);
        let mut held = Held::default();
        for _ in 0..5 {
            hold(&mut held, Some(&a));
        }
        hold(&mut held, Some(&b));
        hold(&mut held, None);
        assert_eq!(held.len(), 2);
        assert_eq!(crate::host::references(&a), before + 1);
        drop(held);
        assert_eq!(crate::host::references(&a), before);
    }

    /// With holds, a slot made from a list's buffer view keeps what it kept
    /// before, and the list holds the view's resource; a texture's view, or
    /// one made without holds, is kept by its slot. Nulled, a range's twins
    /// are noted null, and a range past the heap is cut.
    #[test]
    fn slots_made_for_a_holding_list_are_held_by_it_and_nulled() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let (Some(earlier), Some(shown)) = (buffer(), buffer()) else {
            return;
        };
        let Some(first) = heap.dynamic(4) else {
            return;
        };
        heap.keep_ref(first, Some(&earlier));
        let raw = |r: &ID3D12Resource| windows::core::Interface::as_raw(r);
        let mut held = Held::default();
        heap.keep_listed(first, Some(&shown), false, Some(&mut held));
        assert_eq!(heap.kept_in(first).as_ref().map(raw), Some(raw(&earlier)), "the slot keeps what it kept");
        assert!(held.contains_key(&(raw(&shown) as usize)));
        // Without, or for a texture: the slot keeps it.
        heap.keep_listed(first + 1, Some(&shown), false, None);
        assert_eq!(heap.kept_in(first + 1).as_ref().map(raw), Some(raw(&shown)));
        heap.keep_listed(first + 2, Some(&shown), true, Some(&mut held));
        assert_eq!(heap.kept_in(first + 2).as_ref().map(raw), Some(raw(&shown)));
        // The list's one reference is its own: let go with what it held.
        let with = crate::host::references(&shown);
        drop(held);
        assert_eq!(crate::host::references(&shown), with - 1);
        // Nulled: no twin noted.
        if let Some(twin) = heap.twins.get(first as usize) {
            twin.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        heap.null_range(first, 4);
        if let Some(twin) = heap.twins.get(first as usize) {
            assert!(!twin.load(std::sync::atomic::Ordering::Relaxed));
        }
        heap.null_range(heap.count + heap.dynamic - 2, 50);
        // Title slots are never nulled so.
        heap.null_range(0, 1);
        heap.release(heap.id(), first, 4, true);
    }

    /// With runs to null, the work is done on the thread of its own; with
    /// none, here and now.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn runs_to_null_are_given_back_on_the_thread_after_the_nulls() {
        use std::sync::atomic::Ordering::Relaxed;
        // (Runs of a heap no title heap has: nothing is touched.)
        let before = LET_GO.load(Relaxed);
        let_go(Vec::new(), vec![(1, 2, 3, 4)], Held::default(), true);
        assert_eq!(LET_GO.load(Relaxed), before, "nothing to null: not sent");
        let_go(vec![(1, 2, 3, 4)], vec![(1, 2, 3, 4)], Held::default(), true);
        let waited = std::time::Instant::now();
        while LET_GO.load(Relaxed) == before && waited.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert!(LET_GO.load(Relaxed) > before);
    }
}
