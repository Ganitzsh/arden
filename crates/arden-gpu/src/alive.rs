//! Host buffers alive now, by the heap they lie in (diagnostics).
//!
//! The memory line says how many upload, shared and card buffers were made
//! since the start (`crate::host::MADE`), and the frame line how much of the
//! PC's memory the card uses, but not what holds that memory now. In one
//! run the card used 7.9 GB of the PC's memory (14.9 GB of its own in use of
//! a budget of 15.0 GB), and with the texture room at 75 % instead of 90 %
//! (12.6 GB of its own in use) still 9.0 GB. The DXGI non-local total
//! alone does not identify which buffers live in the PC's memory.
//!
//! Count committed buffers by their requested size and pooled CPU buffers
//! by the size of each backing heap, including its empty space. A small
//! COM object rides on each allocation as private data and is released
//! when that allocation is destroyed. The line is `host buffers alive now`
//! ([`line`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Object;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What heap a buffer lies in, as the makers name it.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// `D3D12_HEAP_TYPE_UPLOAD`: the PC's memory, write-combined.
    Upload = 0,
    /// A custom heap in the PC's memory, write-back pages, for uploads.
    WriteBack = 1,
    /// A custom heap in the PC's memory, write-back pages: host copies of
    /// title memory the CPU and the card share.
    Shared = 2,
    /// `D3D12_HEAP_TYPE_READBACK`: the PC's memory.
    ReadBack = 3,
    /// Backing heaps of the CPU-visible upload buffer pool.
    UploadPool = 4,
    /// Backing heaps of the CPU-visible shared buffer pool.
    SharedPool = 5,
    /// `D3D12_HEAP_TYPE_GPU_UPLOAD`: the card's memory the CPU maps.
    MappedCard = 6,
    /// `D3D12_HEAP_TYPE_DEFAULT` buffers with unordered access: the card's.
    Card = 7,
}

const KINDS: usize = Kind::Card as usize + 1;
const NAMES: [&str; KINDS] =
    ["upload", "write-back upload", "shared", "read-back", "upload pool heaps", "shared pool heaps", "mapped card", "card"];

/// By [`Kind`]: allocations alive and their bytes.
static ALIVE: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    kind: usize,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Notice>());
            gone_one(gone.kind, gone.bytes);
        }
        left
    }
}

fn made_one(kind: usize, bytes: u64) {
    ALIVE[kind][0].fetch_add(1, Relaxed);
    ALIVE[kind][1].fetch_add(bytes, Relaxed);
}

fn gone_one(kind: usize, bytes: u64) {
    ALIVE[kind][0].fetch_sub(1, Relaxed);
    ALIVE[kind][1].fetch_sub(bytes, Relaxed);
}

/// An allocation is counted until the runtime destroys its D3D12 object.
pub(crate) fn made(object: &ID3D12Object, kind: Kind, bytes: u64) {
    const KEY: GUID = GUID::from_u128(0x6a41d0c3_27e5_4b8f_9d62_0f3c8b51e7a4);
    let notice = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), kind: kind as usize, bytes }));
    made_one(kind as usize, bytes);
    // SAFETY: a COM object of ours with one reference, which this drops; the
    // D3D12 object takes its own and releases it when it is destroyed.
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        if object.SetPrivateDataInterface(&KEY, &notice).is_err() {
            // Not told when it goes: not counted at all, and ours freed now.
            drop(notice);
        }
    }
}

/// Live allocations by kind, with DXGI non-local usage shown separately.
pub(crate) fn line(shared: Option<u64>) {
    let alive = ALIVE.each_ref().map(sample);
    tracing::info!("{}", text(&alive, shared));
}

fn sample(count: &[AtomicU64; 2]) -> [u64; 2] {
    [count[0].load(Relaxed), count[1].load(Relaxed)]
}

#[cfg(test)]
pub(crate) fn heap_sample(kind: Kind) -> [u64; 2] {
    sample(&ALIVE[kind as usize])
}

fn text(alive: &[[u64; 2]; KINDS], shared: Option<u64>) -> String {
    let mib = |b: u64| b >> 20;
    let each: Vec<String> = NAMES.iter().zip(alive).map(|(name, [n, bytes])| format!("{name} {n} {} MiB", mib(*bytes))).collect();
    let cpu_bytes: u64 = alive[..Kind::MappedCard as usize].iter().map(|[_, bytes]| bytes).sum();
    let non_local_usage = shared.map_or_else(|| "unavailable".into(), |bytes| format!("{} MiB", mib(bytes)));
    format!(
        "host buffers alive now: {}; CPU backing tracked {} MiB; DXGI non-local usage {non_local_usage}",
        each.join(", "),
        mib(cpu_bytes)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line sums the kinds that lie in the PC's memory, not the card's.
    #[test]
    fn the_line_sums_what_lies_in_the_pcs_memory() {
        let mb = |v: u64| v << 20;
        let alive = [[3, mb(100)], [1, mb(10)], [7, mb(2000)], [2, mb(5)], [1, mb(64)], [2, mb(128)], [4, mb(400)], [9, mb(900)]];
        let line = text(&alive, Some(mb(8000)));
        assert!(line.contains("upload 3 100 MiB, write-back upload 1 10 MiB, shared 7 2000 MiB, read-back 2 5 MiB"), "{line}");
        assert!(line.contains("upload pool heaps 1 64 MiB, shared pool heaps 2 128 MiB"), "{line}");
        assert!(line.contains("mapped card 4 400 MiB, card 9 900 MiB"), "{line}");
        assert!(line.contains("CPU backing tracked 2307 MiB; DXGI non-local usage 8000 MiB"), "{line}");
        assert!(text(&alive, None).ends_with("DXGI non-local usage unavailable"));
    }
}
