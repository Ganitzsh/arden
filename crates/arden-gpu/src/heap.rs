//! The allocator of the layer's own Rust code: mimalloc, or the system's heap with
//! `ARDEN_ALLOCATOR=system`.
//!
//! mimalloc is the default since the parent fork's v2026.11.30.01 (it keeps a
//! heap per thread: the submitting thread's thousands of small blocks a
//! submission do not meet the process heap's locks). What it costs is memory:
//! on a 32 GB PC where the frame does not wait for the submitting thread it
//! measured 1 to 1.5 GB more private memory for the same frame rate
//! (2026-11-30, mimalloc 0.1.48 on the base before). The switch is for such
//! PCs and for measuring.
//!
//! Only blocks of the layer's Rust code go there: the title's code, its C runtime,
//! the graphics runtime and the driver keep the process heap. The choice is
//! made at the first allocation, before any thread of the layer's starts, and never
//! changes, so every block is released to the allocator that made it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering};

/// 0: not chosen yet; [`MIMALLOC`]; [`SYSTEM`].
static CHOICE: AtomicU8 = AtomicU8::new(0);
const MIMALLOC: u8 = 1;
const SYSTEM: u8 = 2;

#[cfg(windows)]
unsafe extern "system" {
    /// kernel32's, declared here: read without allocating.
    fn GetEnvironmentVariableA(name: *const u8, buffer: *mut u8, size: u32) -> u32;
}

/// Whether `ARDEN_ALLOCATOR` is `system`, read without allocating.
#[cfg(windows)]
fn system_asked() -> bool {
    let mut value = [0u8; 16];
    // SAFETY: a NUL-terminated name and a buffer of the length given.
    let len = unsafe { GetEnvironmentVariableA(c"ARDEN_ALLOCATOR".as_ptr().cast(), value.as_mut_ptr(), value.len() as u32) };
    let len = len as usize;
    len > 0 && len < value.len() && value[..len].eq_ignore_ascii_case(b"system")
}

/// Other targets keep mimalloc.
#[cfg(not(windows))]
fn system_asked() -> bool {
    false
}

#[inline]
fn choice() -> u8 {
    let c = CHOICE.load(Ordering::Relaxed);
    if c != 0 {
        return c;
    }
    // The first call is made before any other thread runs Rust code; were
    // two to race here, both read the same environment and choose alike.
    let c = if system_asked() { SYSTEM } else { MIMALLOC };
    CHOICE.store(c, Ordering::Relaxed);
    c
}

/// The allocator of the layer's Rust code (see the module).
pub(crate) struct Heap;

// SAFETY: each call goes unchanged to one of two allocators, the same one
// for every call of the process (`choice` never changes once made).
unsafe impl GlobalAlloc for Heap {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe { if choice() == MIMALLOC { mimalloc::MiMalloc.alloc(layout) } else { System.alloc(layout) } }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe { if choice() == MIMALLOC { mimalloc::MiMalloc.alloc_zeroed(layout) } else { System.alloc_zeroed(layout) } }
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on; the block came from the same allocator.
        unsafe { if choice() == MIMALLOC { mimalloc::MiMalloc.dealloc(at, layout) } else { System.dealloc(at, layout) } }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on; the block came from the same allocator.
        unsafe { if choice() == MIMALLOC { mimalloc::MiMalloc.realloc(at, layout, size) } else { System.realloc(at, layout, size) } }
    }
}

#[cfg(test)]
mod tests {
    use super::Heap;
    use std::alloc::{GlobalAlloc, Layout};

    /// A block is made, grown and released through the allocator chosen.
    #[test]
    fn blocks_go_and_come_back() {
        let layout = Layout::from_size_align(64, 16).unwrap();
        // SAFETY: a valid layout; the block is released with the layout it has.
        unsafe {
            let at = Heap.alloc_zeroed(layout);
            assert!(!at.is_null() && *at == 0);
            let more = Heap.realloc(at, layout, 4096);
            assert!(!more.is_null());
            Heap.dealloc(more, Layout::from_size_align(4096, 16).unwrap());
        }
    }
}
