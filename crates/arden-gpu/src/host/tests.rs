#[test]
#[ignore = "CPU membership measurement; run optimized with --ignored --nocapture"]
fn measure_large_buffer_membership_index() {
    use std::{hint::black_box, time::Instant};
    for count in [32usize, 64, 1024, 8192] {
        let declared: Vec<usize> = (0..count).map(|i| 0x10000 + i * 64).collect();
        let looked: Vec<_> = (0..count).map(|i| (0x10000 + (i * 47 % (count * 2)) * 64, i)).collect();
        let expected: Vec<_> = looked.iter().filter(|(key, _)| !declared.contains(key)).copied().collect();
        let loops = if count >= 8192 { 8 } else { 100 };
        let began = Instant::now();
        for _ in 0..loops {
            let (declared, looked) = (black_box(&declared), black_box(&looked));
            let actual: Vec<_> = looked.iter().filter(|(key, _)| !declared.contains(key)).copied().collect();
            assert_eq!(black_box(actual), expected);
        }
        let linear_ns = began.elapsed().as_nanos() as f64 / loops as f64;
        let began = Instant::now();
        for _ in 0..1000 {
            let (declared, looked) = (black_box(&declared), black_box(&looked));
            let index = super::large_identity_index(declared.len(), looked.len(), declared.iter().copied());
            let actual: Vec<_> = looked.iter().filter(|(key, _)| !index.as_ref().map_or_else(|| declared.contains(key), |set| set.contains(key))).copied().collect();
            assert_eq!(black_box(actual), expected);
        }
        let indexed_ns = began.elapsed().as_nanos() as f64 / 1000.0;
        println!("identities={count}, linear_ns={linear_ns:.0}, indexed_including_build_ns={indexed_ns:.0}");
    }
}

#[test]
fn indexed_buffer_membership_matches_linear_filter_with_duplicate_ranges() {
    for count in [0, 1, 32, 33, 256, 2048] {
        let declared: Vec<usize> = (0..count).map(|i| 0x10000 + (i % 701) * 64).collect();
        for looked_count in [0, 1, 8, 9, 64, 1024, 4096] {
            // Distinct bounds on repeated identities must survive in
            // their original order whenever that identity is absent.
            let looked: Vec<_> = (0..looked_count).map(|i| (0x10000 + ((i * 47) % 1103) * 64, i, i + 7)).collect();
            let index = super::large_identity_index(declared.len(), looked.len(), declared.iter().copied());
            assert_eq!(index.is_some(), count > 32 && looked_count > 8);
            let expected: Vec<_> = looked.iter().filter(|(key, _, _)| !declared.contains(key)).copied().collect();
            let actual: Vec<_> = looked.iter().filter(|(key, _, _)| !index.as_ref().map_or_else(|| declared.contains(key), |set| set.contains(key))).copied().collect();
            assert_eq!(actual, expected, "declared={count},looked={looked_count}");
        }
    }
}

#[test]
fn mapped_barrier_coalesces_concurrent_waiters() {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    let gate = Arc::new(super::MappedBarrier::new(()));
    let in_first = Arc::new(Barrier::new(2));
    let release_first = Arc::new(Barrier::new(2));
    let flushes = Arc::new(AtomicUsize::new(0));
    let coalesced = Arc::new(AtomicUsize::new(0));

    let g0 = gate.clone();
    let inf = in_first.clone();
    let rel = release_first.clone();
    let fl0 = flushes.clone();
    let t0 = std::thread::spawn(move || {
        let ran = g0
            .wait(|_| -> Result<(), ()> {
                fl0.fetch_add(1, Ordering::SeqCst);
                inf.wait();
                rel.wait();
                Ok(())
            })
            .unwrap();
        assert!(ran);
    });

    in_first.wait();
    let mut waiters = Vec::new();
    for _ in 0..5 {
        let g = gate.clone();
        let fl = flushes.clone();
        let co = coalesced.clone();
        waiters.push(std::thread::spawn(move || {
            let ran = g
                .wait(|_| -> Result<(), ()> {
                    fl.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
            if !ran {
                co.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    while gate.needed.load(Ordering::Acquire) < 6 {
        std::thread::yield_now();
    }
    release_first.wait();
    t0.join().unwrap();
    for w in waiters {
        w.join().unwrap();
    }
    assert_eq!(flushes.load(Ordering::SeqCst), 2);
    assert_eq!(coalesced.load(Ordering::SeqCst), 4);
}

#[test]
fn mapped_barrier_flushes_late_arrival_and_retries_after_error() {
    let gate = super::MappedBarrier::new(0usize);
    let err = gate.wait(|n| {
        *n += 1;
        Err("transient")
    });
    assert_eq!(err, Err("transient"));
    assert_eq!(gate.done.load(std::sync::atomic::Ordering::Acquire), 0);

    let ran1 = gate
        .wait(|n| -> Result<(), ()> {
            *n += 1;
            Ok(())
        })
        .unwrap();
    assert!(ran1);
    let ran2 = gate
        .wait(|n| -> Result<(), ()> {
            *n += 1;
            Ok(())
        })
        .unwrap();
    assert!(ran2);
    assert_eq!(*gate.state.lock().unwrap(), 3);
}

/// A failed call waits a second; a success clears the wait.
#[test]
fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
    use super::{Duration, Instant, SwapChainRetry};

    let start = Instant::now();
    let mut retry = SwapChainRetry::default();
    let mut attempts = 0;
    // Two seconds at 60 Hz, with a failure on every eligible attempt.
    for frame in 0..120 {
        retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
            attempts += 1;
            Err::<(), _>("desktop unavailable")
        });
    }
    assert_eq!(attempts, 2);
    let recovered = start + Duration::from_secs(2);
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
}

/// High residency priority for what the card writes in its own memory;
/// normal (none given) for what it only reads and for the PC's memory.
#[test]
fn memory_the_card_writes_is_kept_first() {
    use windows::Win32::Graphics::Direct3D12::*;
    let high = Some(D3D12_RESIDENCY_PRIORITY_HIGH);
    let own = (D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN);
    for flags in [
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    ] {
        assert_eq!(super::residency_priority(flags, own.0, own.1), high);
    }
    // A texture the title fills: read only.
    assert_eq!(super::residency_priority(D3D12_RESOURCE_FLAG_NONE, own.0, own.1), None);
    // The PC's memory, shared with the card or for uploads.
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    assert_eq!(super::residency_priority(uav, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0), None);
    assert_eq!(super::residency_priority(D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN), None);
    // The card's own memory named as a custom heap.
    assert_eq!(super::residency_priority(uav, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L1), high);
}

/// A list of ours is found by its name, with the debug layer's note or not.
#[cfg(feature = "diagnostics")]
#[test]
fn a_list_is_found_by_the_number_in_its_name() {
    assert_eq!(super::list_number("arden host list 7"), Some(7));
    assert_eq!(super::list_number("arden host list 158 (debug layer indirect)"), Some(158));
    assert_eq!(super::list_number("arden host list 7x"), None);
    assert_eq!(super::list_number("arden host list 7 x"), None);
    assert_eq!(super::list_number("another list 7"), None);
    assert_eq!(super::list_number(""), None);
}

/// What is there of a range some of whose pages are not: those bytes,
/// counted, and zeros for the rest, whatever the buffer held.
#[test]
fn what_is_there_is_read_and_the_rest_is_zeros() {
    use crate::memcalls::sys::*;
    const SIZE: usize = 0x8_0000;
    // SAFETY: a reservation of ours; only committed pages are written.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
        for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
            assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.add(from).write_bytes(0x5a, len);
        }
        // From an address inside a page, as textures are packed.
        let mut out = vec![0x77u8; SIZE - 0x300];
        assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
        for (i, &b) in out.iter().enumerate() {
            let from = i + 0x300;
            let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
            assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
        }
        // All there: one read.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
        assert!(out.iter().all(|&b| b == 0x5a));
        // Nothing there.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
        assert!(out.iter().all(|&b| b == 0));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Views the runtime keeps in its books alone (`ARDEN_SOFT_VIEWS`) are
/// placeholders to the host: their bytes are read from their pages,
/// beside memory read as before and memory that is not there (zeros),
/// and they count as committed.
#[test]
fn views_in_the_books_alone_are_read_from_their_pages() {
    use crate::watch::test_books::{IN_BOOKS, books};
    use crate::memcalls::sys::*;
    const K: usize = 64 << 10;
    books();
    let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
    // SAFETY: a reservation of ours, of which the first block is
    // committed and written; the second and the fourth are views in the
    // books, the third is not there.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(0x11, K);
        let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
        IN_BOOKS.lock().unwrap().extend(views);
        let expected = |from: usize| match from / K {
            0 => 0x11,
            1 => 0x22,
            3 => 0x33,
            _ => 0,
        };
        // All there, from inside a page into the view in the books.
        let mut out = vec![0xeeu8; 2 * K - 0x300];
        assert!(super::read_into(at.add(0x300), &mut out));
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
        // Over the block that is not there: no whole read; the copy has
        // zeros there and the bytes around it, the views' from the pages.
        let mut out = vec![0xeeu8; 4 * K];
        assert!(!super::read_into(at, &mut out));
        let mut out = vec![0xeeu8; 4 * K - 54];
        super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
        for (i, &b) in out.iter().enumerate() {
            assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
        }
        let mut out = vec![0xeeu8; 4 * K];
        assert_eq!(super::read_there(at, &mut out), 3 * K);
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
        // Committed, as far as the title goes; the hole is not.
        assert!(crate::texture::committed(at, 2 * K));
        assert!(crate::texture::committed(at.add(K + 5), K - 5));
        assert!(!crate::texture::committed(at, 3 * K));
        assert!(crate::texture::committed(at.add(3 * K), K));
        IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Zeros for a title destination that went meanwhile are no fault.
#[test]
fn zeros_where_nothing_is_are_lost() {
    use crate::memcalls::sys::*;
    // SAFETY: a reservation of ours, its first page committed.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(7, 4096);
        super::zero(at, 4096);
        assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
        super::zero(at.add(4096), 4096);
        VirtualFree(at.cast(), 0, MEM_RELEASE);
    }
}

#[test]
fn sparse_copies_preserve_islands_and_observe_remaps() {
    use crate::memcalls::sys::*;
    const N: usize = 5 << 16;
    // SAFETY: we reserve a private region, commit selected pages inside it,
    // and only directly access the pages while they are writable.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        let mut expected = vec![0; N];
        for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
            let at = base.add(offset);
            assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
            at.write_bytes(value, 4096);
            expected[offset..offset + 4096].fill(value);
        }
        for remap in [false, true] {
            if remap {
                let mut old = 0;
                assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                expected[..4096].fill(0);
                let at = base.add(1 << 16);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(0xc7, 4096);
                expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
            }
            let mut out = vec![0xee; N];
            super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
            assert_eq!(out[27..N - 27], expected[27..N - 27]);
            assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
        }
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

use super::*;

#[test]
fn reset_error_preserves_the_operation_and_hresult() {
    use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
    use windows::core::Error;
    let oom = reset_error("allocator", &Error::from_hresult(E_OUTOFMEMORY));
    assert!(oom.starts_with("a host command allocator did not reset"));
    assert!(oom.contains("0x8007000E"));
    let invalid = Error::from_hresult(E_INVALIDARG);
    assert_eq!(reset_error("list", &invalid), format!("a host command list did not reset ({invalid})"));
}

#[test]
#[ignore = "requires a D3D12 adapter with DXGI memory budgets"]
fn reset_error_reports_live_memory_budgets() {
    let device = host().expect("D3D12 adapter");
    // SAFETY: the adapter belongs to the live device.
    let desc = unsafe { device.adapter.as_ref().expect("DXGI adapter").GetDesc1() }.unwrap();
    let n = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
    eprintln!("D3D12 adapter: {}", String::from_utf16_lossy(&desc.Description[..n]));
    let error = windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY);
    let report = reset_error("list", &error);
    eprintln!("{report}");
    for field in ["available RAM ", "available commit ", "DXGI usage/budget: local ", "non-local "] {
        assert!(report.contains(field), "{report}");
    }
}

#[test]
fn warp_adapter_accepts_only_software() {
    // This probes DXGI without creating a D3D12 device or running a title.
    // SAFETY: plain DXGI adapter queries.
    let raw = unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
        else {
            return;
        };
        factory.EnumWarpAdapter::<IDXGIAdapter>()
    };
    let Ok(raw) = raw else { return };
    // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
    // IDXGIAdapter1; `raw` owns that interface.
    let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
    eprintln!(
        "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
        desc.VendorId, desc.Flags
    );
    assert_eq!(
        warp_adapter().is_ok(),
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
    );
}

/// Write-combined callers never get write-back chunks, while write-back
/// callers prefer write-back chunks and reuse write-combined fallback ones.
#[test]
fn spare_pool_separates_streaming_and_reuses_wb_fallbacks() {
    let mut spare: Spare<(u32, bool)> = Spare::new();
    assert!(spare.give((1, false), 4096, 65536).is_none());
    assert!(spare.give((2, true), 4096, 65536).is_none());
    // Write-combined request skips the newer write-back entry.
    assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), Some((1, false)));
    // Write-combined request never receives the remaining write-back entry.
    assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), None);
    // Write-back request prefers write-back when both exist.
    assert!(spare.give((3, false), 4096, 65536).is_none());
    assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((2, true)));
    // After a fallback, write-back still reuses the kept write-combined chunk.
    assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((3, false)));
}
