//! Step 0 of the parent fork's `ARCHITECTURE-NEXT.md`: whether this card can hold
//! the title's GPU-visible memory as one arena (a reserved buffer whose 64 KiB
//! tiles are mapped into heaps of the card's own memory on demand, as Xenia's
//! shared memory and shadPS4's buffer arenas do), and what mapping tiles costs
//! at the rate a frame would ask for it. A probe only: nothing of the layer
//! uses an arena yet (`crate::arena` is the windows' tile pool, `ARDEN_WINDOW_ARENA`, in
//! the PC's memory).
//!
//! `cargo test --release -p arden-gpu --lib arena_probe -- --ignored --nocapture`

#[cfg(all(test, windows))]
pub(crate) mod tests {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    const TILE: u64 = 64 << 10;

    /// The card with the most memory of its own (`crate::arena_memory`'s card
    /// test uses it too).
    pub(crate) fn card() -> Option<ID3D12Device> {
        // SAFETY: plain DXGI queries and device creation.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let mut best: Option<(usize, IDXGIAdapter1)> = None;
            let mut i = 0;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let desc = adapter.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 && best.as_ref().is_none_or(|(m, _)| desc.DedicatedVideoMemory > *m) {
                    best = Some((desc.DedicatedVideoMemory, adapter));
                }
            }
            let (_, adapter) = best?;
            eprintln!("card: {}", String::from_utf16_lossy(&adapter.GetDesc1().ok()?.Description).trim_end_matches('\0'));
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    fn reserved(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer description.
        unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)? };
        Ok(r.unwrap())
    }

    #[test]
    #[ignore = "needs a card"]
    fn arena_probe_says_what_the_card_allows() {
        let Some(device) = card() else { return };
        // SAFETY: feature queries into sized structures.
        unsafe {
            let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
            device
                .CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, (&raw mut va).cast(), size_of_val(&va) as u32)
                .unwrap();
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut o).cast(), size_of_val(&o) as u32).unwrap();
            eprintln!(
                "GPU VA bits: per resource {}, per process {}; tiled resources tier {}, resource heap tier {}, resource binding tier {}",
                va.MaxGPUVirtualAddressBitsPerResource,
                va.MaxGPUVirtualAddressBitsPerProcess,
                o.TiledResourcesTier.0,
                o.ResourceHeapTier.0,
                o.ResourceBindingTier.0
            );
        }
        // The largest reserved buffer, by powers of two from 4 GiB.
        let mut largest = 0u64;
        for bits in 32..=44u32 {
            let bytes = 1u64 << bits;
            match reserved(&device, bytes) {
                Ok(_) => largest = bytes,
                Err(e) => {
                    eprintln!("reserved buffer of 2^{bits} bytes refused: {e}");
                    break;
                }
            }
        }
        eprintln!("largest reserved buffer: {} GiB", largest >> 30);
        assert!(largest >= 1 << 32, "not even 4 GiB");

        // Tile mapping at a frame's rate: 1,000 tiles scattered over 16 GiB of
        // an arena, into one 256 MiB heap on the card.
        let arena = reserved(&device, 1 << 34).unwrap();
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 256 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creations and queue calls on objects of this test.
        unsafe {
            device.CreateHeap(&heap_desc, &mut heap).unwrap();
            let heap = heap.unwrap();
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let mut value = 0u64;
            let mut wait = |queue: &ID3D12CommandQueue| {
                value += 1;
                queue.Signal(&fence, value).unwrap();
                fence.SetEventOnCompletion(value, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            };
            let tiles_in_arena = (1u64 << 34) / TILE;
            let tiles_in_heap = (256u64 << 20) / TILE;
            // A fixed scatter: every 257th tile of the arena, wrapping.
            let scattered: Vec<u32> = (0..1000u64).map(|k| ((k * 16_411) % tiles_in_arena) as u32).collect();
            let contiguous: Vec<u32> = (0..1000u32).map(|k| 200_000 + k).collect();
            for (label, calls, picks) in [
                ("scattered, one call of 1,000 regions", 1usize, &scattered),
                ("scattered, 32 calls of about 32", 32, &scattered),
                ("scattered again, one call (page tables made)", 1, &scattered),
                ("contiguous, one call of 1,000 regions", 1, &contiguous),
                ("contiguous again, one call", 1, &contiguous),
            ] {
                let per = picks.len().div_ceil(calls);
                let started = std::time::Instant::now();
                for chunk in picks.chunks(per) {
                    let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                        chunk.iter().map(|&t| D3D12_TILED_RESOURCE_COORDINATE { X: t, Y: 0, Z: 0, Subresource: 0 }).collect();
                    let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() }; chunk.len()];
                    let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; chunk.len()];
                    let starts: Vec<u32> = chunk.iter().enumerate().map(|(i, _)| (i as u64 % tiles_in_heap) as u32).collect();
                    let counts = vec![1u32; chunk.len()];
                    queue.UpdateTileMappings(
                        &arena,
                        chunk.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        &heap,
                        chunk.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                let called = started.elapsed();
                wait(&queue);
                eprintln!(
                    "map 1,000 tiles, {label}: {:.3} ms in the calls, {:.3} ms until the queue had done them",
                    called.as_secs_f64() * 1e3,
                    started.elapsed().as_secs_f64() * 1e3
                );
                // Unmapped again (NULL ranges), timed the same way.
                let started = std::time::Instant::now();
                for chunk in picks.chunks(per) {
                    let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                        chunk.iter().map(|&t| D3D12_TILED_RESOURCE_COORDINATE { X: t, Y: 0, Z: 0, Subresource: 0 }).collect();
                    let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() }; chunk.len()];
                    let flags = [D3D12_TILE_RANGE_FLAG_NULL; 1];
                    let counts = [chunk.len() as u32; 1];
                    queue.UpdateTileMappings(
                        &arena,
                        chunk.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        None,
                        1,
                        Some(flags.as_ptr()),
                        None,
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                wait(&queue);
                eprintln!("unmap them, {label}: {:.3} ms until done", started.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
}
