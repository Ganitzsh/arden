//! One copy of title memory for the windows over it (`ARDEN_WINDOW_ARENA=1`).
//!
//! A window outside buffers (`crate::shadow`) was a buffer of its own, and
//! windows overlap: a cell's window reaches 2 MiB into the next cell, whose
//! window holds the same bytes again. In a scripted walk through town
//! 837-888 windows held 5.1-5.5 GB for 3.75-3.9 GB of title memory (measured
//! by the union of their ranges), on a PC whose memory ran out.
//!
//! Here a window is a reserved buffer whose 64 KiB tiles are tiles of a pool
//! shared by every window: the tile of a title address is the same whichever
//! window shows it, so each byte is held once. The pool's heaps are in the
//! PC's memory, write-back, and each is mapped for the CPU through a
//! buffer placed over all of it: the CPU fills a tile there, the card reads
//! it through any window's reserved buffer (tried on an RTX 3080 Ti, tiled
//! resources tier 4: tiles mapped out of order read back right; where the
//! card refuses a reserved buffer, the window gets a buffer of its own).
//! A window keeps its own start, length and GPU address, so whatever the
//! card is given of it is as before; only the CPU's side is no longer one
//! run of memory: [`Tiles::runs`] cuts a range of it where tiles end.
//!
//! shortcut: windows shaders are declared to write stay as before (a buffer
//! of their own), and so do windows with a side in the card's memory; a
//! window made before shaders were first declared to write its memory keeps
//! its tiles (`crate::shadow` counts those).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// The size of a tile, and the line windows in the pool start on.
pub(crate) const TILE: u64 = 64 << 10;
/// Tiles of a heap of the pool: 32 MiB.
/// Tiles of 64 KiB per heap of the pool (`ARDEN_WINDOW_ARENA_MB`, 2 to 64
/// MiB, default 8). At 32 MiB a drive held 4.7 GB of heaps for 4.1 GB of
/// tiles (148 heaps, 8 given back): a heap goes back only when every tile
/// is free, and a few long-lived tiles kept most heaps. Smaller heaps empty
/// out sooner.
fn heap_tiles() -> u32 {
    static TILES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TILES.get_or_init(|| {
        let mb = std::env::var("ARDEN_WINDOW_ARENA_MB").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(8).clamp(2, 64);
        mb * 16
    })
}

/// Whether windows outside buffers share one copy (`ARDEN_WINDOW_ARENA=1`;
/// off by default).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("ARDEN_WINDOW_ARENA").is_some_and(|v| v == "1");
        if on {
            tracing::info!("windows outside buffers share one copy of title memory, in 64 KiB tiles (ARDEN_WINDOW_ARENA=1)");
        }
        on
    })
}

/// A heap of the pool: the heap, the buffer over it the CPU maps, where
/// that is mapped, and its free tiles.
struct Heap {
    heap: ID3D12Heap,
    _cpu: ID3D12Resource,
    data: usize,
    free: Vec<u32>,
}

/// Where a title tile is held: heap, tile in it, windows that show it.
#[derive(Clone, Copy)]
struct Held {
    heap: u32,
    tile: u32,
    windows: u32,
}

#[derive(Default)]
struct Pool {
    /// `None`: a heap given back ([`Pool::give_back`]); its place is taken
    /// by the next heap made.
    heaps: Vec<Option<Heap>>,
    /// By title tile (address / [`TILE`]).
    held: HashMap<u64, Held>,
}

// SAFETY: D3D12 objects are free-threaded; `data` is an address of a
// persistent mapping.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Since the start: windows made in the pool, refused (no room, no
/// mapping), title tiles held now, tiles shared when a window was made
/// (held already), tiles new, heaps made, windows let go, heaps given back.
pub(crate) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The CPU's side of a window in the pool: where each of its tiles is
/// mapped. Dropping it gives the tiles back: drop it only once the card is
/// done with the window ([`crate::host::retire`]).
pub(crate) struct Tiles {
    /// The window's first title tile.
    first: u64,
    /// Per tile of the window: its address in the CPU's mapping.
    at: Box<[usize]>,
}

impl Tiles {
    /// The CPU's address of offset `offset` of the window; good up to the
    /// end of its tile.
    pub(crate) fn at(&self, offset: usize) -> *mut u8 {
        (self.at[offset / TILE as usize] + offset % TILE as usize) as *mut u8
    }

    /// `[from, to)` of the window as runs of the CPU's mapping: (offset,
    /// address, bytes), tiles that lie one after the other in a heap taken
    /// as one run.
    pub(crate) fn runs(&self, from: usize, to: usize) -> Vec<(usize, *mut u8, usize)> {
        let mut out: Vec<(usize, *mut u8, usize)> = Vec::new();
        let mut at = from;
        while at < to {
            let end = ((at / TILE as usize + 1) * TILE as usize).min(to);
            let here = self.at(at);
            match out.last_mut() {
                Some((_, last, n)) if (*last as usize) + *n == here as usize => *n += end - at,
                _ => out.push((at, here, end - at)),
            }
            at = end;
        }
        out
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = pool.as_mut() else {
            return;
        };
        for i in 0..self.at.len() as u64 {
            let key = self.first + i;
            let Some(held) = pool.held.get_mut(&key) else {
                continue;
            };
            held.windows -= 1;
            if held.windows == 0 {
                let Held { heap, tile, .. } = *held;
                pool.held.remove(&key);
                pool.free_tile(heap, tile);
            }
        }
        STATS[6].fetch_add(1, Ordering::Relaxed);
    }
}

impl Pool {
    /// Tile `tile` of heap `heap` is held by no window: free. A heap with
    /// every tile free goes back to the system (unless it is the only one
    /// left): the pool grew to 3.8 GB in the world's first minutes and kept
    /// it while windows were let go (2026-11-30), on a PC short of memory.
    /// (Only from [`Tiles`]' drop, which comes once the card is done with
    /// the window: nothing reads the heap any more.)
    fn free_tile(&mut self, heap: u32, tile: u32) {
        STATS[2].fetch_sub(1, Ordering::Relaxed);
        let alive = self.heaps.iter().filter(|h| h.is_some()).count();
        let Some(h) = self.heaps[heap as usize].as_mut() else {
            return;
        };
        h.free.push(tile);
        if h.free.len() == heap_tiles() as usize && alive > 1 {
            self.heaps[heap as usize] = None;
            STATS[7].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The heap to take a new tile from: the one with the fewest free tiles
    /// (others empty out and go back), or a new one.
    fn heap_for_tile(&mut self, device: &ID3D12Device) -> Option<usize> {
        let found = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.as_ref().filter(|h| !h.free.is_empty()).map(|h| (h.free.len(), i)))
            .min()
            .map(|(_, i)| i);
        if found.is_some() {
            return found;
        }
        let made = new_heap(device)?;
        match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                Some(i)
            }
            None => {
                self.heaps.push(Some(made));
                Some(self.heaps.len() - 1)
            }
        }
    }
}

fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

/// A new heap for the pool, mapped for the CPU.
fn new_heap(device: &ID3D12Device) -> Option<Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: u64::from(heap_tiles()) * TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            // Write-back, as the buffers of windows outside the pool are
            // (`Host::shared_buffer`): the CPU reads tiles too (the sends of
            // `crate::host::send` and the compares of `crate::shadow`), and
            // write-combined memory is not cached for reads: 44.9 MB a frame
            // took 16.4 ms to send out of it in town (2.7 GB/s).
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    // SAFETY: plain creation; out pointers are ours.
    unsafe {
        let mut heap: Option<ID3D12Heap> = None;
        if let Err(e) = device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut heap) {
            tracing::warn!(error = %e, "no heap for the windows' shared copy: windows get buffers of their own");
            return None;
        }
        let heap = heap?;
        let whole = buffer_desc(desc.SizeInBytes);
        let mut cpu: Option<ID3D12Resource> = None;
        if let Err(e) = device.CreatePlacedResource(&heap, 0, &raw const whole, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut cpu) {
            tracing::warn!(error = %e, "no buffer over a heap of the windows' shared copy");
            return None;
        }
        let cpu = cpu?;
        let mut data = std::ptr::null_mut();
        if let Err(e) = cpu.Map(0, None, Some(&raw mut data)) {
            tracing::warn!(error = %e, "a heap of the windows' shared copy does not map");
            return None;
        }
        crate::host::name(&cpu, || "windows' shared copy of title memory".to_owned());
        STATS[5].fetch_add(1, Ordering::Relaxed);
        Some(Heap {
            heap,
            _cpu: cpu,
            data: data as usize,
            // Taken from the end: low tiles first.
            free: (0..heap_tiles()).rev().collect(),
        })
    }
}

/// A window `[start, start + len)` in the pool: a reserved buffer of its
/// length over the pool's tiles of its title memory, given its tiles on the
/// host's queue (before any submission that reads it), and where the CPU
/// fills each. `None` if `start` is not on a tile's line or the pool has no
/// room: the window then gets a buffer of its own.
///
/// Tiles new to the pool hold whatever the heap held: a new window's copy
/// starts with every page uncopied (`crate::shadow`), so its first refresh
/// fills what it reads; a tile it shares holds the other window's bytes,
/// which are title bytes too.
pub(crate) fn window(start: u64, len: u64) -> Option<(ID3D12Resource, Tiles)> {
    if !start.is_multiple_of(TILE) || len == 0 {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let tiles = len.div_ceil(TILE);
    let first = start / TILE;
    // The reserved buffer first: if the card refuses, nothing is taken.
    let desc = buffer_desc(tiles * TILE);
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateReservedResource(&raw const desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer) } {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        tracing::warn!(error = %e, start = format_args!("{start:#x}"), len, "no reserved buffer for a window: it gets a buffer of its own");
        return None;
    }
    let buffer = buffer?;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = pool.get_or_insert_with(Pool::default);
    // Each tile: held already, or a free tile (a new heap if none).
    let mut placed: Vec<(u32, u32)> = Vec::with_capacity(tiles as usize);
    for i in 0..tiles {
        let key = first + i;
        if let Some(held) = pool.held.get_mut(&key) {
            held.windows += 1;
            placed.push((held.heap, held.tile));
            STATS[3].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let heap = match pool.heap_for_tile(device) {
            Some(heap) => heap,
            None => {
                {
                    // Give back what this window took, and refuse it.
                    for j in 0..placed.len() as u64 {
                        let key = first + j;
                        if let Some(held) = pool.held.get_mut(&key) {
                            held.windows -= 1;
                            if held.windows == 0 {
                                let Held { heap, tile, .. } = *held;
                                pool.held.remove(&key);
                                pool.free_tile(heap, tile);
                            }
                        }
                    }
                    STATS[1].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
        };
        let tile = pool.heaps[heap].as_mut()?.free.pop()?;
        pool.held.insert(key, Held { heap: heap as u32, tile, windows: 1 });
        placed.push((heap as u32, tile));
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    // The mappings: runs of tiles that follow each other in one heap, one
    // call per heap with a range per run.
    let mut i = 0usize;
    while i < placed.len() {
        let heap = placed[i].0;
        let mut coords = Vec::new();
        let mut sizes = Vec::new();
        let mut starts = Vec::new();
        let mut counts = Vec::new();
        let mut j = i;
        while j < placed.len() && placed[j].0 == heap {
            let run_start = j;
            while j + 1 < placed.len() && placed[j + 1].0 == heap && placed[j + 1].1 == placed[j].1 + 1 {
                j += 1;
            }
            let n = (j - run_start + 1) as u32;
            coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                X: run_start as u32,
                ..Default::default()
            });
            sizes.push(D3D12_TILE_REGION_SIZE {
                NumTiles: n,
                ..Default::default()
            });
            starts.push(placed[run_start].1);
            counts.push(n);
            j += 1;
        }
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; starts.len()];
        // SAFETY: a live reserved buffer and a live heap of the pool; as many
        // regions as ranges, each region's tiles one range's, in arrays that
        // live through the call.
        unsafe {
            host.queue().UpdateTileMappings(
                &buffer,
                coords.len() as u32,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                &pool.heaps[heap as usize].as_ref()?.heap,
                starts.len() as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        i = j;
    }
    crate::host::tiles_mapped_on(host.queue());
    let at: Box<[usize]> = placed
        .iter()
        .map(|&(heap, tile)| pool.heaps[heap as usize].as_ref().map_or(0, |h| h.data) + tile as usize * TILE as usize)
        .collect();
    STATS[0].fetch_add(1, Ordering::Relaxed);
    Some((buffer, Tiles { first, at }))
}

/// For the memory line: the pool's heaps, the bytes of title memory held
/// in it, and what its windows would have held each on its own is counted
/// by `crate::shadow`.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() -> String {
    let heaps = POOL.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |p| p.heaps.iter().filter(|h| h.is_some()).count());
    let [made, refused, held, shared, new, _, gone, back] = STATS.each_ref().map(|s| s.load(Ordering::Relaxed));
    format!(
        "windows' shared copy (ARDEN_WINDOW_ARENA=1): {heaps} heaps of {} MiB ({} MB), {} MB of title memory held; since the start {made} windows made in it, {refused} refused, {gone} let go, {back} heaps given back; tiles {shared} shared and {new} new when windows were made",
        heap_tiles() / 16,
        heaps * heap_tiles() as usize / 16,
        (held * TILE) >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::{TILE, Tiles};

    /// Runs end where tiles end, and tiles that follow each other in the
    /// mapping are one run.
    #[test]
    fn runs_cut_where_tiles_end() {
        let t = TILE as usize;
        // Tiles 0 and 1 follow each other at 0x10_0000; tile 2 is elsewhere.
        let tiles = Tiles { first: 1 << 40, at: vec![0x10_0000, 0x10_0000 + t, 0x80_0000].into_boxed_slice() };
        let runs: Vec<(usize, usize, usize)> = tiles.runs(100, 2 * t + 50).into_iter().map(|(o, a, n)| (o, a as usize, n)).collect();
        assert_eq!(runs, vec![(100, 0x10_0000 + 100, 2 * t - 100), (2 * t, 0x80_0000, 50)]);
        assert_eq!(tiles.at(t + 7) as usize, 0x10_0000 + t + 7);
        assert!(tiles.runs(5, 5).is_empty());
    }
}
