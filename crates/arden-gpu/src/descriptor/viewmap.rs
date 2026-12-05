//! Views made once for the whole process, by what they show, and copied
//! after that (`ARDEN_VIEW_MAP=1`; off by default, flipped by `ARDEN_AB`
//! while the title runs). Step D of the parent fork's `LISTS-NEXT.md`.
//!
//! Why: making a view goes through the driver's encoding (0.13 to 0.31 us a
//! view on the drive, Ryzen 7 7800X3D, Radeon RX 7900 XTX, arena-bind's
//! census of 2026-12-04, one driver call in 64 timed); copying one from a
//! heap the shaders do not see costs about 0.04 us. The census counted
//! 15,400 views made a frame on the list threads (tables, root SRV tables,
//! light homes: 4.2 ms) and 52,800 a frame by the pass over the heaps'
//! records (6.8 ms), mostly the same views again: the title writes the
//! same texture's view into its ring of slots draw after draw and frame
//! after frame. vkd3d-proton keeps such a map for the same reason
//! (`libs/vkd3d/resource.c`, `vkd3d_view_map`). Our narrower shares found
//! almost nothing (a recording's views kept across threads, 531 taken up of
//! 547,860): the key here is the view's content, whoever made it.
//!
//! What holds a view good: a view is the resource and its description, and
//! nothing else; the map holds a reference to the resource for as long as
//! the view is in it, so its address is never another resource's meanwhile.
//! A constant buffer view is an address and a size, with no resource. Views
//! no one asked for in [`KEEP_FRAMES`] frames go at a shard's next sweep
//! (once in [`SWEEP_EVERY`] frames, when something is added), which lets go
//! of their resources. A view whose description this module cannot read
//! whole (an unknown dimension) is made in place, as before.
//!
//! A view is copied while its shard's lock is held for reading, and a slot
//! is given to another view only under the same lock held for writing: no
//! copy reads a slot that is being made again.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{AddressHash, host};

/// Shards of the map, each with its lock and its run of slots.
const SHARDS: usize = 64;
/// Slots a shard has (a view of 32 to 64 bytes each, in memory only the
/// processor reads).
const PER_SHARD: u32 = 2048;
/// Frames a view no one asked for stays.
const KEEP_FRAMES: u64 = 4;
/// Frames between a shard's sweeps.
const SWEEP_EVERY: u64 = 8;

/// `ARDEN_VIEW_MAP=1`: see the module.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if ON_HERE.get() {
        return true;
    }
    crate::asked_for!("ARDEN_VIEW_MAP")
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`on`].
    pub(crate) static ON_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A view by what it shows: the resource (its address; 0: none) and the
/// words of its kind and description.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    resource: usize,
    words: [u32; 12],
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.resource);
        for &w in &self.words {
            state.write_u32(w);
        }
    }
}

struct Entry {
    slot: u32,
    /// The frame it was last asked for in.
    last: AtomicU64,
    /// Its resource, held so that no other takes its address.
    _held: Option<ID3D12Resource>,
}

#[derive(Default)]
struct Shard {
    map: HashMap<Key, Entry, BuildHasherDefault<AddressHash>>,
    free: Vec<u32>,
    /// Slots of the shard's run given out so far.
    used: u32,
    swept: u64,
}

struct Map {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    shards: Vec<RwLock<Shard>>,
}

// SAFETY: descriptor heaps are free-threaded; the shards' state is behind
// their locks.
unsafe impl Send for Map {}
// SAFETY: as above.
unsafe impl Sync for Map {}

impl Map {
    fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + slot as usize * self.step }
    }
}

fn map() -> Option<&'static Map> {
    static MAP: OnceLock<Option<Map>> = OnceLock::new();
    MAP.get_or_init(|| {
        let host = host()?;
        // SAFETY: plain heap creation (not shader visible: copied from).
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: SHARDS as u32 * PER_SHARD,
                ..Default::default()
            })
        }
        .inspect_err(|e| tracing::warn!(error = %e, "no heap for the map of views: views are made each time"))
        .ok()?;
        // SAFETY: a live heap, plain queries.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        Some(Map { _heap: heap, start, step, shards: (0..SHARDS).map(|_| RwLock::new(Shard::default())).collect() })
    })
    .as_ref()
}

/// What happened to a view asked of the map, for the census
/// (`crate::copystat`): copied, made and kept, made in place (no key, or
/// its shard full).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Way {
    Copied,
    Made,
    InPlace,
}

#[cfg(feature = "diagnostics")]
fn count(way: Way) {
    crate::copystat::add(
        match way {
            Way::Copied => crate::copystat::C::ViewMapCopied,
            Way::Made => crate::copystat::C::ViewMapMade,
            Way::InPlace => crate::copystat::C::ViewMapInPlace,
        },
        1,
    );
}

#[cfg(not(feature = "diagnostics"))]
fn count(_: Way) {}

/// The view `key` at `at`: copied from the map, or made by `make` into a
/// slot of the map and copied from there, or made by `make` at `at`.
fn through(
    key: Option<Key>,
    held: Option<&ID3D12Resource>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
) -> Way {
    let (Some(key), Some(map), Some(host)) = (key, map(), host()) else {
        make(at);
        return Way::InPlace;
    };
    let copy = |from: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: a slot of the map's heap (not shader visible), made, and
        // a slot of ours to write.
        unsafe { host.device.CopyDescriptorsSimple(1, at, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    };
    let hash = {
        let mut h = AddressHash::default();
        key.hash(&mut h);
        h.finish()
    };
    let shard = &map.shards[(hash >> 32) as usize % SHARDS];
    let frame = crate::frame::current();
    {
        let shard = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = shard.map.get(&key) {
            if entry.last.load(Ordering::Relaxed) != frame {
                entry.last.store(frame, Ordering::Relaxed);
            }
            copy(map.at(entry.slot));
            return Way::Copied;
        }
    }
    let mut shard = shard.write().unwrap_or_else(|e| e.into_inner());
    // (Made by another thread meanwhile.)
    if let Some(entry) = shard.map.get(&key) {
        entry.last.store(frame, Ordering::Relaxed);
        copy(map.at(entry.slot));
        return Way::Copied;
    }
    let Shard { map: views, free, used, swept } = &mut *shard;
    if frame >= *swept + SWEEP_EVERY {
        *swept = frame;
        views.retain(|_, entry| {
            let keep = entry.last.load(Ordering::Relaxed) + KEEP_FRAMES >= frame;
            if !keep {
                free.push(entry.slot);
            }
            keep
        });
    }
    let first = (hash >> 32) as usize % SHARDS * PER_SHARD as usize;
    let slot = free.pop().or_else(|| {
        (*used < PER_SHARD).then(|| {
            *used += 1;
            first as u32 + *used - 1
        })
    });
    let Some(slot) = slot else {
        drop(shard);
        make(at);
        return Way::InPlace;
    };
    make(map.at(slot));
    views.insert(key, Entry { slot, last: AtomicU64::new(frame), _held: held.cloned() });
    copy(map.at(slot));
    Way::Made
}

fn split(n: u64) -> [u32; 2] {
    [n as u32, (n >> 32) as u32]
}

/// The key of a shader resource view of `resource` described by `desc`
/// (`None`: the resource's own view); `None` for a dimension not read here.
fn srv_key(resource: Option<&ID3D12Resource>, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<Key> {
    let resource = resource.map_or(0, |r| windows::core::Interface::as_raw(r) as usize);
    let Some(d) = desc else {
        return Some(Key { resource, words: [0x101, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
    };
    // SAFETY: the union's member that the dimension names.
    let u: [u32; 8] = unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                let [lo, hi] = split(b.FirstElement);
                [lo, hi, b.NumElements, b.StructureByteStride, b.Flags.0 as u32, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let t = d.Anonymous.Texture1D;
                [t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits(), 0, 0, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [t.MostDetailedMip, t.MipLevels, t.FirstArraySlice, t.ArraySize, t.ResourceMinLODClamp.to_bits(), 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                [t.MostDetailedMip, t.MipLevels, t.PlaneSlice, t.ResourceMinLODClamp.to_bits(), 0, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [
                    t.MostDetailedMip,
                    t.MipLevels,
                    t.FirstArraySlice,
                    t.ArraySize,
                    t.PlaneSlice,
                    t.ResourceMinLODClamp.to_bits(),
                    0,
                    0,
                ]
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS => [0; 8],
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                [t.FirstArraySlice, t.ArraySize, 0, 0, 0, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                [t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits(), 0, 0, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = d.Anonymous.TextureCube;
                [t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits(), 0, 0, 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = d.Anonymous.TextureCubeArray;
                [t.MostDetailedMip, t.MipLevels, t.First2DArrayFace, t.NumCubes, t.ResourceMinLODClamp.to_bits(), 0, 0, 0]
            }
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE => {
                let [lo, hi] = split(d.Anonymous.RaytracingAccelerationStructure.Location);
                [lo, hi, 0, 0, 0, 0, 0, 0]
            }
            _ => return None,
        }
    };
    let mut words = [0x1, d.Format.0 as u32, d.ViewDimension.0 as u32, d.Shader4ComponentMapping, 0, 0, 0, 0, 0, 0, 0, 0];
    words[4..].copy_from_slice(&u);
    Some(Key { resource, words })
}

/// As [`srv_key`], of an unordered access view with no counter.
fn uav_key(resource: Option<&ID3D12Resource>, desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> Option<Key> {
    let resource = resource.map_or(0, |r| windows::core::Interface::as_raw(r) as usize);
    let Some(d) = desc else {
        return Some(Key { resource, words: [0x102, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
    };
    // SAFETY: the union's member that the dimension names.
    let u: [u32; 8] = unsafe {
        match d.ViewDimension {
            D3D12_UAV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                let [lo, hi] = split(b.FirstElement);
                let [clo, chi] = split(b.CounterOffsetInBytes);
                [lo, hi, b.NumElements, b.StructureByteStride, clo, chi, b.Flags.0 as u32, 0]
            }
            D3D12_UAV_DIMENSION_TEXTURE1D => [d.Anonymous.Texture1D.MipSlice, 0, 0, 0, 0, 0, 0, 0],
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [t.MipSlice, t.FirstArraySlice, t.ArraySize, 0, 0, 0, 0, 0]
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                [t.MipSlice, t.PlaneSlice, 0, 0, 0, 0, 0, 0]
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [t.MipSlice, t.FirstArraySlice, t.ArraySize, t.PlaneSlice, 0, 0, 0, 0]
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                [t.MipSlice, t.FirstWSlice, t.WSize, 0, 0, 0, 0, 0]
            }
            _ => return None,
        }
    };
    let mut words = [0x2, d.Format.0 as u32, d.ViewDimension.0 as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    words[4..].copy_from_slice(&u);
    Some(Key { resource, words })
}

/// `CreateShaderResourceView(resource, desc, at)`, through the map when it
/// is on.
pub(crate) fn srv(resource: Option<&ID3D12Resource>, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let make = |to: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: as the caller's: a live resource (or none), a description
        // of it, and a slot of ours.
        unsafe { host.device.CreateShaderResourceView(resource, desc.map(std::ptr::from_ref), to) }
    };
    if !on() {
        return make(at);
    }
    count(through(srv_key(resource, desc), resource, at, make));
}

/// `CreateUnorderedAccessView(resource, None, desc, at)` (no counter), through
/// the map when it is on.
pub(crate) fn uav(resource: Option<&ID3D12Resource>, desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let make = |to: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: as the caller's: a live resource (or none), a description
        // of it, and a slot of ours.
        unsafe { host.device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, desc.map(std::ptr::from_ref), to) }
    };
    if !on() {
        return make(at);
    }
    count(through(uav_key(resource, desc), resource, at, make));
}

/// `CreateConstantBufferView(desc, at)`, through the map when it is on (an
/// address and a size: no resource to hold).
pub(crate) fn cbv(desc: &D3D12_CONSTANT_BUFFER_VIEW_DESC, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let make = |to: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: as the caller's: a range of a live buffer, and a slot of ours.
        unsafe { host.device.CreateConstantBufferView(Some(desc), to) }
    };
    if !on() {
        return make(at);
    }
    let [lo, hi] = split(desc.BufferLocation);
    let key = Key { resource: 0, words: [0x3, lo, hi, desc.SizeInBytes, 0, 0, 0, 0, 0, 0, 0, 0] };
    count(through(Some(key), None, at, make));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two descriptions that differ only in a field of their dimension's
    /// member have other keys; the same description the same key; and the
    /// resource is part of it.
    #[test]
    fn a_view_is_keyed_by_all_it_shows() {
        let tex = |mip: u32, plane: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: 3, PlaneSlice: plane, ResourceMinLODClamp: 0.0 },
            },
        };
        let a = srv_key(None, Some(&tex(0, 0))).expect("a 2D texture's view is read");
        assert!(a == srv_key(None, Some(&tex(0, 0))).expect("again"));
        assert!(a != srv_key(None, Some(&tex(1, 0))).expect("another first level"));
        assert!(a != srv_key(None, Some(&tex(0, 1))).expect("another plane"));
        assert!(a != srv_key(None, None).expect("the resource's own view"));
        let mut odd = tex(0, 0);
        odd.ViewDimension = D3D12_SRV_DIMENSION(99);
        assert!(srv_key(None, Some(&odd)).is_none(), "a dimension not read here is made in place");
        let buffer = |first: u64| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: first,
                    NumElements: 4,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        assert!(uav_key(None, Some(&buffer(1 << 33))) != uav_key(None, Some(&buffer(0))), "the high word of the first element counts");
    }

    /// On WARP: a view through the map reads what the view made in place
    /// reads (the bytes of the slot are the same), the second time copied,
    /// and a view of another range made anew.
    #[test]
    fn a_view_through_the_map_is_the_view_made_in_place() {
        let Some(host) = host() else { return };
        ON_HERE.set(true);
        // SAFETY: plain creation of a small buffer and a heap.
        let (buffer, heap): (ID3D12Resource, ID3D12DescriptorHeap) = unsafe {
            let mut buffer = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 4096,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .expect("a buffer");
            let heap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    ..Default::default()
                })
                .expect("a heap");
            (buffer.expect("made"), heap)
        };
        // SAFETY: plain queries of live objects.
        let (start, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            )
        };
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step };
        let raw = |first: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: 16, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // SAFETY: a slot of a live heap the processor reads; `step` bytes.
        let bytes = |i: usize| unsafe { std::slice::from_raw_parts(at(i).ptr as *const u8, step).to_vec() };
        let first = 8;
        // SAFETY: a live buffer, a description of it, a slot of ours.
        unsafe { host.device.CreateShaderResourceView(&buffer, Some(&raw(first)), at(0)) };
        assert_eq!(through(srv_key(Some(&buffer), Some(&raw(first))), Some(&buffer), at(1), |to| unsafe {
            // SAFETY: as above.
            host.device.CreateShaderResourceView(&buffer, Some(&raw(first)), to)
        }), Way::Made);
        srv(Some(&buffer), Some(&raw(first)), at(2));
        assert_eq!(bytes(1), bytes(0), "made through the map");
        assert_eq!(bytes(2), bytes(0), "copied from the map");
        srv(Some(&buffer), Some(&raw(first + 4)), at(3));
        assert_ne!(bytes(3), bytes(0), "another range is another view");
        ON_HERE.set(false);
    }
}
