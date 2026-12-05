//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::host::Trim;

/// Direct dispatches of the program the pack tags `count_dispatches`, the groups they named,
/// and indirect dispatches whose group count is not known here.
static DEFRAG_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DEFRAG_GROUPS: AtomicU64 = AtomicU64::new(0);
static DEFRAG_INDIRECT: AtomicU64 = AtomicU64::new(0);


pub(crate) fn defrag_counts() -> (u64, u64, u64) {
    (
        DEFRAG_DISPATCHES.load(Ordering::Relaxed),
        DEFRAG_GROUPS.load(Ordering::Relaxed),
        DEFRAG_INDIRECT.load(Ordering::Relaxed),
    )
}

fn note_defrag(p: &HostPipeline, groups: Option<u64>) {
    let Some(stage) = p.stages.first() else {
        return;
    };
    if !stage.shader.has_tag("count_dispatches") {
        return;
    }
    if let Some(groups) = groups {
        DEFRAG_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        DEFRAG_GROUPS.fetch_add(groups, Ordering::Relaxed);
    } else {
        DEFRAG_INDIRECT.fetch_add(1, Ordering::Relaxed);
    }
}

use arden_shader::emit::{USER_VIEW_ADDRESS, UserData};
use arden_shader::resource::RootIndexedView;
use arden_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, RootViewBinding};

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    /// `ARDEN_TABLES_LIGHT_SAME`: the slots the table had for this
    /// program when it was made afresh for a constant buffer that its
    /// records read now (the program's used entries, those of the records
    /// among them); 0: not such a table, or one a draw may not read at
    /// another table's place ([`TablePlan::lightened`]).
    whole: u32,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                whole: 0,
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TablePlan {
    /// With light tables: `all` are the program's used resources, of which
    /// the plan holds those still read through tables. A table that lost
    /// a constant buffer to the records was made afresh for every draw
    /// before, over the slots from its first to the last the program
    /// names: over those a draw may read another table of the same views
    /// ([`State::same_table`]). Not a table with an entry of unordered
    /// access (written: each draw's own), nor one the host picks views
    /// from by a root constant.
    pub(crate) fn lightened(mut self, all: &[UsedResource]) -> Self {
        for group in &mut self.groups {
            let of_table = || all.iter().filter(|u| u.root == RootType::Table && u.slot == group.slot);
            let lost = !group.has_cbv && of_table().any(|u| u.kind == ResourceType::Cbv);
            let whole = of_table().map(|u| u.table_offset_dwords / 8 + 1).max().unwrap_or(0);
            if lost && !group.has_uav && group.indexed.is_empty() && whole <= 64 {
                group.whole = whole;
            }
        }
        self
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[cfg(any(windows, test))]
fn rectangle_vertex_bounds(v: VertexView, count: u32, first: u32) -> Option<(u64, u64, u32)> {
    let stride = u64::from(v.stride);
    let offset = u64::from(first).checked_mul(stride)?;
    let from = v.address.checked_add(offset)?;
    let end = (u64::from(first) + u64::from(count)).checked_mul(stride)?;
    let src_bytes = u64::from(count / 3).checked_mul(3)?.checked_mul(stride)?;
    from.checked_add(src_bytes)?;
    if v.address == 0 || stride == 0 || end > u64::from(v.size) {
        return None;
    }
    let dst_bytes = u32::try_from(u64::from(count / 3).checked_mul(6)?.checked_mul(stride)?).ok()?;
    Some((from, src_bytes, dst_bytes))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While a stage's tables are walked: whether small placed buffer views
    /// of them are read from copies on the card ([`crate::host::card_copy`]).
    static CARD_TABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// Entries of tables not made afresh that the list of this epoch
    /// ([`HostList::epoch`]) brought up to date, and whether that read the
    /// tested depth target ([`table_same`]).
    /// The views of tables not made afresh that the list of this epoch
    /// ([`HostList::epoch`]) made readable, by their records, as what they
    /// were read and with which depth target only tested; and whether that
    /// read the tested depth target ([`ready_views`]). Of the list the
    /// thread went by last, and with `ARDEN_READY_LISTS=1` of the few
    /// before it ([`ready_lists`]).
    static READY_VIEWS: std::cell::RefCell<ReadyMemos> = std::cell::RefCell::new(ReadyMemos::default());
    static SAME_ENTRIES: std::cell::RefCell<(u64, Vec<(SameEntry, bool)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

/// A table entry as [`SAME_ENTRIES`] knows it: its handle, the heap, read as
/// what, the record, the depth target the draw only tests.
type SameEntry = (u64, usize, ResourceType, [u64; 4], usize);

/// Whether [`State::bring_bake_sources`] synchronously uploads the exact
/// textures referenced by a decoration bake draw (`ARDEN_BAKE_SOURCES=0`: off).
fn bake_sources_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_BAKE_SOURCES").is_none_or(|v| v != "0"))
}

/// Resolves the synchronous full-heap texture pass budget before decoration
/// bakes: when `ARDEN_BAKE_SOURCES` is enabled (the default) and
/// `ARDEN_BAKE_TEXTURES_MS` is not explicitly set, return `0` so decoration
/// bakes upload only their own referenced sources instead of stalling for up
/// to 1,500 ms uploading thousands of unrelated world textures synchronously.
fn resolve_bake_ms(explicit: Option<u64>, sources_on: bool) -> u64 {
    match explicit {
        Some(ms) => ms,
        None if sources_on => 0,
        None => 1500,
    }
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`ARDEN_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds the full-heap pass may take just before a draw of the title's
/// decoration bake (`ARDEN_BAKE_TEXTURES_MS`, default 0 when
/// `ARDEN_BAKE_SOURCES=1`, else 1500).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let parse = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            parse("ARDEN_EARLY_TEXTURES_MS").unwrap_or(12),
            resolve_bake_ms(parse("ARDEN_BAKE_TEXTURES_MS"), bake_sources_on()),
        )
    })
}

/// Whether the flights in the air are settled before a bake reads title
/// memory on the CPU (`ARDEN_BAKE_SETTLE=0`: no).
///
/// 2026-11-28: skin with colour noise like TV static at night.
fn bake_settle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_BAKE_SETTLE").is_none_or(|v| v != "0"))
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`ARDEN_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`ARDEN_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The counts [`State::bring_bake_sources`] keeps, since the start: bake
/// draws; sources found; of them, already what title memory holds; slots
/// that showed another view; textures without a host copy yet; host
/// written textures published; sources whose memory is not mapped; host
/// copies that held other bytes; uploads that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (ARDEN_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `ARDEN_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// Whether `shader` is a program of the title's texture bake: the title pack's tags `bake_pixel`
/// (pixel programs that draw into a corner of large targets and name no texture in a table) and
/// `bake_geometry` (the geometry stages every bake permutation shares, which catch pixel
/// programs the pack does not name).
fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    shader.has_tag("bake_pixel") || shader.has_tag("bake_geometry")
}

/// Whether a draw with the title pipeline `pipeline` bound gets the pass of
/// its own ahead of a bake ([`State::early_textures`]) by its programs:
/// written-down lists (`crate::list::thin`) translate such draws at the
/// title's call. The bakes [`State::is_bake_draw`] finds by their targets
/// alone are not known at the bind.
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    early_budgets().1 > 0 && crate::pipeline::shaders_any(pipeline, bake_shader)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `ARDEN_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`ARDEN_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `ARDEN_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `ARDEN_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
///
/// `ARDEN_INDIRECT_BATCH=3`: as 2, but neither the title's waits nor its
/// draws end the batch: an execution whose record lies in a range shaders
/// were declared to write since the pass ([`HostList::batch_written`])
/// opens a new one. After a shader that stores by address (it may write
/// anywhere) the batch ends as with 2.
pub(crate) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ARDEN_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 1,
    })
}

/// Whether a full wait (a title barrier on buffers, a pipeline sync or
/// barrier group, the wait before a clamp or a batch of clamps) is left out
/// when nothing that writes was recorded in the list since the last one
/// (`ARDEN_QUIET_WAITS=1`; off by default).
///
/// Every barrier group and clamp pass is a wait for every earlier shader
/// write, where the card drains its work. The title waits after each of its compute
/// passes, often two or three times in a row with nothing between, and a
/// batch opened after a title wait waits again. What writes: dispatches,
/// draws whose shaders store to buffers or textures, copies, clears and
/// resolves. Draws that only write render targets and depth are not
/// waited for by these (their textures move state at use). The clamps
/// write only their scratch buffers, which move state before the draws
/// read them, and the budget, by atomics; the ambient light brings its own
/// waits. The first wait in each host list is always kept.
pub(crate) fn quiet_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_QUIET_WAITS").is_some_and(|v| v == "1"))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`ARDEN_INDIRECT_BATCH=2`).
    wrote: bool,
    /// A shader since that stores by address (`ARDEN_INDIRECT_BATCH=3`).
    anywhere: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// `OMSetSampleMaskX`'s mask when it leaves samples out (`None`: all).
    sample_mask: Option<u64>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Whether `targets` have already been transitioned to `RENDER_TARGET`
    /// since the last `set_targets`, `synced`, or `reset`.
    targets_synced: bool,
    /// Last host state transitioned for `depth` (0 when invalidated).
    last_depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// Whether the title has supplied a topology to restore after internal work.
    topology_set: bool,
    host_targets: Option<BoundTargets>,
    /// Smallest effective `(width, height)` across the bound render target and
    /// depth views (`None` when none is bound), for clamping host scissors.
    target_bounds: Option<(i32, i32)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    /// Scissor rectangles last sent to the host list.
    host_scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Nothing that writes through shaders, copies or clears was recorded
    /// in this host list since its last full wait ([`quiet_waits`]).
    quiet: bool,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// The host list (its address) and its epoch the tracking above is valid
    /// for. Another list, or the same list once its `HostList::reset` gave it
    /// a new epoch, has none of what the tracking says bound: a change here
    /// clears it, so a pipeline whose root signature a previous recording
    /// bound does not skip `Set*RootSignature` on a list without one.
    host_list: (usize, u64),
    /// The host list's [`HostList::rests`] when this state last bound: a
    /// rest pipeline since replaced the pipeline and graphics root
    /// signature it bound (`crate::mesh_rest`).
    host_rests: u64,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Snapshots of promoted constant buffers in this list (`ARDEN_CBV_ROOT`):
    /// (address, bytes, bytes read) → GPU address. Taken at submission, so one
    /// per range serves every draw of the list, as a fresh table does, while
    /// nothing changes in the list (`promoted_epoch`).
    promoted_snapshots: std::collections::HashMap<(usize, usize, usize), u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list's [`HostList::epoch`] that `promoted_snapshots` were found at.
    promoted_epoch: u64,
    /// `ARDEN_TABLES_LIGHT`: the record sets this list wrote for its draws,
    /// what it knows of the views in them, and its homes ([`crate::light`]):
    /// dynamic slots among `dynamic`, each showing a whole host buffer.
    light: crate::light::Records,
    /// `ARDEN_TABLES_LIGHT_SAME`: the list's recording, and in it the
    /// tables whose views it brought up to date, by their reader and
    /// contents ([`State::same_table`]): the table, its title heap, the
    /// epoch its views were made readable at, and whether that read the
    /// tested depth target.
    same_tables: (u64, std::collections::HashMap<u64, (u64, usize, u64, bool), std::hash::BuildHasherDefault<crate::host::AddressHash>>),
    /// Tables read at another table's place ([`State::same_table`]; tests).
    #[cfg(test)]
    pub(crate) tables_again: u32,
    /// Tables `ARDEN_ARENA_TABLES` did not look at again (tests).
    #[cfg(test)]
    pub(crate) tables_memo_skipped: u32,
    /// `ARDEN_BIND_CENSUS=1`: what the list's last bind bound ([`State::bind_census`]).
    #[cfg(feature = "diagnostics")]
    bind_print: Option<BindPrint>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// What the buffer views of its fresh tables show, held by the list, and
    /// the runs of its tables made so, nulled before they are given back
    /// (`crate::descriptor::host::Held`, `ARDEN_LIST_HOLDS`).
    held: crate::descriptor::host::Held,
    nulled: crate::descriptor::host::Runs,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Tables another list made this frame that this one uses as they are
    /// ([`SharedTables`]): title heap, host heap id, first dynamic slot; let
    /// go when the dynamic slots are given back.
    shared: Vec<(usize, u64, u32)>,
    /// Root views the list bound at a 256-aligned address (root SRVs, CBVs
    /// not copied to scratch): (address, SRV) → list epoch, count of buffer
    /// changes, GPU address, bytes. The same view again before either
    /// moves finds the same copy and asks the refresh the list already
    /// holds, so it is bound without looking (`ARDEN_ROOT_SAME`).
    root_views: std::collections::HashMap<(u64, u64), (u64, u64, u64, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The tails of host copies the list's root SRV tables asked to be
    /// brought up to date: host copy → list epoch, lowest address asked.
    /// A tail runs to the copy's end, so a later ask from at or above that
    /// address is already covered and one below it needs only the bytes up
    /// to it. Forgotten when the epoch moves (it moves at every title
    /// write the list records, and at more). The copies are held by
    /// `root_srv_slots`, so a key is not another copy's.
    root_tails: std::collections::HashMap<usize, (u64, u64)>,
    /// `ARDEN_ROOT_WINDOWS`: the host copies root SRVs were found in, kept
    /// from list to list within a frame while no title buffer came or went
    /// (the first field: `crate::shadow::changes()`, the frame): first and
    /// end title address, the copy. (Not longer: a window let go would be
    /// held here.)
    root_windows: ((u64, u64), Vec<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>),
    /// This stage's root SRVs so bound ([`State::root_window_binds`]): root
    /// slot, the byte offset the shader adds, the heap slot showing all of the
    /// copy's buffer.
    root_window_binds: Vec<(u8, u32, u64)>,
    /// `ARDEN_READY_KEPT`: the [`crate::memory::Ready`] a draw of this list
    /// last got from [`crate::memory::ready`], with the recording, the host
    /// heap and [`crate::memory::generation`] (read before it) it is good for
    /// ([`State::memory_ready`]). Part of the parked root-by-address path
    /// (arenaroots3, 12-03: 22.3 fps against 23.7 with the arena switches off;
    /// `arden_shader::emit::arena_roots_all`'s note).
    kept_ready: std::cell::Cell<Option<((u64, u64, u64), crate::memory::Ready)>>,
    /// As `root_tails`, for those copies, which it holds.
    root_window_tails: std::collections::HashMap<usize, (u64, u64, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// See [`State::rebinds`].
    rebinds: [u64; 2],
    /// Calls to `SetGraphicsRootSignature` / `SetComputeRootSignature` on the host list (tests).
    #[cfg(test)]
    pub(crate) root_binds: [u64; 2],
    /// `ARDEN_BARRIER_STATS`: the title's waits and dispatches in this list.
    pub(crate) bar: crate::barstat::Track,
    /// `ARDEN_TABLE_REWRITES=1`: the tables this recording's draws read, to be compared with the
    /// title's records at submission and landing (`crate::arena_tables`).
    rewrites: crate::arena_tables::Seen,
    /// `ARDEN_ARENA_TABLES`: the tables read in place this list brought up to date, while its
    /// recording, ready epoch and frame are these: (table, reader, group, tested depth target) →
    /// (and windows taken over since the start, `crate::shadow::taken_over_since`) →
    /// the records its program names, and whether it read the tested depth target
    /// ([`crate::arena_tables`]).
    table_memo: ((u64, u64, u64, u64), TableMemo),
    /// `ARDEN_PORT_ROOTS`, `ARDEN_PORT_LIGHT`: renderer port 1's
    /// whole-region buffers the host list holds ([`State::port_whole`]),
    /// while its recording and `crate::port::gone_count` are these.
    port_roots: ((u64, u64), Vec<std::sync::Arc<crate::port::Whole>>),
}

/// [`State::table_memo`]'s map.
type TableMemo = std::collections::HashMap<(u64, usize, usize, usize), (u64, bool), std::hash::BuildHasherDefault<crate::host::AddressHash>>;

/// The most tables [`State::table_memo`] holds before it begins again.
const TABLE_MEMO_MOST: usize = 4096;

impl Drop for State {
    fn drop(&mut self) {
        SharedTables::let_go_all(&mut self.shared, &mut self.dynamic);
        self.give_back_slots(true);
        if keep_room() {
            self.give_room();
        }
    }
}

/// `ARDEN_KEEP_ROOM=1` (off unless set; `ARDEN_AB` can flip it while the
/// title runs): a recording's tables do not begin empty every time. A title
/// list's state goes with its submission (`crate::list::detach`) and the list
/// begins its next recording with a new one, which grew its tables from
/// nothing again (a list's own reset keeps their room, trimmed: [`Trim`]).
/// With it the state that goes leaves its tables emptied for the next state
/// that begins ([`STATE_ROOMS`]): the tables made afresh, the root views'
/// slots and snapshots, the runs of dynamic slots. Nothing is done
/// differently with them: the same entries, in memory asked for once.
///
/// From MTrv0's fork d72a1ed5a, whose profile of the eight
/// translating threads (2026-12-01, 329 s moving, a sample every 10 ms) had
/// 13.5 % of their working time in the allocator, nearly all of it growing
/// such collections from nothing; with this and the same for a list's steps
/// (which this fork's host lists keep over their reset already,
/// `crate::host`'s `Deferred::clear`), about 1.1 ms a frame less on their
/// RX 9070 XT. Their numbers; not measured here.
///
/// Flipped off, the rooms kept stay where they are, unused, at most
/// [`STATE_ROOMS_KEPT`] of them.
fn keep_room() -> bool {
    crate::asked_for!("ARDEN_KEEP_ROOM")
}

/// What a recording's state leaves for the next one ([`keep_room`]): its
/// tables, empty.
#[derive(Default)]
struct StateRoom {
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    promoted_snapshots: std::collections::HashMap<(usize, usize, usize), u64, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    root_views: std::collections::HashMap<(u64, u64), (u64, u64, u64, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    dynamic: Vec<(usize, u64, u32, u32)>,
}

impl StateRoom {
    /// Whether it has no room at all (not worth keeping).
    fn is_none(&self) -> bool {
        self.fresh_tables.capacity() == 0
            && self.promoted_snapshots.capacity() == 0
            && self.root_srv_slots.capacity() == 0
            && self.root_uav_slots.capacity() == 0
            && self.root_views.capacity() == 0
            && self.dynamic.capacity() == 0
    }
}

/// The rooms waiting for a state ([`keep_room`]).
static STATE_ROOMS: std::sync::Mutex<Vec<StateRoom>> = std::sync::Mutex::new(Vec::new());

/// The most rooms kept, and the most entries a kept table has room for (a
/// recording that needed more leaves this much).
const STATE_ROOMS_KEPT: usize = 128;
const STATE_ROOM_MOST: usize = 4096;

impl State {
    /// The state goes: its tables, emptied, are left for the next
    /// recording ([`keep_room`]). Its dynamic slots were given back.
    fn give_room(&mut self) {
        let mut room = StateRoom {
            fresh_tables: std::mem::take(&mut self.fresh_tables),
            promoted_snapshots: std::mem::take(&mut self.promoted_snapshots),
            root_srv_slots: std::mem::take(&mut self.root_srv_slots),
            root_uav_slots: std::mem::take(&mut self.root_uav_slots),
            root_views: std::mem::take(&mut self.root_views),
            dynamic: std::mem::take(&mut self.dynamic),
        };
        room.fresh_tables.clear();
        room.promoted_snapshots.clear();
        room.root_srv_slots.clear();
        room.root_uav_slots.clear();
        room.root_views.clear();
        room.dynamic.clear();
        room.fresh_tables.shrink_to(STATE_ROOM_MOST);
        room.promoted_snapshots.shrink_to(STATE_ROOM_MOST);
        room.root_srv_slots.shrink_to(STATE_ROOM_MOST);
        room.root_uav_slots.shrink_to(STATE_ROOM_MOST);
        room.root_views.shrink_to(STATE_ROOM_MOST);
        room.dynamic.shrink_to(STATE_ROOM_MOST);
        if room.is_none() {
            return;
        }
        let mut rooms = STATE_ROOMS.lock().unwrap_or_else(|e| e.into_inner());
        if rooms.len() < STATE_ROOMS_KEPT {
            rooms.push(room);
        }
    }

    /// A recording begins with this state: if it is a new one (its tables
    /// have no room), a room left by another is its own from here on.
    fn take_room(&mut self) {
        if self.fresh_tables.capacity() != 0 || self.dynamic.capacity() != 0 {
            return;
        }
        let Some(room) = STATE_ROOMS.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
            return;
        };
        // (Each of the others takes the room only if it has none of its own.)
        self.fresh_tables = room.fresh_tables;
        self.dynamic = room.dynamic;
        if self.promoted_snapshots.capacity() == 0 {
            self.promoted_snapshots = room.promoted_snapshots;
        }
        if self.root_srv_slots.capacity() == 0 {
            self.root_srv_slots = room.root_srv_slots;
        }
        if self.root_uav_slots.capacity() == 0 {
            self.root_uav_slots = room.root_uav_slots;
        }
        if self.root_views.capacity() == 0 {
            self.root_views = room.root_views;
        }
    }
}

#[cfg(test)]
mod keep_room_tests {
    use super::{FreshTable, STATE_ROOM_MOST, State, StateRoom};

    /// What a state that goes leaves is empty and has its memory; a new
    /// state that begins takes it; one with room of its own takes none; a
    /// huge recording leaves no more than the most kept. (The switch is off
    /// in the other tests: they leave the rooms alone.)
    #[test]
    fn a_gone_states_room_is_empty_and_goes_to_the_next_state() {
        let mut first = State::default();
        for i in 0..3 * STATE_ROOM_MOST as u64 {
            first.fresh_tables.insert((i, 1, i), FreshTable { first: 0, epoch: 0, ready: Vec::new() });
        }
        first.root_views.insert((1, 2), (3, 4, 5, 6));
        first.give_room();
        assert!(first.fresh_tables.is_empty() && first.fresh_tables.capacity() == 0 && first.root_views.capacity() == 0);
        let mut busy = State::default();
        busy.fresh_tables.insert((1, 1, 1), FreshTable { first: 0, epoch: 0, ready: Vec::new() });
        busy.take_room();
        assert_eq!(busy.fresh_tables.len(), 1);
        let mut next = State::default();
        next.take_room();
        assert!(next.fresh_tables.is_empty() && next.root_views.is_empty());
        let room = next.fresh_tables.capacity();
        assert!((STATE_ROOM_MOST..3 * STATE_ROOM_MOST).contains(&room), "{room}");
        assert!(next.root_views.capacity() >= 1);
        // A state that recorded nothing leaves nothing.
        let mut none = State::default();
        none.give_room();
        assert!(StateRoom::default().is_none());
        let mut after = State::default();
        after.take_room();
        assert_eq!(after.fresh_tables.capacity(), 0);
    }
}

impl State {
    /// Gives back only dynamic slots once this detached list's host fence
    /// has completed. Leave backing state to the original cleanup point.
    pub(crate) fn release_landed_slots(&mut self) {
        self.rewrites.landed();
        if !self.tables_gone {
            self.release_dynamic_slots();
        }
    }

    /// Gives back the dynamic slots the list holds (`retire_resources` as
    /// for `crate::descriptor::release_dynamic_batch`), with what its tables
    /// held: as before if it holds nothing, else nulled first and on a thread
    /// of their own (`ARDEN_LIST_HOLDS`, `crate::descriptor::host::let_go`;
    /// `dynamic` is empty then). Whatever the switch is now: what a table
    /// was made with is what it is given back with.
    fn give_back_slots(&mut self, retire_resources: bool) {
        if self.nulled.is_empty() && self.held.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic, retire_resources);
            return;
        }
        crate::descriptor::host::let_go(
            std::mem::take(&mut self.nulled),
            std::mem::take(&mut self.dynamic),
            std::mem::take(&mut self.held),
            retire_resources,
        );
    }

    fn release_dynamic_slots(&mut self) {
        // One `SHADER_HEAPS` read and one heap lock per (heap, id), not per range: most
        // ranges are one slot, and the per-range locks cost several ms a frame.
        self.give_back_slots(true);
        self.dynamic.clear();
        self.light.slots_gone();
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self, retire_resources: bool) {
        self.rewrites.landed();
        if self.tables_gone && self.dynamic.is_empty() && self.shared.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        // The tables shared with other lists that none uses any more go
        // back with this list's own, in one batch: let go one by one, each
        // took the shared tables' lock and then the slot allocator's, on
        // the thread that lands flights (a third of its landing, profile of
        // 2026-11-30 on a street of 9,500 draws, Ryzen 7 7800X3D), which
        // the title waits for once a frame.
        SharedTables::let_go_all(&mut self.shared, &mut self.dynamic);
        self.give_back_slots(retire_resources);
        self.dynamic.trim();
        self.light.slots_gone();
        self.fresh_tables.trim();
        self.promoted_snapshots.clear();
        self.recording = 0;
        self.root_srv_slots.trim();
        self.root_uav_slots.clear();
        self.root_views.trim();
        self.root_tails.clear();
        self.root_window_tails.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`ARDEN_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the opening lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ARDEN_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`ARDEN_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ARDEN_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `ARDEN_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("ARDEN_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether draws under the console's sample mask use the pixel shader that discards the
/// pixels it leaves out (`ARDEN_SAMPLE_MASK=0`: not).
fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_SAMPLE_MASK").is_none_or(|v| v != "0"))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed).saturating_sub(DROPPED_TAKEN.load(Ordering::Relaxed))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    let all = DROPPED.load(Ordering::Relaxed);
    all.saturating_sub(DROPPED_TAKEN.swap(all, Ordering::Relaxed))
}

/// Draws, mesh dispatches and dispatches dropped since the start.
pub(crate) fn dropped_all() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `ARDEN_VIEW_EXTENT=0` it counts the views that were
/// read stale. With growing windows (`crate::shadow::grow`) the pass then
/// makes the slot again; what is counted is what it found before that.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
// The counters below are kept with growing windows only (diagnostics, for
// the memory line "heap slots elsewhere").
/// Of [`HEAP_VIEWS_ELSEWHERE`], the ones whose slot made again still showed
/// another copy: `make` and `buffer_copy` look the copy up differently.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_STILL_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// The heap pass's slots that showed another copy, by (kind of the copy
/// shown) * 5 + (kind of the copy found), `crate::shadow::copy_kind`.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_WHY: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];
/// Of them, the views that begin outside their buffer.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// Slots made again on the longer window that show nothing since.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_MADE_AGAIN_NULL: AtomicU64 = AtomicU64::new(0);
/// The distinct slots that showed another copy.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_SLOTS: std::sync::Mutex<std::collections::BTreeSet<u32>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());
/// Slots looked at, and passes, since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_LOOKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`ARDEN_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
struct HeapRanges<T> {
    /// Index into `dense` per slot (`u32::MAX` = empty).
    index: Vec<u32>,
    /// Tightly packed `(slot, (T, from, to))` for active slots only.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

/// Descriptor-derived references belong to the heap that produced them.
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    last_spans: usize,
}

impl BufferSweep {
    /// How often the pass's memory of the slots it looked at holds each host
    /// copy (by the copy's address): for `crate::shadow::windows_line`.
    pub(crate) fn holds(&self) -> std::collections::HashMap<usize, usize> {
        let mut holds = std::collections::HashMap::new();
        for (_, (copy, _, _)) in &self.ranges.dense {
            *holds.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert(0) += 1;
        }
        holds
    }
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        if slot >= self.index.len() {
            return;
        }
        let idx = self.index[slot];
        if idx == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let idx = idx as usize;
        self.dense.swap_remove(idx);
        if let Some((moved_slot, _)) = self.dense.get(idx) {
            self.index[*moved_slot as usize] = idx as u32;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot_idx = slot as usize;
        let Some(range) = range else {
            self.remove(slot_idx);
            return;
        };
        if slot_idx >= self.index.len() {
            self.index.resize(slot_idx + 1, u32::MAX);
        }
        let idx = self.index[slot_idx];
        if idx == u32::MAX {
            self.index[slot_idx] = self.dense.len() as u32;
            self.dense.push((slot, range));
        } else {
            self.dense[idx as usize].1 = range;
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut slot = part as usize;
        let step = parts as usize;
        while slot < self.index.len() {
            self.remove(slot);
            slot += step;
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&idx| idx == u32::MAX)
    }

    /// The slots whose kept copy `f` picks.
    fn slots_where(&self, f: impl Fn(&T) -> bool) -> Vec<u32> {
        let mut slots: Vec<u32> = self.dense.iter().filter(|(_, (copy, ..))| f(copy)).map(|&(slot, _)| slot).collect();
        // (`dense` is in no order once a slot was removed.)
        slots.sort_unstable();
        slots
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The slots whose kept copy is a window taken over are found, and
    /// those forgotten for this pass's part are not.
    #[test]
    fn the_slots_on_a_window_taken_over_are_found() {
        let mut ranges = HeapRanges::default();
        ranges.set(2, Some((false, 0, 1)));
        ranges.set(5, Some((true, 0, 1)));
        ranges.set(9, Some((true, 4, 8)));
        ranges.set(12, None);
        assert_eq!(ranges.slots_where(|&taken| taken), [5, 9]);
        assert_eq!(ranges.slots_where(|&taken| !taken), [2]);
        // Part 1 of 4 is 1, 5, 9: the pass looks at those anyway.
        ranges.forget_part(1, 4);
        assert!(ranges.slots_where(|&taken| taken).is_empty());
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);
/// The last time an exhausted texture queue asked for idle reclamation.
static LAST_IDLE_RECLAIM: AtomicU64 = AtomicU64::new(0);
static IDLE_RECLAIM_REQUESTED: AtomicBool = AtomicBool::new(false);

fn idle_reclaim_due(now: u64, last: u64) -> bool {
    now.saturating_sub(last) >= 250
}

pub(crate) fn request_idle_reclaim() {
    let now = crate::host::now_ms();
    let last = LAST_IDLE_RECLAIM.load(Ordering::Relaxed);
    if idle_reclaim_due(now, last)
        && LAST_IDLE_RECLAIM
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        IDLE_RECLAIM_REQUESTED.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn take_idle_reclaim_request() -> bool {
    IDLE_RECLAIM_REQUESTED.swap(false, Ordering::Relaxed)
}

#[cfg(test)]
mod idle_reclaim_tests {
    use super::idle_reclaim_due;

    #[test]
    fn idle_reclaim_is_throttled_for_250_ms() {
        assert!(!idle_reclaim_due(249, 0));
        assert!(idle_reclaim_due(250, 0));
        assert!(idle_reclaim_due(500, 250));
        assert!(!idle_reclaim_due(200, 250));
    }
}

/// Textures a pass makes from their small levels for want of room at most
/// (`crate::resource::make_small`; 256 KiB each at most by default).
const SMALL_PER_PASS: u32 = 512;

/// With `ARDEN_TEX_PARK=1`: bytes of whole copies a pass lets be made for
/// want of room at most (in a card hole, else parked in the PC's memory);
/// past it the slot waits for the next pass, as a slot past
/// [`SMALL_PER_PASS`] did.
const PARK_PER_PASS: u64 = 512 << 20;

/// `ARDEN_TEX_PARK_CHECK=1` (off): slots made at once are looked at for a
/// copy no upload has filled yet (`crate::resource::PARK_CHECK`).
fn park_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("ARDEN_TEX_PARK_CHECK"))
}

/// Since the start: slots that waited a pass for [`PARK_PER_PASS`].
pub(crate) static PARK_PASS_FULL: AtomicU64 = AtomicU64::new(0);
/// Since the start: slots held back for want of card room (`Told::Held`, or
/// left due for the next pass). With `ARDEN_TEX_PARK=1`: none.
pub(crate) static SLOTS_HELD: AtomicU64 = AtomicU64::new(0);
/// Since the start, with `ARDEN_TEX_PARK=1`: slots made with no card room
/// whose texture could not be parked or was not found as one the park
/// weighs (a view of another kind, a placed view with no resource found,
/// one not parkable): made all the same, the texture pool placing the copy
/// where there is room (a card hole, else a parked block) or the card
/// taking it as before. Held, they were the flashing distant trees of runs
/// 153554 and 152833 (33,025 and 82,189 "card past 97 %").
pub(crate) static PARK_THROUGH: AtomicU64 = AtomicU64::new(0);

/// Bytes (whole console layouts) of textures made small that a pass with room
/// lets grow to their levels at most (`crate::resource::grow_small`).
const GROW_PER_PASS: u64 = 64 << 20;
/// [`GROW_PER_PASS`] with texture residency (`ARDEN_TEX_RESIDENCY=1`),
/// which keeps the room for them.
const GROW_PER_PASS_RESIDENCY: u64 = 256 << 20;
/// Free bytes of the texture pool kept when copies made small grow there with
/// the card short of room (`grow_small`).
const GROW_KEEP_FREE: u64 = 512 << 20;

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before. (Was
/// `[4, 12, 40, 120, 400]`: a texture the title streamed sharper levels into
/// after its upload stayed blurry until the next look, in a drive on an RTX
/// 5090 up to 176 frames, about 9 s; the median of those found changed was
/// 4 frames after the upload, the tenth slowest 16.)
const RECHECK_FRAMES: [u64; 8] = [2, 6, 12, 24, 48, 100, 200, 400];

/// Slots with no host texture at all admitted just over the 72% room line.
pub(crate) static HEAP_TEXTURES_FIRST_FULL: AtomicU64 = AtomicU64::new(0);

/// First uploads are bounded in one window so a whole frame of faces cannot
/// commit together. The room check charges the texture's actual bytes: a
/// 12 KiB face must not reserve 64 MiB and shut out the other faces before
/// either the window or the 80% ceiling is near.
fn first_upload_window_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ARDEN_TEXTURE_FIRST_UPLOAD_WINDOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5000)
            .max(1)
    })
}

fn first_upload_window_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("ARDEN_TEXTURE_FIRST_UPLOAD_WINDOW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
    })
}

static FIRST_UPLOAD_WINDOW: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));

/// First-upload window admission; a commit deferral stops the pass for retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowAdmission {
    Admitted,
    Full,
    CommitDeferred,
}

fn first_upload_reserve(bytes: u64, memory: Option<[u64; 4]>, has_commit: bool) -> WindowAdmission {
    let now = crate::host::now_ms() / first_upload_window_ms();
    let cap = first_upload_window_cap(memory);
    let mut window = FIRST_UPLOAD_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    first_upload_admission(&mut window, now, bytes, cap, has_commit)
}

/// Without an explicit `ARDEN_TEXTURE_FIRST_UPLOAD_WINDOW_MB`, the window
/// spends the real headroom under the hard guards, not a flat 128 MiB. Each
/// upload is still checked against `room_for_first_upload`, so the 72% line
/// and 80% ceiling remain the binding limits as the window drains.
fn first_upload_window_cap(memory: Option<[u64; 4]>) -> u64 {
    static EXPLICIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *EXPLICIT.get_or_init(|| std::env::var_os("ARDEN_TEXTURE_FIRST_UPLOAD_WINDOW_MB").is_some()) {
        first_upload_window_bytes()
    } else {
        crate::resource::first_upload_headroom(memory)
    }
}

/// The accounting in [`first_upload_reserve`], kept separate so a test can
/// prove that small faces do not use a 64 MiB room-check floor as their cost.
fn first_upload_admission(
    window: &mut (u64, u64),
    now: u64,
    bytes: u64,
    cap: u64,
    has_commit: bool,
) -> WindowAdmission {
    if window.0 != now {
        *window = (now, 0);
    }
    let Some(spent) = window.1.checked_add(bytes).filter(|&spent| spent <= cap) else {
        return WindowAdmission::Full;
    };
    if !has_commit {
        return WindowAdmission::CommitDeferred;
    }
    window.1 = spent;
    WindowAdmission::Admitted
}

#[cfg(test)]
mod first_upload_window_tests {
    use super::{WindowAdmission, first_upload_admission};

    fn first_upload_spend(window: &mut (u64, u64), now: u64, bytes: u64, cap: u64) -> bool {
        first_upload_admission(window, now, bytes, cap, true) == WindowAdmission::Admitted
    }

    #[test]
    fn first_upload_deferred_for_commit_preserves_the_exact_remaining_allowance() {
        let mut window = (7, 40);
        let admit = |w: &mut (u64, u64), bytes, commit| first_upload_admission(w, 7, bytes, 100, commit);
        assert_eq!(admit(&mut window, 60, false), WindowAdmission::CommitDeferred);
        assert_eq!(window, (7, 40));
        assert_eq!(admit(&mut window, 61, true), WindowAdmission::Full);
        assert_eq!(admit(&mut window, 60, true), WindowAdmission::Admitted);
        assert_eq!(window, (7, 100));
    }

    #[test]
    fn small_first_uploads_share_the_window_by_their_own_bytes() {
        let cap = 128 << 20;
        let mut window = (7, 0);
        assert!(first_upload_spend(&mut window, 7, 12 << 10, cap));
        assert!(first_upload_spend(&mut window, 7, 217 << 10, cap));
        let spent = (12 + 217) << 10;
        assert_eq!(window, (7, spent));
        assert!(first_upload_spend(&mut window, 7, 64 << 20, cap));
        let spent = spent + (64 << 20);
        assert_eq!(window.1, spent);
        assert!(!first_upload_spend(&mut window, 7, 64 << 20, cap));
        assert_eq!(window.1, spent, "a refused upload must not spend again");
        assert!(first_upload_spend(&mut window, 8, 64 << 20, cap));
    }

    #[test]
    fn a_ceiling_sized_window_admits_a_backlog() {
        let cap = 956 << 20;
        let mut window = (7, 0);
        let each = 217 << 10;
        for _ in 0..4000 {
            assert!(first_upload_spend(&mut window, 7, each, cap));
        }
        let spent = window.1;
        assert_eq!(spent, 4000 * each);
        assert!(!first_upload_spend(&mut window, 7, cap - spent + 1, cap));
    }

    #[test]
    fn a_refused_window_opener_starves_no_smaller_face() {
        let cap = 128 << 20;
        let mut window = (7, 0);
        // The window's first request is past the cap: refused, nothing spent.
        assert!(!first_upload_spend(&mut window, 7, 256 << 20, cap));
        assert_eq!(window, (7, 0));
        // The smaller faces of the same window still go.
        assert!(first_upload_spend(&mut window, 7, 12 << 10, cap));
        assert_eq!(window.1, 12 << 10);
    }

    #[test]
    fn placed_buffer_is_excluded_from_texture_check() {
        let mut buf = [0u32; 14];
        buf[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
        let mut tex2d = [0u32; 14];
        tex2d[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        assert_eq!(crate::resource::placed_bytes(&buf), None);
        assert_ne!(buf[0], tex2d[0]);
    }
}

/// The look count of a slot a look found changed with nothing told of it
/// ([`painted_every`]): looked at again every so many frames for good,
/// not by [`RECHECK_FRAMES`].
const PAINTED: u8 = u8::MAX;

/// How many frames apart a texture picked by index is looked at once a look
/// found it changed with nothing to tell of it (`ARDEN_PAINTED_EVERY=<frames>`;
/// 0 or unset: as before, by [`RECHECK_FRAMES`], and no more after the last).
///
/// Such a texture is one the title paints through another view of its pages
/// (all of 191 in a run on an RTX 3080 Ti had blocks shown elsewhere): six
/// slots, changed again and again 13 to 53 frames after their upload, the
/// next looks of the schedule after one at the next frame. Between looks it
/// was shown as it was up to 40 frames before (three seconds at 12 frames a
/// second), and after the fifth look found it as it was, until its slot was
/// written again. A look reads 48 KiB.
fn painted_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("ARDEN_PAINTED_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(120))
}

/// The memory (start addresses) of textures a look found painted, with
/// [`painted_every`]: one uploaded there again starts at that pace, under
/// whatever slot, and not by [`RECHECK_FRAMES`]. The mark is a slot's, and a
/// slot written again lost it: in a run on an RTX 3080 Ti such textures were
/// found changed for the first time 56 and 176 frames after their upload,
/// at the schedule's second and third looks, shown as they were before for
/// up to that long. At most [`PAINTED_AT_MOST`] addresses; memory used again
/// for another texture costs that one a look a frame.
static PAINTED_AT: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);

const PAINTED_AT_MOST: usize = 4096;

/// `at` holds a texture a look found painted ([`PAINTED_AT`]).
fn painted_at(at: u64) {
    let mut set = PAINTED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() >= PAINTED_AT_MOST {
        set.clear();
    }
    set.insert(at);
}

/// The wait and look count of an upload's first look: at [`painted_every`]'s
/// pace for memory found painted before ([`PAINTED_AT`]), else as given.
fn first_look(at: u64, wait: u64, looks: u8) -> (u64, u8) {
    if painted_every() > 0
        && PAINTED_AT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&at))
    {
        (painted_every(), PAINTED)
    } else {
        (wait, looks)
    }
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`ARDEN_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`ARDEN_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`ARDEN_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, the frames the oldest due one has waited, and those
/// uploaded whole that wait for a look again; then, for the benchmark
/// record, due slots not uploaded since their last write whose memory no
/// look found missing (late on the layer's side) and those a look found not
/// mapped (late on the title's), and the slots held back for card room.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// The pace frame (`crate::frame::current`) of the pass that stored
/// [`HEAP_TEXTURES_QUEUE`], plus one (0: no pass yet), while the benchmark
/// record is on: stored after it, with Release, so a reader that loads it
/// first (Acquire) sees, in each cell, that pass's census or a later one's.
/// Not one pass's census as a whole: passes run on several recording
/// threads at once and their stores can interleave, so a reader may see
/// cells of two censuses a moment apart (the late counts then need not add
/// up to the due one).
pub(crate) static HEAP_TEXTURES_CENSUS_PACE: AtomicU64 = AtomicU64::new(0);
/// Since the start, for the benchmark record (while it is on): the pass over
/// textures picked by index, nanoseconds from its entry to its end, and
/// passes that ran to their end (one returning early is in neither). Never
/// swapped.
pub(crate) static TEX_PASS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Microseconds the pass over textures picked by index spent, since the
/// last 5-second line, on: looks again at slots uploaded whole (a
/// fingerprint of 48 KiB), asking how much of a texture's memory is mapped,
/// asking whether a host copy holds what memory holds (a digest of all of
/// it), staging uploads (`readable`); the passes in all; making host copies
/// (`resource::host_resource`: creation, residency); and making the slots'
/// views (`mirror`, the placed texture's resource). In the first runs with
/// the line (2026-11-26 16:52) the first four were a third of the passes'
/// time. The pass stops at `ARDEN_TEXTURE_STAGE_MS` (16 in
/// the launcher), and in play it ran 18-20 ms a frame for about 20
/// textures: these say what took the time.
/// In nanoseconds: in microseconds each call lost what it took below the
/// next whole one, and a slot asks five or six such short questions.
pub(crate) static HEAP_TEXTURE_NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `f`'s result, its time added to [`HEAP_TEXTURE_NANOS`]' place `slot`.
fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_NANOS[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Nanoseconds of the pass over textures picked by index outside the parts
/// of [`HEAP_TEXTURE_NANOS`], since the last 5-second line (2026-11-26 in a
/// cutscene: 846 of 1,408 ms were none of those): telling the queue what
/// came of each slot (`TextureQueue`, its lock included); reading the slots'
/// records (the view a slot holds, what its host slot was made from);
/// fingerprints made after an upload or a look that found the host copy
/// the same (for the looks again, `RECHECK_FRAMES`); handing first uploads
/// to the copy queue ahead (`texture::ahead`: the staging buffer is made
/// here); slots shown after their upload, flipped, or made at once; asking
/// whether a staged texture's memory is all there (`texture::staged`); the
/// other checks of an upload (the device, the staging map, the commit
/// reserve); and the pass's work before its loop over the slots (not in
/// [`HEAP_TEXTURE_NANOS`]' place 4: what was due made due, the slots due
/// found and ordered, the flips and remade views of earlier uploads).
pub(crate) static HEAP_TEXTURE_REST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place `slot`.
fn rest<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_REST[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Slots the pass took up since the last 5-second line, and what came of
/// them: looked at again after an upload and found unchanged; memory not
/// mapped; no more of it mapped than at its upload in part; nothing to
/// bring up to date (a texture the host writes, no texture); held back for
/// want of room on the card; the host copy held those bytes; uploaded by
/// the copy queue ahead; uploaded in the pass's list; read through tables
/// (the draws upload it). Places: [`slot_outcome`].
pub(crate) static HEAP_TEXTURE_SLOTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Places of [`HEAP_TEXTURE_SLOTS`].
mod slot_outcome {
    pub(super) const TAKEN: usize = 0;
    pub(super) const UNCHANGED: usize = 1;
    pub(super) const AWAY: usize = 2;
    pub(super) const NO_MORE: usize = 3;
    pub(super) const NOTHING: usize = 4;
    pub(super) const HELD: usize = 5;
    pub(super) const SAME: usize = 6;
    pub(super) const AHEAD: usize = 7;
    pub(super) const LISTED: usize = 8;
    pub(super) const TABLED: usize = 9;
}

fn outcome(which: usize) {
    HEAP_TEXTURE_SLOTS[which].fetch_add(1, Ordering::Relaxed);
}

/// Whether the pass over textures picked by index tells the queue what came
/// of its slots a batch at a time ([`Tells`]), and takes what the queue
/// knows of a slot looked at again with the slots due
/// (`HostHeap::texture_slots_due_known`; `ARDEN_QUEUE_BATCH=0`: each told
/// and asked at its turn, a take of the queue's lock each, as before).
fn queue_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_QUEUE_BATCH").is_none_or(|v| v != "0"))
}

/// What the pass over textures picked by index found of its slots, told to
/// the queue [`Tells::BATCH`] slots at a time and when the pass ends
/// (`HostHeap::texture_slots_told`): a take of the queue's lock for a batch,
/// where each slot took it once or twice (90,000-250,000 slots in 5 s of a
/// cutscene, coolfox-20261126-233017, while the recording threads took it for
/// every record they made). A slot's entry is told of after a few more slots'
/// work, as it would be if the pass's thread had been held up for that long;
/// the queue drops what is told of a write that is not the one it holds
/// (`TextureQueue::same`), as before. With [`queue_batch`] off, each at once.
struct Tells<'a> {
    host: &'a crate::descriptor::host::HostHeap,
    told: Vec<(u32, u64, u64, crate::descriptor::host::Told)>,
    rechecks: Vec<crate::descriptor::host::TextureRecheck<'a>>,
}

impl Tells<'_> {
    /// Few slots' work (some microseconds each), so that a pass that takes
    /// the slots due meanwhile on another thread finds few of these told
    /// late.
    const BATCH: usize = 64;

    fn tell(&mut self, index: u32, write: u64, what: crate::descriptor::host::Told) {
        use crate::descriptor::host::Told;
        let host = self.host;
        if !queue_batch() {
            rest(0, || match what {
                Told::Done(again) => host.texture_slot_done(index, write, again),
                Told::Recheck(due, at, print, looks, uploaded) => {
                    host.texture_slot_recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(frame, most) => host.texture_slot_later(index, write, frame, most),
                Told::Held(due) => host.texture_slot_held(index, write, due),
            });
            return;
        }
        self.told.push((index, write, crate::frame::current(), what));
        if self.told.len() >= Self::BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if !self.told.is_empty() {
            let host = self.host;
            rest(0, || host.texture_slots_told(&mut self.told));
        }
        self.rechecks.clear();
    }
}

impl Drop for Tells<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Of [`HEAP_TEXTURE_REST`]' place 4 (slots shown after their upload,
/// flipped or made at once), since the last 5-second line: nanoseconds and
/// calls of slots made at once (`HostHeap::mirror` by the pass), of slots
/// shown after their upload (`texture_slot_show_after`), and of slots
/// flipped (`texture_slot_flip`, or made at once as they show an earlier
/// view of the same texture): [ns made, ns after, ns flipped, made, after,
/// flipped].
pub(crate) static HEAP_TEXTURE_SHOWN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place 4 and to
/// [`HEAP_TEXTURE_SHOWN`]' place `which`.
fn shown<T>(which: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let ns = started.elapsed().as_nanos() as u64;
    HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[which].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[3 + which].fetch_add(1, Ordering::Relaxed);
    out
}

/// Of the slots the pass found nothing to bring up to date for
/// ([`slot_outcome::NOTHING`]), since the last 5-second line: views of a
/// texture object the host renders to or writes (the queue held them for
/// nothing: a host texture is never uploaded); slots with no texture view
/// or no texture the host can make; slots whose host texture is the host's
/// own (a target, depth or unordered access texture placed in title
/// memory); and of all these, the ones the pass made at once.
pub(crate) static HEAP_TEXTURE_NOTHING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of [`HEAP_TEXTURE_REST`]' place 7 (the passes' work before their loops),
/// since the last 5-second line, in nanoseconds: slots made due (room on the
/// card again, memory mapped, unmapped or written, levels waiting); views
/// made again and slots flipped after earlier uploads; the slots due taken
/// from the queue and ordered. (The rest of it: budgets, counts, the card
/// accounting line.)
pub(crate) static HEAP_TEXTURE_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`HEAP_TEXTURE_BEFORE`]' place `slot`.
fn before<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_BEFORE[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Whether [`State::heap_textures`] asks the host once a pass whether the device is gone
/// (`ARDEN_REMOVED_ONCE=0`: after every slot it made ready, as before). On by default.
///
/// The question is `GetDeviceRemovedReason`, which goes to the kernel: asked after each slot
/// it was 5.9 % of the list threads' samples under the pass (the profile of overdue frames,
/// 2026-12-01, a camera turning at a busy street; the pass was 1.6 s of every 5 there). It is
/// there to name the view that removed the device. Asked once, after the pass's slots, it
/// names the pass's last slot and how many there were; the view itself is
/// named by a run with the switch off. `crate::late` counts the questions.
fn removed_once() -> bool {
    crate::toggled!("ARDEN_REMOVED_ONCE")
}

/// Passes since the last 5-second line by kind (the frame's, from
/// [`State::heap_buffers`]; the early one at a frame's first draw; before a
/// bake draw), their loops' nanoseconds by kind, and the passes that stopped
/// at their time and at their bytes.
pub(crate) static HEAP_TEXTURE_PASSES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// What [`DROPPED`] was at the last [`take_dropped`].
static DROPPED_TAKEN: AtomicU64 = AtomicU64::new(0);

static TABLE_SLOT_DROPS: AtomicU64 = AtomicU64::new(0);

/// Direct and indirect bind calls dropped because a fresh descriptor table
/// could not obtain its contiguous dynamic slots, since the last report.
pub(crate) fn take_table_slot_drops() -> u64 {
    TABLE_SLOT_DROPS.swap(0, Ordering::Relaxed)
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

struct BoundTargets {
    keys: (Vec<TargetKey>, Option<TargetKey>),
    colour: Vec<(Option<ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>,
    depth: Option<(ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
}

impl BoundTargets {
    fn restore(&self, list: &HostList, host: &crate::host::Host) {
        let handles = self.colour.iter().map(|(texture, desc)| {
            if let Some(texture) = texture {
                list.keep(texture);
            }
            host.rtv(texture.as_ref(), desc.as_ref())
        });
        let mut inline = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        let overflow;
        let rtvs = if handles.len() <= inline.len() {
            let len = handles.len();
            for (to, from) in inline.iter_mut().zip(handles) {
                *to = from;
            }
            &inline[..len]
        } else {
            overflow = handles.collect::<Vec<_>>();
            &overflow
        };
        let dsv = self.depth.as_ref().map(|(texture, desc)| {
            list.keep(texture);
            host.dsv(texture, desc.as_ref())
        });
        // SAFETY: an open list and descriptors that still name the original attachments.
        unsafe {
            crate::tail::note(&list.list, crate::tail::Kind::Targets);
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }
}

type ViewAddresses = Few<((u8, u32), u64), 8>;

/// Resolve each descriptor once per stage. Use the same address for page
/// preparation and both words bound to the shader, including split pairs.
fn snapshot_view_addresses(user_data: &[UserData], mut resolve: impl FnMut(u8, u32) -> u64) -> ViewAddresses {
    let mut addresses = ViewAddresses::default();
    for u in user_data {
        let RootType::Other(kind) = u.root else { continue };
        if !(USER_VIEW_ADDRESS..=USER_VIEW_ADDRESS + 1).contains(&kind) {
            continue;
        }
        let key = (u.slot, u.dword);
        if !addresses.iter().any(|&(found, _)| found == key) {
            addresses.push((key, resolve(u.slot, u.dword)));
        }
    }
    addresses
}

/// A root constant buffer view's address on the card lies on 256 bytes.
const CBV_ALIGN: u64 = 256;

/// A title root constant buffer the translation reads raw, as a root SRV
/// (renderer port 5, `ARDEN_PORT_CBV=1`): its address need only lie on 4
/// bytes, the console's 16 always do, so it is bound where its bytes are
/// rather than copied for being off 256 ([`State::root_view_raw`]).
const RAW_CBV_ALIGN: u64 = 4;

/// [`root_view_len_at`] of a root view as the console binds it (tests).
#[cfg(test)]
fn root_view_len(list: &HostList, address: u64, srv: bool) -> Option<(u64, Option<u64>)> {
    root_view_len_at(list, address, srv, CBV_ALIGN)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `ARDEN_ROOT_VIEW_MB` sets a limit again.)
/// With it, the bytes asked to be brought up to date (none for a constant
/// buffer copied to scratch). A constant buffer is bound in place when its
/// address on the card lies on `cbv_align` bytes ([`CBV_ALIGN`],
/// [`RAW_CBV_ALIGN`]).
fn root_view_len_at(list: &HostList, address: u64, srv: bool, cbv_align: u64) -> Option<(u64, Option<u64>)> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("ARDEN_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    // (Its parts, `ARDEN_CALL_STATS=1`.)
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    // A root constant buffer in its section's copy on the card
    // (`ARDEN_ARENA_MEMORY=1`), where it lies on 256 bytes: nothing to
    // refresh. (A root view has no size: one byte is looked for.)
    if !srv
        && let Some((buffer, first)) = crate::arena_memory::constant(address, 1)
        // SAFETY: a live buffer.
        && let gpu = unsafe { buffer.GetGPUVirtualAddress() } + first
        && gpu.is_multiple_of(cbv_align)
    {
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("roots.view.section", &mut mark);
        crate::census::count(crate::census::Site::RootCbv, crate::census::Lies::Arena);
        return Some((gpu, None));
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("roots.view.section_missed", &mut mark);
    let site = if srv { crate::census::Site::RootSrv } else { crate::census::Site::RootCbv };
    let (shadow, len) = if srv {
        // (`ARDEN_STREAM_BOUND=1`: up to the next texture in use.)
        let Some(shadow) = crate::shadow::find_stream(address) else {
            crate::census::count(site, crate::census::Lies::None);
            return None;
        };
        let len = shadow.left(address).min(limit);
        (Some(shadow), len)
    } else {
        let Some(found) = crate::shadow::find_root_cbv(address) else {
            crate::census::count(site, crate::census::Lies::None);
            return None;
        };
        match found {
            crate::shadow::RootCbv::Shadow(shadow) => {
                let len = shadow.left(address).min(crate::shadow::ROOT_CBV_LEN);
                (Some(shadow), len)
            }
            crate::shadow::RootCbv::Scratch(len) => (None, len),
        }
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("roots.view.find", &mut mark);
    if let Some(shadow) = shadow {
        let gpu = shadow.gpu(address);
        if srv || gpu.is_multiple_of(cbv_align) {
            // (A root SRV gives no length: to the window's end, `crate::winreads`' wide.)
            if srv {
                shadow.refresh_wide(list, address, len);
            } else {
                shadow.refresh(list, address, len);
            }
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, len);
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.view.refresh", &mut mark);
            crate::census::count(site, crate::census::lies(&shadow, address));
            return Some((gpu, Some(len)));
        }
    }
    crate::census::count(site, crate::census::Lies::Scratch);
    if let Some((_, gpu)) = list.place_constant(address as usize, len as usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("roots.view.placed", &mut mark);
        return Some((gpu, None));
    }
    let scratch = list.fill_scratch(address as *const u8, len).map(|gpu| (gpu, None));
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("roots.view.scratch", &mut mark);
    scratch
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Sets root argument `slot`: whether that changed it.
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

/// [`State::rebinds`]'s counts: of root constants, of the rest.
const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, last_spans } = &mut *kept;
    let changed = host.buffer_changes();
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let mut slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of(part, parts);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    #[cfg(feature = "diagnostics")]
    if crate::shadow::grow() {
        HEAP_LOOKS[1].fetch_add(1, Ordering::Relaxed);
    }
    // Slots kept on a window a longer one took the place of are looked at
    // now, not at their turn in the round (up to HEAP_ROUND passes later):
    // `look` makes them again on the longer one (`crate::shadow::grow`).
    // Meanwhile what shaders write through the one is not in the other
    // before the copy back and a refresh, a frame late.
    if !all && crate::shadow::grow() && crate::shadow::any_taken_over() {
        slots.extend(ranges.slots_where(|copy| copy.is_taken_over()));
        slots.sort_unstable();
        slots.dedup();
    }
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |batch: &mut crate::descriptor::host::QueueFlusher<'_>, index: u32| {
        #[cfg(feature = "diagnostics")]
        if crate::shadow::grow() {
            HEAP_LOOKS[0].fetch_add(1, Ordering::Relaxed);
        }
        // A draw's table's: the draw brings what it reads up to date.
        // (`ARDEN_TABLED_STAYS=1`: or one that read the record the slot
        // still holds through its view records, however long ago.)
        let stays = || {
            let [_, i, generation] = crate::descriptor::record_at(heap.handle(index)?)?;
            host.tabled_stays(index, u64::from(generation) << 32 | u64::from(i)).then_some(())
        };
        if host.copied_tabled(index, frame) || stays().is_some() {
            return None;
        }
        let mut view = batch.mirror_for_pass(index, heap.handle(index)?)?;
        // A slot made on a window a longer one took the place of is made
        // again on the longer one (`crate::shadow::grow`).
        if host.shows_taken_over(index) {
            host.make_again(index);
            view = batch.mirror_for_pass(index, heap.handle(index)?)?;
            crate::shadow::GROWN[1].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if host.shown(index).is_none() {
                HEAP_MADE_AGAIN_NULL.fetch_add(1, Ordering::Relaxed);
            }
        }
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (mut shadow, mut address, mut len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            if crate::shadow::grow() {
                if let Some(shown) = host.shown(index) {
                    let why = crate::shadow::copy_kind(&shown) * 5 + crate::shadow::copy_kind(&shadow.buffer);
                    HEAP_ELSEWHERE_WHY[why].fetch_add(1, Ordering::Relaxed);
                }
                if crate::descriptor::host::view_outside_buffer(&view) {
                    HEAP_ELSEWHERE_OUTSIDE.fetch_add(1, Ordering::Relaxed);
                }
                HEAP_ELSEWHERE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
            }
        }
        // With growing windows the slot may show another copy than the one
        // brought up to date for it: a takeover between the look above and
        // here, a view's own bytes whose window moved (`view_home` counts
        // from the window's start), a title buffer made or let go since the
        // slot was. Made again once, on what is found now; what it showed is
        // retired by `keep`.
        if crate::shadow::grow() && host.shows(index, &shadow.buffer) == Some(false) {
            host.make_again(index);
            view = host.mirror(index, heap.handle(index)?, true)?;
            (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_STILL_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let mut batch = crate::descriptor::host::QueueFlusher::new(host);
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(&mut batch, index))).collect();
        let _ = found[n].set(looked);
    });
    if alive
        && let Some(why) = crate::descriptor::host::device_removed()
        && !GONE.swap(true, Ordering::Relaxed)
    {
        tracing::error!(why, "the host device went while buffer views of the heap were made");
        crate::host::log_removal_context();
    }
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
        std::collections::HashMap::with_capacity_and_hasher(*last_spans, Default::default());
    let mut views = 0u32;
    let measured = crate::winreads::on();
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        // Each view shaders may pick (whether one does is not known): `crate::winreads`' wide.
        if measured {
            crate::winreads::read(shadow, *from, to - from, crate::winreads::Kind::Wide);
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let span = spans.entry(key).or_insert_with(|| {
            crate::shadow::heap_used(shadow);
            (shadow.clone(), *from, *to)
        });
        span.1 = span.1.min(*from);
        span.2 = span.2.max(*to);
    }
    let copies = spans.len();
    *last_spans = copies;
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("ARDEN_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    if every > 1 {
        let mut next_unwatched = std::collections::HashMap::with_capacity(unwatched.len());
        for (_, (shadow, from, to)) in spans {
            if shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= from && to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, from, to));
            }
            let end = to.min(from + shadow.left(from));
            found.push((shadow, from, end));
        }
        *unwatched = next_unwatched;
    } else {
        if !unwatched.is_empty() {
            unwatched.clear();
        }
        for (_, (shadow, from, to)) in spans {
            let end = to.min(from + shadow.left(from));
            found.push((shadow, from, end));
        }
    }
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        SharedTables::let_go_all(&mut self.shared, &mut self.dynamic);
        self.give_back_slots(true);
        self.dynamic.trim();
        self.light.slots_gone();
        self.pipeline = pipeline as usize;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.host_targets = None;
        self.target_bounds = None;
        self.viewports.clear();
        self.scissors.clear();
        self.host_scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.fresh_tables.trim();
        self.promoted_snapshots.clear();
        self.root_srv_slots.trim();
        self.root_uav_slots.clear();
        self.root_views.trim();
        self.root_tails.clear();
        self.root_window_tails.clear();
        self.tables_gone = false;
        self.recording = 0;
        self.rebinds = [0; 2];
        // (A recording reset before it landed: what it noted is not counted.)
        self.rewrites = Default::default();
        self.table_memo.1.clear();
        if keep_room() {
            self.take_room();
        }
    }

    /// Clears guest and cached host bindings within a recording, retaining
    /// resources and descriptor-table allocations needed by previously
    /// recorded commands.
    pub(crate) fn clear_state(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.sample_mask = None;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.host_targets = None;
        self.target_bounds = None;
        self.viewports.clear();
        self.scissors.clear();
        self.host_scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    /// `OMSetSampleMaskX(mask)`: the mask later draws are made under
    /// ([`State::pixel_mask`]).
    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.sample_mask = (mask != u64::MAX).then_some(mask);
    }

    /// The pixels of each 2x2 quad the sample mask keeps, as the masked
    /// pixel shaders read them (`arden_shader::emit::USER_PIXEL_MASK`):
    /// bit `i` is sample 0 of pixel `i` (16 mask bits a pixel). `None` when
    /// it keeps all four.
    fn pixel_mask(&self) -> Option<u32> {
        let mask = self.sample_mask?;
        let pixels = (0..4).fold(0, |m, i| m | (((mask >> (16 * i)) & 1) as u32) << i);
        (pixels != 0xf).then_some(pixels)
    }

    /// The rest pipeline was bound on `list` since this state last bound
    /// (`crate::mesh_rest`): what it replaced is set again by the next bind.
    fn rested(&mut self, list: &HostList) {
        let rests = list.rests();
        if self.host_rests == rests {
            return;
        }
        self.host_rests = rests;
        self.host_pipeline = 0;
        self.host_roots[0] = 0;
        if crate::mesh_rest::mode() == crate::mesh_rest::Mode::Draw && self.topology_set {
            self.set_topology(list, self.topology);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.rebound(OTHERS, self.pipeline != pipeline as usize);
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    /// The title changed (`changed`) what the next draw or dispatch binds:
    /// root constants ([`CONSTANTS`]) or the rest ([`OTHERS`]).
    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    /// The times the title changed what the next draw or dispatch binds:
    /// root constants, and the rest (pipeline, heaps, tables, root views,
    /// vertex and index buffers). Setting what is set changes nothing
    /// ([`crate::indirect::merge`]).
    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    #[cfg(test)]
    pub(crate) fn host_roots(&self) -> [usize; 2] {
        self.host_roots
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = set(self.roots(compute), slot, Root::Table(handle));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = set(self.roots(compute), slot, Root::View(address));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            changed = set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                changed |= *slot != *v;
                *slot = *v;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            changed |= *slot != VertexView::default();
            *slot = VertexView::default();
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let index = view.copied().unwrap_or_default();
        self.rebound(OTHERS, self.index != index);
        self.index = index;
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `ARDEN_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.targets.clear();
        let mut views = Few::<_, 8>::default();
        let mut keys = Few::<_, 8>::default();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            let desc = record.depth_desc();
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, desc.as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record.key(), desc))
        });
        let depth_key = dsv.as_ref().map(|&(texture, key, _)| (texture.as_raw() as usize, key));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("ARDEN_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref().is_some_and(|bound| {
                bound.keys.0.as_slice() == &*keys && bound.keys.1 == depth_key
            })
        {
            return;
        }
        let mut bounds: Option<(i32, i32)> = None;
        let mut fold_bounds = |(w, h): (i32, i32)| {
            bounds = Some(match bounds {
                Some((bw, bh)) => (bw.min(w), bh.min(h)),
                None => (w, h),
            });
        };
        for &(texture, ref desc) in views.iter() {
            if let Some(t) = texture
                && let Some(b) = rtv_bounds(t, desc.as_ref())
            {
                fold_bounds(b);
            }
        }
        if let Some((texture, _, desc)) = &dsv {
            fold_bounds(dsv_bounds(texture, desc.as_ref()));
        }
        let bounds_changed = self.target_bounds != bounds;
        self.target_bounds = bounds;
        let bound = BoundTargets {
            keys: (keys.to_vec(), depth_key),
            colour: views.iter().map(|&(texture, desc)| (texture.cloned(), desc)).collect(),
            depth: dsv.map(|(texture, _, desc)| (texture.clone(), desc)),
        };
        bound.restore(list, host);
        self.host_targets = Some(bound);
        if bounds_changed {
            self.sync_scissors(list, false);
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if rects.is_empty() {
            self.host_scissors.clear();
            crate::draw::scissors(list, rects);
            return;
        }
        self.sync_scissors(list, true);
    }

    /// Sends `self.scissors` to `list`, clamped to `self.target_bounds` when a
    /// render target or depth buffer is bound so viewport/scissor render area
    /// never exceeds the bound target (`D3D12_MESSAGE_ID_DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA`).
    fn sync_scissors(&mut self, list: &HostList, force: bool) {
        if self.scissors.is_empty() {
            return;
        }
        let full = RECT {
            left: 0,
            top: 0,
            right: 16384,
            bottom: 16384,
        };
        let mut clamped: Few<RECT, 16> = Few::default();
        for &r in &self.scissors {
            let base = if scissor_test() { full } else { r };
            clamped.push(clamp_scissor(base, self.target_bounds));
        }
        if force || self.host_scissors.as_slice() != &*clamped {
            self.host_scissors.clear();
            self.host_scissors.extend_from_slice(&clamped);
            crate::draw::scissors(list, &clamped);
        }
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// Restore guest bindings after a list cut or an internal depth pass.
    /// The next draw or dispatch sets its pipeline, heaps and root arguments.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_scissors.clear();
        if let (Some(targets), Some(host)) = (&self.host_targets, crate::host::host()) {
            targets.restore(list, host);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() && self.host_scissors.is_empty() {
            self.sync_scissors(list, true);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`arden_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use arden_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == arden_shader::emit::USER_PIXEL_MASK {
            return self.pixel_mask().unwrap_or(0xf);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == arden_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            // 0 unless every page of the view has a current copy
            // (`memory::Ready::roots`): the shader reads the bound view.
            if !memory.is_some_and(|m| slot < 64 && m.roots >> slot & 1 == 1) {
                return 0;
            }
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            if let Some(&(_, bias, _)) = self.root_window_binds.iter().find(|w| w.0 == slot) {
                return bias;
            }
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address_for_shader(compute, slot, dword);
        (address >> (32 * (kind - USER_VIEW_ADDRESS))) as u32
    }

    fn view_address_for_shader(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        address
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
        view_addresses: &ViewAddresses,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        addresses.extend(view_addresses.iter().map(|&(_, address)| address));
        // Root constant buffers and root SRVs read by address
        // (`ARDEN_ARENA_ROOTS`): no view is bound for them, so their pages
        // must be in the directory and current. (The structure builder's
        // root views are among `addresses` above.)
        let (mut roots, mut slots) = (Vec::new(), Vec::new());
        if arden_shader::emit::arena_roots() && !crate::pipeline::is_builder(self.pipeline as This) {
            for u in &t.host.user_data {
                if u.root == RootType::Other(arden_shader::emit::USER_ROOT_ADDRESS)
                    && u.slot < 64
                    && let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(u.slot))
                {
                    roots.push((address, crate::memory::ROOT_VIEW));
                    slots.push(u.slot);
                }
            }
        }
        // `ARDEN_ARENA_WINDOWS=1`: a root's window, if it can be, named in
        // the directory with its own copy on the card, which this list asks
        // for whole, once (`crate::arena_memory::loose`); its pages are then
        // current, and the root is read by address with nothing bound or
        // refreshed for it. Asked here, outside the memory's lock, which a
        // window taken takes.
        let mut all_held = !roots.is_empty();
        if !roots.is_empty() {
            #[cfg(feature = "diagnostics")]
            let mut mark = crate::copystat::stage_mark();
            for root in &mut roots {
                if crate::arena_memory::loose::held(list, root.0, root.1) {
                    continue;
                }
                match held_to_end(list, root.0, root.1) {
                    Some(len) => root.1 = len,
                    None => all_held = false,
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.held", &mut mark);
        }
        // `ARDEN_READY_KEPT` (on unless 0; with `ARDEN_AB`): a draw that
        // reads by address only root views, each in a held window (so every
        // page of them is current), takes the list's kept answer of
        // `memory::ready` for the heap while no copy was numbered or let go
        // since (`memory::generation`), and the memory's lock is not taken.
        // Run arenaroots2 (12-03): `memory::ready` was 21.7 ms a frame over
        // the list threads in 8,254 calls, 13.6 of it waiting for that lock.
        let only_roots = use_ == crate::memory::Use::Reads
            && addresses.is_empty()
            && !constants.windows(2).any(|w| w[0] >= 0x1_0000 && (1..=0x1F).contains(&w[1]))
            && crate::toggled!("ARDEN_READY_KEPT");
        let key = (list.recording(), heap.id(), crate::memory::generation());
        let kept = self.kept_ready.get().filter(|k| k.0 == key).map(|k| k.1);
        let mut ready = match kept {
            Some(mut kept) if only_roots && all_held && roots.len() <= 64 => {
                kept.roots = if roots.len() == 64 { u64::MAX } else { (1u64 << roots.len()) - 1 };
                crate::memory::roots_kept(roots.len() as u64);
                kept
            }
            _ => {
                let ready = crate::memory::ready(list, heap, &addresses, &roots, &written, &constants, use_, t.threads)?;
                if only_roots {
                    self.kept_ready.set(Some((key, ready)));
                }
                ready
            }
        };
        // By root slot from here on ([`State::host_word`], the binding).
        let by_index = ready.roots;
        if crate::memory::roots_census() {
            for (i, &(address, len)) in roots.iter().enumerate().take(64) {
                if by_index >> i & 1 == 0 && address >= 1 << 16 {
                    crate::memory::census_unheld(address, len, t.host.stage);
                }
            }
        }
        ready.roots = slots
            .iter()
            .enumerate()
            .filter(|&(i, _)| i < 64 && by_index >> i & 1 == 1)
            .fold(0, |mask, (_, &slot)| mask | 1 << slot);
        Some(ready)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The draw that makes a mirror view's material mask reads the view's
    /// colour: the 2D texture of 8 bits a channel among its tables' views.
    fn mirror_colour(&self, p: &HostPipeline) {
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
                let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                let View::Shader(resource, _) = view else {
                    continue;
                };
                let Some(texture) = crate::resource::host_resource(resource as This) else {
                    continue;
                };
                // SAFETY: a live resource.
                let d = unsafe { texture.GetDesc() };
                if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && matches!(d.Format.0, 27..=29) {
                    crate::mirror::note_colour(resource);
                    return;
                }
            }
        }
    }

    /// Before the sky is drawn into a mirror view's lit image (this draw's
    /// first target): the light around, added there within the draw's
    /// scissor. True if the pass was recorded (it leaves its own state on
    /// the host list).
    fn mirror_light(&self, list: &HostList) -> bool {
        const RENDER_TARGET: u32 = 0x4;
        let (Some(&lit), Some(colour)) = (self.targets.first(), crate::mirror::colour()) else {
            return false;
        };
        if crate::mirror::level() == 0.0 || colour == lit {
            return false;
        }
        let rect = match (self.scissors.first(), self.viewports.first()) {
            (Some(rect), _) => *rect,
            (None, Some(v)) => RECT {
                left: v.TopLeftX as i32,
                top: v.TopLeftY as i32,
                right: (v.TopLeftX + v.Width) as i32,
                bottom: (v.TopLeftY + v.Height) as i32,
            },
            (None, None) => return false,
        };
        // The view's colour is read here, after the title's lighting, where
        // the title does not read it: mode 2 reads it only if this list
        // shows it still holds its tiles (the mask's draw or the lighting
        // used it in this list, nothing on its pages since), else the
        // light is held back for the frame (counted).
        if !list.layer_may_read(colour as This, crate::alias_rt::Site::MirrorLight) {
            return false;
        }
        // (The layer's own pass, `crate::alias_rt::Via::Layer`.)
        crate::alias_rt::layer(crate::alias_rt::Site::MirrorLight, || {
            crate::list::ensure_state(list, lit as This, RENDER_TARGET);
            // Both shader read states (0xC0), not pixel-only (0x80): graphics
            // root descriptor tables are DATA_STATIC_WHILE_SET_AT_EXECUTE across
            // all stages, so leaving `colour` in 0x80 tripped D3D12 debug layer
            // message 538 on later draws that bound it.
            crate::list::ensure_state(list, colour as This, SHADER_RESOURCE);
        });
        crate::mirror::light(list, lit as This, colour as This, rect)
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        // Under a sample mask: the pipeline whose pixel shader discards the
        // pixels it leaves out, once made (the plain one meanwhile).
        // (`ARDEN_SAMPLE_MASK=0`: the plain one always, as before.)
        let masked = self
            .pixel_mask()
            .filter(|_| sample_mask_on())
            .and_then(|_| crate::pipeline::host_pipeline_masked(self.pipeline as This));
        let Some(p) = masked.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This)) else {
            return false;
        };
        // The tracking of what the host list already has (`host_roots` and the
        // rest) is valid for one recording of one host list: another list, or
        // the same list after a reset began a new recording, has none of it
        // bound, so the tracking is cleared when either changed. Without
        // this, a pipeline whose root signature the previous recording bound
        // skipped `Set*RootSignature` on the new recording, whose draws the
        // driver refused at `Close` (0x80070057).
        let list_now = (std::ptr::from_ref(list) as usize, list.epoch());
        if self.host_list != list_now {
            self.host_list = list_now;
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = [0; 2];
            self.host_heaps_set = false;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        // A mirror's view (`crate::mirror`): the draw that makes its material
        // mask names the image of its surfaces' colour; right before the sky
        // is drawn into its lit image the light around is added there (the
        // view's own lighting has the sun's alone without the title's rays).
        if let Some(part) = p.stages.iter().find_map(|s| s.shader.mirror) {
            match part {
                crate::mirror::Part::Mask => self.mirror_colour(p),
                crate::mirror::Part::Sky => {
                    if self.mirror_light(list) {
                        self.replay(list);
                    }
                }
            }
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        if !self.targets_synced {
            for &t in &self.targets {
                list.target_written(t as This);
                crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                    crate::list::ensure_state(list, t as This, RENDER_TARGET);
                });
                crate::readwatch::written(t as This, crate::readwatch::TARGET);
            }
            self.targets_synced = true;
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            // Always ask `ensure_state` rather than gating on `last_depth_state`:
            // a compute dispatch, copy, or other pass on the same list can move
            // `self.depth` to `SHADER_RESOURCE` (0xC0) without clearing
            // `last_depth_state`, which left draws missing `DEPTH_READ` (D3D12
            // debug layer message 538). `HostList::transition` is a no-op when
            // the list's tracked state already matches.
            if state == DEPTH_WRITE && state != self.last_depth_state {
                crate::readwatch::written(self.depth as This, crate::readwatch::DEPTH);
            }
            // (The draw's depth: a write, or with a read-only view a read,
            // `crate::alias_rt::Via`.)
            crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                crate::list::ensure_state(list, self.depth as This, state);
            });
            self.last_depth_state = state;
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        let _face = crate::facewatch::binding(p);
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let l = &list.list;
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("ARDEN_BIND_CENSUS") {
            self.bind_census(list, p, compute);
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`). Set before `early_textures` so an
        // early texture pass sees it too; a compute dispatch may move bound
        // targets or depth to shader/UAV states, so mark them for re-sync on
        // the next draw.
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            if compute {
                self.targets_synced = false;
                self.last_depth_state = 0;
            }
            0
        };
        TESTED_DEPTH.set((tested, false));
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.early_textures", &mut mark);
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n_heaps = 0;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if n_heaps > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n_heaps]) };
                crate::tail::note(l, crate::tail::Kind::Heaps);
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        // A mesh pipeline is not left bound under a pipeline of another
        // kind (`crate::mesh_rest`); one the rest pipeline took the place of
        // is bound again, with its root signature (and the topology, which a
        // rest draw sets).
        if !p.mesh {
            list.leave_mesh();
        }
        self.rested(list);
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            #[cfg(test)]
            {
                self.root_binds[usize::from(compute)] += 1;
            }
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            crate::tail::note(l, crate::tail::Kind::RootSignature);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            crate::tail::note(l, crate::tail::Kind::Pipeline);
            self.host_pipeline = p.pso.as_raw() as usize;
            if p.mesh {
                list.mesh_bound();
            }
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        // The card meter's count of the pipeline's draws and dispatches
        // (`ARDEN_CARD_METER_PIPELINES=1`).
        list.metered_command();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.heaps_root_pso", &mut mark);
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            CARD_TABLE.set(crate::host::card_copy::shader(&stage.shader.hash));
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            CARD_TABLE.set(false);
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.tables", &mut mark);
            if made.iter().any(|m| m.1 == u32::MAX) {
                TABLE_SLOT_DROPS.fetch_add(1, Ordering::Relaxed);
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let mut view_addresses = t.host.root_srvs.contains(&arden_shader::emit::SLOT_MEMORY).then(|| {
                snapshot_view_addresses(&t.host.user_data, |slot, dword| self.view_address_for_shader(compute, slot, dword))
            });
            let memory = if let Some(view_addresses) = &view_addresses {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    if let Some(b) = &mut self.batch {
                        b.anywhere = true;
                    }
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_, view_addresses) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.memory_ready", &mut mark);
            // (`ARDEN_ROOT_WINDOWS`: before the user data, which says
            // their offsets.)
            self.root_window_binds(list, stage, compute);
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        if (USER_VIEW_ADDRESS..=USER_VIEW_ADDRESS + 1).contains(&kind) {
                            // A shader can take a view's address without reading the page directory.
                            let addresses = view_addresses.get_or_insert_with(|| {
                                snapshot_view_addresses(&t.host.user_data, |slot, dword| {
                                    self.view_address_for_shader(compute, slot, dword)
                                })
                            });
                            if let Some(&(_, address)) = addresses.iter().find(|&&(key, _)| key == (u.slot, u.dword)) {
                                values[u.index as usize] = (address >> (32 * (kind - USER_VIEW_ADDRESS))) as u32;
                                continue;
                            }
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                crate::tail::note(l, crate::tail::Kind::Constants);
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            // (`bind.roots` is its root UAVs from here: user data, then root
            // constant buffers and SRVs, are their own.)
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.user_data", &mut mark);
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &RootViewBinding { slot, param, biased, raw_cbv } in views {
                    crate::tail::note(l, crate::tail::Kind::RootView);
                    if srv && slot == arden_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == arden_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == arden_shader::emit::SLOT_LIGHT_VIEWS {
                        // Ours (`ARDEN_TABLES_LIGHT`): where the buffer
                        // views of this draw's tables lie, for this stage.
                        let Some(gpu) = self.light_records(list, &t.host.light_views, compute, t.host.stage) else {
                            once!("no view heap or no scratch memory for a draw's view records (ARDEN_TABLES_LIGHT): the draw is dropped");
                            return false;
                        };
                        crate::tail::note(l, crate::tail::Kind::Records);
                        // SAFETY: an open list; the records lie in the
                        // list's scratch memory.
                        unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        }
                        continue;
                    }
                    if srv
                        && let Some(p) = t.host.promoted_cbvs.iter().find(|p| p.root_slot == slot)
                    {
                        // A table's constant buffer read through a root SRV
                        // (`ARDEN_CBV_ROOT`): its bytes as they are now.
                        let Some((gpu, named)) = self.promoted_constants(list, p, compute) else {
                            once!("no scratch memory for a promoted constant buffer: the draw is dropped");
                            return false;
                        };
                        if !named {
                            once!("a promoted constant buffer whose table names none reads zeros");
                        }
                        #[cfg(feature = "diagnostics")]
                        promoted_stats(named);
                        {
                            // SAFETY: an open list; the list holds the buffer.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && matches!(slot, arden_shader::emit::SLOT_TABLE_STRIDES | arden_shader::emit::SLOT_VIEW_ADDRESSES) {
                        // Reading descriptor metadata does not need the underlying buffers uploaded.
                        let offset = if slot == arden_shader::emit::SLOT_VIEW_ADDRESSES {
                            crate::descriptor::host::VIEW_ADDRESSES_OFFSET
                        } else {
                            0
                        };
                        match self.heap_strides(list).map(|gpu| gpu + offset) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => {
                                once!("a shader reads descriptor metadata without a view heap set");
                                if slot == arden_shader::emit::SLOT_VIEW_ADDRESSES {
                                    return false;
                                }
                            }
                        }
                        continue;
                    }
                    #[cfg(windows)]
                    if srv
                        && (arden_shader::emit::SLOT_TLAS_BASE..=arden_shader::emit::SLOT_TLAS_MAX)
                            .contains(&slot)
                    {
                        // Ours (`ARDEN_HW_RT=1`): the host structure of the
                        // console structure whose address is in the buffer
                        // descriptor the title's table holds there (an empty
                        // structure until it is built: every ray misses).
                        // (Ported from Leslie-d-a's fork 61e389e0.)
                        let console_va = t
                            .host
                            .ray_queries
                            .tlas_srvs
                            .iter()
                            .find(|&&(s, _, _)| s == slot)
                            .map_or(0, |&(_, table, dword)| self.view_address(compute, table, dword));
                        let gpu = crate::hwrt::tlas_gpu_va(list, console_va);
                        if gpu == 0 {
                            once!(slot, "a ray query without hardware ray tracing on: the dispatch is dropped");
                            return false;
                        }
                        // SAFETY: an open list; `tlas_gpu_va` keeps the host
                        // structure on it.
                        unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        }
                        continue;
                    }
                    if srv && let Some(&(_, _, handle)) = self.root_window_binds.iter().find(|w| w.0 == slot) {
                        crate::tail::note(l, crate::tail::Kind::Table);
                        let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: handle };
                        // SAFETY: an open list; the slot is in the bound view heap.
                        unsafe {
                            if compute {
                                l.SetComputeRootDescriptorTable(param, handle);
                            } else {
                                l.SetGraphicsRootDescriptorTable(param, handle);
                            }
                        }
                        continue;
                    }
                    // (A title root constant buffer read raw, renderer port 5:
                    // a root descriptor at the bytes a root constant buffer
                    // is bound at, `crate::pipeline::host::raw_root_cbv`.)
                    let tabled = srv && !raw_cbv && crate::pipeline::host::bounded_root_srvs();
                    if let Some(m) = &memory
                        && slot < 64
                        && m.roots >> slot & 1 == 1
                    {
                        // Read by address (`ARDEN_ARENA_ROOTS`): what is
                        // bound is read at its start and not kept, zeros of
                        // ours or a null view (no host copy is looked for).
                        if tabled {
                            if !self.root_srv_table(list, None, param, compute, false) {
                                return false;
                            }
                            continue;
                        }
                        // SAFETY: an open list; `memory::ready` keeps the buffer on it.
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, m.unread),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, m.unread),
                                (true, false) => l.SetComputeRootConstantBufferView(param, m.unread),
                                (true, true) => l.SetComputeRootShaderResourceView(param, m.unread),
                            }
                        }
                        continue;
                    }
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    crate::arena_memory::census::note(crate::arena_memory::census::ROOTS, address, 1, 0);
                    if srv && crate::memory::roots_census() {
                        crate::memory::census_root(address, t.host.stage);
                    }
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = (if raw_cbv {
                        self.root_view_raw(list, address)
                    } else {
                        self.root_view(list, address, srv)
                    }) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            arden_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.views", &mut mark);
            for &RootViewBinding { slot, param, .. } in &stage.root_uavs {
                if slot == arden_shader::emit::SLOT_PAIR_MISSES {
                    // Ours: where a console wave's halves note a meeting that ran out.
                    if let Some(gpu) = crate::pairmiss::address() {
                        // SAFETY: an open list; the buffer lives as long as the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == arden_shader::emit::SLOT_MEET {
                    if let Some(gpu) = crate::host::bind_defrag_counter(&list.list) {
                        // SAFETY: an open list; the buffer lives for the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == arden_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                if slot == arden_shader::emit::SLOT_SAMPLED {
                    // Ours: where shaders mark the texture slots they read.
                    if let Some(gpu) = crate::sampled::gpu() {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.roots", &mut mark);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `ARDEN_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`ARDEN_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        let _making = crate::census::making(crate::census::Maker::RootUav);
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("ARDEN_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh_wide(list, a, len);
            if writes {
                s.shader_writes(list, a, len, pipeline);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let index = if let Some(&(index, ref shadow)) = self.root_uav_slots.get(&key) {
            crate::census::count(crate::census::Site::RootUav, crate::census::Lies::Known);
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                ready(a, s);
            }
            index
        } else {
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            crate::census::count(
                crate::census::Site::RootUav,
                shadow.as_ref().map_or(crate::census::Lies::None, |(a, s)| crate::census::lies(s, *a)),
            );
            let Some(index) = host.dynamic(1).or_else(|| unparked_room(key.0, host, 1)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            if let Some((a, s)) = &shadow {
                // SAFETY: a live buffer.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                let offset = s.gpu(*a) - base;
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`arden_shader::emit::USER_VIEW_BIAS`). (An address
                // not on 16 bytes got a null view at first: the
                // builder's counters are at such addresses.)
                let bias = offset & 15;
                host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                ready(*a, s);
            } else {
                host.null_raw_uav_at(index);
            }
            self.root_uav_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        crate::tail::note(&list.list, crate::tail::Kind::Table);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let _making = crate::census::making(crate::census::Maker::RootSrvTable);
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // (Its parts, under `bind.roots`: `ARDEN_CALL_STATS=1`.)
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let index = if let Some((index, shadow)) = self.root_srv_slots.get(&key).map(|(i, s)| (*i, s.clone())) {
            // As for root descriptors (`root_view`): all that is left of the
            // buffer is brought up to date. The first 1 MiB only left what lay
            // past it stale (most mesh vertex streams reach further).
            crate::census::count(crate::census::Site::RootSrvTable, crate::census::Lies::Known);
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                self.refresh_tail(list, s, a);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.srv.hit_refresh", &mut mark);
            index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find_stream(a).map(|s| (a, s)));
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.srv.miss_find", &mut mark);
            crate::census::count(
                crate::census::Site::RootSrvTable,
                shadow.as_ref().map_or(crate::census::Lies::None, |(a, s)| crate::census::lies(s, *a)),
            );
            let Some(index) = host.dynamic(1).or_else(|| unparked_room(key.0, host, 1)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.srv.miss_slot", &mut mark);
            match &shadow {
                Some((a, s)) => {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`arden_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at(index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("roots.srv.miss_view", &mut mark);
                    self.refresh_tail(list, s, *a);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("roots.srv.miss_refresh", &mut mark);
                }
                None => host.null_raw_at(index),
            }
            self.root_srv_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("roots.srv.slot_kept", &mut mark);
        let handle = host.gpu_handle(index);
        crate::tail::note(&list.list, crate::tail::Kind::Table);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("roots.srv.set", &mut mark);
        true
    }

    /// [`root_view_len_at`], or what it gave for the same view earlier in the list
    /// when nothing it looks at has moved since (`root_views`). Draws mostly
    /// bind the root views the draw before bound.
    fn root_view(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        self.root_view_at(list, address, srv, CBV_ALIGN)
    }

    /// [`State::root_view`] of a title root constant buffer the translation
    /// reads raw (`ARDEN_PORT_CBV=1`, bound as a root SRV): bound where its
    /// bytes are when its address on the card lies on 4 bytes, not 256
    /// ([`RAW_CBV_ALIGN`]), so the copies made for the console's 16 go.
    /// Otherwise as a root constant buffer: its length `ROOT_CBV_LEN`, and a
    /// loose one with no window copied to scratch as before.
    fn root_view_raw(&mut self, list: &HostList, address: u64) -> Option<u64> {
        self.root_view_at(list, address, false, RAW_CBV_ALIGN)
    }

    fn root_view_at(&mut self, list: &HostList, address: u64, srv: bool, cbv_align: u64) -> Option<u64> {
        if !srv
            && crate::port::roots()
            && let Some(gpu) = self.port_root(list, address, cbv_align)
        {
            return Some(gpu);
        }
        // (`ARDEN_AB` can flip it in one run.)
        if !crate::asked_for!("ARDEN_ROOT_SAME") {
            return root_view_len_at(list, address, srv, cbv_align).map(|(gpu, _)| gpu);
        }
        // (A raw constant buffer's view may differ from the same address as a root CBV's.)
        let key = (address, u64::from(srv) | u64::from(cbv_align != CBV_ALIGN) << 1);
        let at = (list.epoch(), crate::shadow::changes());
        if let Some(&(epoch, changes, gpu, _len)) = self.root_views.get(&key)
            && (epoch, changes) == at
        {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::RootSameHit, 1);
                crate::book::root(gpu, _len);
            }
            crate::census::count(if srv { crate::census::Site::RootSrv } else { crate::census::Site::RootCbv }, crate::census::Lies::Known);
            return Some(gpu);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootSameMiss, 1);
        let (gpu, len) = root_view_len_at(list, address, srv, cbv_align)?;
        if let Some(len) = len {
            self.root_views.insert(key, (at.0, at.1, gpu, len));
        }
        Some(gpu)
    }

    /// `ARDEN_PORT_ROOTS=1` (`crate::port::roots`): a root constant buffer
    /// at an address of renderer port 1 that lies on `align` bytes (256; 4 for
    /// one read raw, [`State::root_view_raw`]), bound at the
    /// card's address of that byte in its region's one buffer
    /// (`crate::port::Whole`), found by arithmetic. Instead of looking among
    /// the title's buffers for the one placed over it and asking it brought
    /// up to date, which the card reading the title's memory in place never
    /// needs: in a measured run the asks of the port's memory, of every kind,
    /// were 20,000-28,000 a frame (12-03's census, `crate::shadow`
    /// `refresh_as`). The list holds the region's
    /// buffer until it is reset, so it is looked up once a list and region.
    /// `None` leaves the address to [`root_view_len_at`], as before: outside the
    /// port, or not on `align` bytes (a copy, as before).
    /// shortcut: root constant buffers only. They are written by the title's
    /// CPU; whether a read through this buffer is ordered after a write the
    /// card made through another buffer over the same pages is not checked
    /// yet (root SRVs and views come after that). Nor is a title buffer in a
    /// region that was kept as a host copy (its placing refused): the card
    /// would read the title's bytes, not the copy's.
    fn port_root(&mut self, list: &HostList, address: u64, align: u64) -> Option<u64> {
        if !address.is_multiple_of(align) {
            return None;
        }
        let i = self.port_whole(list, address)?;
        let whole = &self.port_roots.1[i];
        // The region's buffer starts on 64 KiB: the address's alignment is the title's.
        Some(whole.gpu + (address - whole.start))
    }

    /// The index in `port_roots` of the whole-region buffer of renderer port
    /// 1 holding `address`, held by the host list until it is reset: looked
    /// up once a list and region (and again when a region went). `None`:
    /// not in the port.
    fn port_whole(&mut self, list: &HostList, address: u64) -> Option<usize> {
        if !crate::port::holds(address) {
            return None;
        }
        let key = (list.recording(), crate::port::gone_count());
        if self.port_roots.0 != key {
            self.port_roots = (key, Vec::new());
        }
        if let Some(i) = self.port_roots.1.iter().position(|w| w.start <= address && address < w.end) {
            return Some(i);
        }
        let whole = crate::port::whole(address)?;
        list.keep_port_whole(whole.clone());
        self.port_roots.1.push(whole);
        Some(self.port_roots.1.len() - 1)
    }

    /// `ARDEN_PORT_LIGHT=1` (`crate::port::light`): the record of `view` (a
    /// constant buffer, or a buffer view shaders read) when all its bytes
    /// lie in a region of renderer port 1, from on a dword: the home slot
    /// showing the region's one buffer (`crate::port::Whole`, one home a
    /// region and view heap), the view's first byte in it by arithmetic, and
    /// kept (in place, nothing to bring up to date). `crate::light::place`
    /// instead looks among the title's buffers for the one placed over the
    /// bytes (`buffer_copy`, `shadow::find`) and asks it brought up to date,
    /// which the card reading the title's memory never needs: 0.20 of light
    /// records' 0.36 processors in the 12-03 profile. `None` leaves the
    /// view to it, as before.
    /// shortcut: as [`State::port_root`]'s, a title buffer in a region kept
    /// as a host copy (its placing refused, the port's line counts them) is
    /// read in the title's memory, not in its copy.
    fn port_light(
        &mut self,
        list: &HostList,
        heap: usize,
        host: &crate::descriptor::host::HostHeap,
        view: &crate::descriptor::View,
    ) -> Option<([u32; 3], bool)> {
        use crate::descriptor::View;
        const BUFFER: u32 = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        let (address, bytes) = match view {
            &View::Constant(address, size) => (address, u64::from(size)),
            View::Shader(_, Some(desc)) if desc[1] == BUFFER => crate::descriptor::host::buffer_range(view)?,
            View::Placed(false, resource, desc) if resource[0] == 1 && desc[1] == BUFFER => {
                crate::descriptor::host::buffer_range(view)?
            }
            _ => return None,
        };
        if bytes == 0 || !address.is_multiple_of(4) {
            return None;
        }
        let i = self.port_whole(list, address)?;
        let whole = self.port_roots.1[i].clone();
        if address.checked_add(bytes)? > whole.end {
            return None;
        }
        let (first, bytes) = crate::light::fits(address - whole.start, bytes)?;
        let slot = self.light_home(heap, host, Some(&whole.buffer))?;
        crate::light::count(crate::light::Count::InPlace, 1);
        Some(([slot, first, bytes], true))
    }

    /// `ARDEN_ROOT_WINDOWS=1`: each root SRV of the title that `stage`'s
    /// shader reads at an offset the draw gives (a biased binding) is bound
    /// as the heap slot showing all of its host copy's buffer, the one
    /// `crate::light` keeps for that buffer (made once, shared between
    /// lists), and its offset in that buffer is the shader's bias. The copy
    /// is found once a frame (while no title buffer comes or goes), and its
    /// tail from the address on is brought up to date as
    /// [`State::refresh_tail`] does. A root SRV that cannot be so bound (no copy,
    /// an offset past 4 GiB, no slot) is bound as before, at a bias of its
    /// own ([`State::root_srv_table`]).
    /// `ARDEN_ROOT_WINDOWS_BIND=0` binds every one so, as before, with the
    /// same translation: `ARDEN_AB` can flip it while the title runs.
    /// shortcut: a read before the title's address reads the copy there,
    /// not zeros.
    /// With `ARDEN_PORT_ROOTS=1`, one in a region of renderer port 1 is bound
    /// as the home slot of the region's one buffer (`crate::port::Whole`,
    /// [`State::port_whole`]), its bias the address less the region's start:
    /// nothing looked up, no slot made, nothing asked brought up to date (the
    /// card reads the title's memory). The hot draws' mesh vertex streams are
    /// such root SRVs: 12-03's roots5diag counted ~7,000 a frame bound at
    /// addresses new to their list, 11 ms a frame on the list threads.
    fn root_window_binds(&mut self, list: &HostList, stage: &crate::pipeline::host::Stage, compute: bool) {
        self.root_window_binds.clear();
        if !arden_shader::emit::root_windows()
            || !crate::toggled!("ARDEN_ROOT_WINDOWS_BIND")
            || arden_shader::emit::arena_roots()
            || !crate::pipeline::host::bounded_root_srvs()
            || !stage.root_srvs.iter().any(|b| b.biased)
        {
            return;
        }
        let Some(title_heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)) else {
            return;
        };
        let Some(host) = title_heap.host() else {
            return;
        };
        let heap = std::ptr::from_ref(title_heap) as usize;
        // (The homes are `crate::light`'s, as for `light_records`.)
        self.light.begin(list, heap);
        let at = (crate::shadow::changes(), crate::frame::current());
        if self.root_windows.0 != at {
            self.root_windows.0 = at;
            self.root_windows.1.clear();
        }
        for b in stage.root_srvs.iter().filter(|b| b.biased) {
            #[cfg(feature = "diagnostics")]
            let mut mark = crate::copystat::stage_mark();
            let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(b.slot)) else {
                continue;
            };
            if crate::port::roots()
                && let Some(i) = self.port_whole(list, address)
            {
                let whole = self.port_roots.1[i].clone();
                // (A region is at most 512 MB: the bias fits.)
                if let Ok(bias) = u32::try_from(address - whole.start)
                    && let Some(index) = self.light_home(heap, host, Some(&whole.buffer))
                {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("roots.win.port", &mut mark);
                    self.root_window_binds.push((b.slot, bias, host.gpu_handle(index).ptr));
                    continue;
                }
            }
            let kept = self.root_windows.1.iter().find(|w| w.0 <= address && address < w.1).map(|w| w.2.clone());
            let s = match kept {
                Some(s) => {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("roots.win.kept", &mut mark);
                    s
                }
                None => {
                    let Some(s) = crate::shadow::find_stream(address) else {
                        continue;
                    };
                    let (start, len) = s.span();
                    if address < start || address >= start + len {
                        continue;
                    }
                    if self.root_windows.1.len() >= 64 {
                        self.root_windows.1.remove(0);
                    }
                    self.root_windows.1.push((start, start + len, s.clone()));
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("roots.win.found", &mut mark);
                    s
                }
            };
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let Ok(bias) = u32::try_from(s.gpu(address) - base) else {
                continue;
            };
            let Some(index) = self.light_home(heap, host, Some(&s.buffer)) else {
                continue;
            };
            // (The list holds the copy's buffer while it runs, as
            // `crate::light::place` does.)
            list.keep(&s.buffer);
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.win.home", &mut mark);
            // Its tail, as `refresh_tail` asks it: all of it, or with
            // `ARDEN_ROOT_TAILS=1` less what the list asked since its last
            // title write.
            s.read_by_draw();
            let key = std::sync::Arc::as_ptr(&s) as usize;
            let epoch = list.epoch();
            let low = match self.root_window_tails.get(&key) {
                Some(&(e, low, _)) if e == epoch && crate::asked_for!("ARDEN_ROOT_TAILS") => low,
                _ => u64::MAX,
            };
            let len = s.left(address).min(low.saturating_sub(address));
            if len > 0 {
                s.refresh_wide(list, address, len);
                self.root_window_tails.insert(key, (epoch, address, s.clone()));
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("roots.win.refresh", &mut mark);
            self.root_window_binds.push((b.slot, bias, host.gpu_handle(index).ptr));
        }
    }

    /// Brings a host copy up to date from `address` to its end for a root
    /// SRV table, less what an earlier tail of the list since its last
    /// title write already asked for (`root_tails`). With
    /// `ARDEN_ROOT_TAILS` unset every one is asked in full, as before.
    fn refresh_tail(&mut self, list: &HostList, s: &std::sync::Arc<crate::shadow::Shadow>, address: u64) {
        s.read_by_draw();
        let left = s.left(address);
        // (`ARDEN_AB` can flip it in one run.)
        if !crate::asked_for!("ARDEN_ROOT_TAILS") {
            s.refresh_wide(list, address, left);
            return;
        }
        let epoch = list.epoch();
        let low = match self.root_tails.get(&(std::sync::Arc::as_ptr(s) as usize)) {
            Some(&(e, low)) if e == epoch => low,
            _ => u64::MAX,
        };
        let len = left.min(low.saturating_sub(address));
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootTailAsked, left);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootTailCovered, left - len);
        if len > 0 {
            s.refresh_wide(list, address, len);
            self.root_tails.insert(std::sync::Arc::as_ptr(s) as usize, (epoch, address));
        }
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // `ARDEN_KEEP_SHOWN=3`: texture slots written since the frame's
        // pass get theirs now, before this draw reads them
        // (`HostHeap::hurry_pass`).
        if let Some(_pass) = host.hurry_pass(crate::frame::current()) {
            let _ = self.heap_textures(list, heap, host, None);
        }
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                // (`crate::winreads` counted the pass's views, one by one.)
                shadow.refresh_counted(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let pass = host.texture_pass_guard();
        let _ = self.heap_textures(list, heap, host, None);
        drop(pass);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::cores::log::note(crate::cores::log::HEAP, started.elapsed().as_micros() as u64);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`ARDEN_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`ARDEN_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let Ok(texture) = crate::resource::host_resource_for_upload(resource) else {
                            host.restore_pending_list_flip(item);
                            continue;
                        };
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.stages.iter().any(|s| bake_shader(&s.shader)) {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// The title slots a draw of the title's bake can pick textures from.
    ///
    /// The bake programs (the pack's tags `bake_pixel`, `bake_geometry`;
    /// from their native code) name no texture in a table: the skin's own
    /// texture is the heap slot at byte 0x20 of the constants at table 1,
    /// and each decoration's textures are slots named in its record of the
    /// structured buffer at table 1 (304 bytes a record), the records from
    /// the one the constants hold at 0x78 to the one at 0x7c. So: every
    /// word of the draw's constants (root and table) and of the records of
    /// its buffers that is the number of a slot holding a texture view. The
    /// records of a buffer are those the constants' words at 0x78 and 0x7c
    /// name when they make a range of a few records inside it; else its
    /// first 64 KiB. A word that is a slot number by chance costs one look
    /// at that texture's memory (and its upload if the card's copy is not
    /// what that memory holds).
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) = entry(u.slot, u.table_offset_dwords)
                    .as_ref()
                    .and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        // (Not a null view: slot 1 and others hold views of no resource,
        // which small numbers among the words name all the time; they were
        // the "failed" sources of the first runs, 588 of 3,720.)
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(|view| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Before a draw of the title's bake: every slot it can pick a texture
    /// from ([`State::bake_sources`]) shows that texture as title memory
    /// holds it now, whatever the pass over the queue got to. That pass
    /// serves due slots newest write first within a budget, refuses new
    /// host copies while the card has no room (and holds such slots back
    /// for about four seconds), and does not look at a slot it served
    /// before unless something told of a change: a bake that ran with one
    /// of its sources missed baked that slot's stand-in (another texture of
    /// the same kind, `ARDEN_KEEP_SHOWN`) or the texture's old bytes, for
    /// good. Here, a source whose host slot is not made from its present
    /// view, or whose host copy was not filled from the bytes its memory
    /// holds now (`crate::texture::unchanged`), is uploaded on `list` (the
    /// bake's own, run before the bake) whatever the card's room and the
    /// pass's budget, and published with the others in `sync`. Returns
    /// the counts for the line ([`BAKE_SOURCES`]). `ARDEN_BAKE_SOURCES=0`:
    /// not done (only the pass, as before).
    fn bring_bake_sources(
        &self,
        list: &HostList,
        p: &HostPipeline,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
    ) -> Option<[u64; BAKE_SOURCE_COUNTS]> {
        if !bake_sources_on() {
            return None;
        }
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some((view, key)) = host.prepare_texture_slot(index, handle) else { continue };
            n[1] += 1;
            let placed = crate::descriptor::host::placed_texture(&view);
            let resource = match placed.as_ref().or(Some(&view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => continue,
            };
            let mut first = 0;
            if let View::Placed(false, desc_words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(desc_words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    // Not there (yet): what the console reads there is no
                    // texture either.
                    n[6] += 1;
                    continue;
                }
            }
            let shown = host.texture_slot_made_from(index, handle);
            let had_copy = crate::resource::made_copy(resource).is_some();
            let Some(texture) = crate::resource::host_resource(resource) else {
                // The host refused it (its creation failed).
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            // A view placed in the memory of a texture the host writes, in
            // another format (`crate::resource::alias_of`): `readable`
            // copies that texture's texels into it on the host, no upload.
            // (Lighting tables read as R9G9B9E5: 6 to 13 sources a run were
            // counted as failed for want of an upload.)
            if crate::resource::is_aliased(resource) {
                readable(list, ResourceType::Srv, &view);
                n[if shown { 2 } else { 5 }] += 1;
                if !shown {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
                // A texture the host renders to, writes or copied into: its
                // contents are the host's own; the slot only has to show it.
                if shown {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if shown && crate::texture::unchanged(resource, first) {
                n[2] += 1;
                continue;
            }
            // Why it is not what the bake must read: the slot shows
            // another view; the texture has no host copy yet; its host copy
            // holds other bytes than its memory now.
            n[if !shown { 3 } else if !had_copy { 4 } else { 7 }] += 1;
            // The pass recorded its upload on this list already (with
            // `BAKING`: read exactly at submission): nothing more to do.
            if crate::texture::upload_listed(list, resource, first) {
                sync.publish.push((index, handle, key));
                continue;
            }
            let was_staged = crate::texture::is_staged(resource);
            let _ = crate::residency::take_staging_deferred();
            crate::texture::UPLOAD_STAGED.set(false);
            readable(list, ResourceType::Srv, &view);
            let why = if crate::residency::take_staging_deferred() {
                Some("its staging buffer was deferred")
            } else if crate::residency::upload_refused() {
                Some("uploads are refused for a moment after the host ran out of memory")
            } else if !crate::texture::UPLOAD_STAGED.get() {
                Some("no upload was recorded (no console layout, an XOR mode, or no staging buffer)")
            } else {
                None
            };
            if !was_staged {
                crate::texture::unstage(resource);
            }
            if let Some(why) = why {
                n[8] += 1;
                bake_source_failed(index, &view, why);
                continue;
            }
            if let Some(copy) = crate::resource::host_copy(resource) {
                sync.keep.push(copy);
            }
            sync.publish.push((index, handle, key));
        }
        Some(n)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `ARDEN_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        let bake_active = bake_ms > 0 || bake_sources_on();
        if compute || (early_ms == 0 && !bake_active) {
            return;
        }
        let is_bake = bake_active && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                // The flights in the air settled first: with `PLACED_READS` /
                // `PLACED_ORDER` a submission no longer waits for them, and
                // `bake_sources` reads the title's constants and records on
                // the CPU, which flights still in the air may be writing
                // (colour noise on skin).
                // `ARDEN_BAKE_SETTLE=0`: not.
                if bake_settle() {
                    crate::host::settle_for_fence();
                }
                crate::texture::BAKING.set(exact);
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (ARDEN_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    PASS_BUDGET.set(None);
                }
                // Whatever the pass got to: the slots this very draw picks
                // from are what title memory holds (still uploading with
                // `BAKING`, on the bake's own list).
                if let Some(n) = self.bring_bake_sources(bake_list, p, heap, host, &mut sync) {
                    note_bake_sources(frame, n);
                }
                crate::texture::BAKING.set(false);
                if bake_list.has_recorded_work() {
                    bake_list.close();
                    gpu.execute_sync_internal(bake_list);
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                for (index, handle, key) in sync.publish {
                    let _ = host.publish_uploaded_slot(index, handle, key);
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        // `ARDEN_EARLY_TEXTURES_SKIP=1` (off; with `ARDEN_AB`, on and off while the title runs): a
        // measurement, not a setting. The frame's early pass is left out, the bakes' are not, and what
        // it would have uploaded waits for the frame's own pass. Why: in `bind6diag` (2026-12-03, the
        // drive) `bind.early_textures` was 11.7 ms a frame of the list threads, nearly all of it this
        // pass's 12 ms (`ARDEN_EARLY_TEXTURES_MS`), which it spends whole while textures wait
        // (16,577 waiting, served 1.4 frames late). Whether that time is the frame's, or only moves to
        // the frame's own pass, decides whether the pass is worth taking off the list threads.
        // Measured (`bind7`, the drive, 28 phases in one run): off 23.5 fps and 285 frames over 50 ms
        // a minute, on 23.5 and 274. The pass is off the frame's critical path: left as it is. (The
        // card is the frame's limit there: our work queued on it 89 % of the frame, the title's
        // lists 26 to 41 ms of card time a frame by the card meter.)
        if crate::asked_for!("ARDEN_EARLY_TEXTURES_SKIP") {
            return;
        }
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `ARDEN_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("ARDEN_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `ARDEN_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        let _making = crate::census::making(crate::census::Maker::HeapTextures);
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("ARDEN_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        /// Marks this thread as the pass's while it runs
        /// (`crate::descriptor::IN_TEXTURE_PASS`).
        struct InPass(bool);
        impl Drop for InPass {
            fn drop(&mut self) {
                crate::descriptor::IN_TEXTURE_PASS.set(self.0);
            }
        }
        let _in_pass = InPass(crate::descriptor::IN_TEXTURE_PASS.replace(true));
        let entered = std::time::Instant::now();
        let mut memory = crate::host::host().and_then(|h| h.video_memory());
        // `ARDEN_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("ARDEN_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        if !room {
            request_idle_reclaim();
        }
        // `ARDEN_TEX_PARK=1`: card blocks are made only with room
        // (`crate::pool::park_card_room`); the bytes of whole copies let be
        // made this pass with no room (`PARK_PER_PASS`).
        let mut park_bytes = 0u64;
        if crate::pool::park_on() {
            crate::pool::park_card_room(room, memory);
            crate::pool::park_report(frame, memory);
        }
        crate::resource::quality::report(frame);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Textures made from their small levels this pass for want of room
        // (`resource::make_small`), at most `SMALL_PER_PASS`.
        let mut small_made = 0u32;
        let baking = crate::texture::BAKING.get();
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let frame_pass = !required && !baking && sync.is_none();
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("ARDEN_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let pressured = crate::residency::pressured();
        // With `ARDEN_TEXTURE_FAST_QUEUE=1`, allow time-cap / catch-up scaling
        // whenever VRAM has room and OS commit headroom is not critical (keeping
        // `prefetch_limit` on `pressured` so byte/commit admission stays conservative).
        let fast_queue = crate::descriptor::host::texture_fast_queue_on();
        let cap_pressured = if fast_queue { crate::residency::critical_commit() } else { pressured };
        let vram_budget = memory.map(|[budget, ..]| budget);
        // With `ARDEN_DUE_INDEX=1` and `ARDEN_TEXSPK_PASS_MS` set, skip the
        // queue prep and due snapshot when this frame's pass time ceiling is
        // already spent (even under catch-up scaling), while still flipping
        // views whose uploads finished.
        if crate::descriptor::host::due_index()
            && frame_pass
            && let Some(cap) = texspk_pass_ms()
            && PASS_FRAME.load(Ordering::Relaxed) == frame
        {
            let max_cap = texspk_frame_cap_ms(cap, vram_budget, room, cap_pressured, catchup && room && !cap_pressured);
            if PASS_FRAME_NANOS.load(Ordering::Relaxed) >= max_cap.saturating_mul(1_000_000) {
                before(1, || {
                    host.texture_views_remade();
                    host.texture_slots_flip();
                });
                return false;
            }
        }
        before(0, || {
            // Room again: the slots held back while the card was full are
            // due now (`full_card_pass`).
            if crate::resource::tex_residency_three() {
                // Texture residency mode 3: the textures made small for
                // want of room grow by the room eviction made (below the
                // target, which `room` does not see until the line), a
                // byte budget a frame, the most recently sampled first.
                crate::resource::tex_residency_grow(memory, frame);
                if room {
                    host.texture_slots_room(frame);
                }
            } else if room && crate::resource::tex_residency_on() {
                // Texture residency made the room: the textures made small
                // for want of room grow first, and more of them a pass,
                // then the slots held back are due.
                crate::resource::grow_small(GROW_PER_PASS_RESIDENCY);
                host.texture_slots_room(frame);
            } else if room {
                host.texture_slots_room(frame);
                // And the textures made small for want of room get their
                // levels, a part each pass (their copies are made at the
                // next pass; the queue asks for room every 32 MiB).
                crate::resource::grow_small(GROW_PER_PASS);
            } else if let Some(free) = crate::pool::texture_room().checked_sub(GROW_KEEP_FREE).filter(|&f| f > 0) {
                // No room on the card, but blocks of the texture pool that
                // are already the card's stand partly free (run lt6: 1.5 GB
                // of 4.5 GB, for minutes): copies grown there take no more
                // of it, and the small ones they replace go back there.
                crate::resource::grow_small(free.min(GROW_PER_PASS));
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            if baking {
                host.texture_slots_bake_written(frame);
            }
            host.texture_slots_short(frame);
        });
        before(1, || {
            // The slots of textures whose first level with memory (levels
            // on demand), or whose host copy for one with more levels,
            // changed since the last pass are made again from it; those
            // whose new view's upload has run are made from that.
            host.texture_views_remade();
            host.texture_slots_flip();
        });
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            before(0, || host.texture_slots_waiting(frame));
        }
        // (And what the queue knew of each, `known`: see `Tells`.)
        let (mut due, mut known, census) =
            before(2, || host.texture_slots_due_known(frame, if baking { 1 << 16 } else { 4096 }));
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            before(2, || {
                let taken: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
                static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
                let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
                let (ahead, ahead_known, _) = host.texture_slots_due_known(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
                for (slot, knew) in ahead.into_iter().zip(ahead_known) {
                    if !taken.contains(&slot.0) {
                        due.push(slot);
                        known.push(knew);
                    }
                }
            });
        }
        // Texture residency mode 2: the slots of textures back from their
        // tiny copies go first, whatever the pass's time and bytes and the
        // card's room (`urgent`); those not due yet are asked again.
        let mut urgent: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if crate::resource::tex_residency_two() && sync.is_none() {
            let wanted = crate::resource::tex_residency_urgent(host.id());
            if !wanted.is_empty() {
                let wanted_set: std::collections::HashSet<u32> = wanted.iter().copied().collect();
                let (mut first, mut first_known) = (Vec::new(), Vec::new());
                let (mut rest, mut rest_known) = (Vec::with_capacity(due.len()), Vec::with_capacity(due.len()));
                for (slot, knew) in due.drain(..).zip(known.drain(..)) {
                    if wanted_set.contains(&slot.0) && urgent.insert(slot.0) {
                        first.push(slot);
                        first_known.push(knew);
                    } else {
                        rest.push(slot);
                        rest_known.push(knew);
                    }
                }
                first.extend(rest);
                first_known.extend(rest_known);
                (due, known) = (first, first_known);
                let missed: Vec<u32> = wanted.into_iter().filter(|index| !urgent.contains(index)).collect();
                if !missed.is_empty() && crate::resource::tex_residency_three() {
                    // Mode 3: not found due (the remapping makes them due
                    // from the next frame, and a full queue may not hand
                    // them out at all): due now, and first.
                    let now = host.texture_slots_due_now(&missed, frame);
                    if !now.is_empty() {
                        let n = now.len();
                        for &(index, _) in &now {
                            urgent.insert(index);
                        }
                        let mut first: Vec<(u32, u64)> = now;
                        first.append(&mut due);
                        let mut first_known: Vec<_> = (0..n).map(|_| None).collect();
                        first_known.append(&mut known);
                        (due, known) = (first, first_known);
                    }
                    let still: Vec<u32> = missed.into_iter().filter(|index| !urgent.contains(index)).collect();
                    if !still.is_empty() {
                        crate::resource::tex_residency_urgent_again(host.id(), still);
                    }
                } else if !missed.is_empty() {
                    crate::resource::tex_residency_urgent_again(host.id(), missed);
                }
            }
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        if crate::bench::on() {
            HEAP_TEXTURES_CENSUS_PACE.store(frame.wrapping_add(1), Ordering::Release);
        }
        // Where the card's memory is, and what the due slots would need
        // (`ARDEN_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("ARDEN_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `ARDEN_TEXTURE_CATCHUP=0` keeps the plain budget.
        let catchup_active = catchup && on_time >= 1024 && room && !cap_pressured;
        let (per_frame, span) = if catchup_active { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::texture_pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        // A frame's runs of the pass (its own and the early ones, not those
        // before a bake) within `ARDEN_TEXSPK_PASS_MS` together
        // ([`texspk_pass_ms`]).
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                let cap = texspk_frame_cap_ms(cap, vram_budget, room, cap_pressured, catchup_active);
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let began = std::time::Instant::now();
        let before_loop = began.duration_since(entered).as_nanos() as u64;
        HEAP_TEXTURE_REST[7].fetch_add(before_loop, Ordering::Relaxed);
        // The frame's pass, the early one, or the one before a bake.
        let kind = match PASS_BUDGET.get() {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        HEAP_TEXTURE_PASSES[kind].fetch_add(1, Ordering::Relaxed);
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut tells = Tells { host, told: Vec::with_capacity(Tells::BATCH), rechecks: Vec::new() };
        let mut claim_cache: std::collections::VecDeque<(usize, Option<crate::descriptor::host::TextureRecheck<'_>>)> =
            std::collections::VecDeque::new();
        use crate::descriptor::host::Told;
        // Whether the host device was found gone by this pass before, and with `removed_once`
        // the slots this pass made ready and the last of them.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut reached = (0u32, 0u32);
        // Slots another run of the frame works on are passed over
        // (`ARDEN_TEX_PASS_CLAIM=1`, `crate::texture::claim`); let go
        // after `tells`, so what came of them is told first.
        let mut slot_claims = (frame_pass && crate::texture::claim::on())
            .then(|| crate::texture::claim::RunClaims::new(&crate::texture::claim::CLAIMS, std::ptr::from_ref(host) as usize));
        for pos in 0..due.len() {
            let cached_claim = if claim_cache.front().is_some_and(|&(p, _)| p == pos) {
                claim_cache.pop_front().map(|(_, c)| c)
            } else {
                None
            };
            let (index, write) = due[pos];
            let knew = known[pos];
            let at_time = began.elapsed() > span;
            let is_urgent = !urgent.is_empty() && urgent.contains(&index);
            if (at_time || SPENT.load(Ordering::Relaxed) >= bytes_at_most) && !is_urgent {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            let mark = if queue_batch() { host.texture_slot_write(index) } else { None };
            if !baking && sync.is_none() && mark == Some(0) {
                // Already left the queue (finished by a concurrent pass, read
                // through a table, made stale, or overwritten with a non-texture):
                // nothing to tell back (`TextureQueue::same` would drop it).
                continue;
            }
            if let Some(slot_claims) = slot_claims.as_mut()
                && !slot_claims.take(index)
            {
                continue;
            }
            outcome(slot_outcome::TAKEN);
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB
            // (all of the texture with `ARDEN_FULL_FINGERPRINT=1`); only
            // a changed texture is uploaded again.
            // `ARDEN_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            // The look count the upload's next look starts from ([`PAINTED`]).
            let mut looks_next = 0;
            // What the queue knew of it when the slots due were taken, while
            // its marks say it holds the write handed out still; else (or with
            // `ARDEN_QUEUE_BATCH=0`) asked now.
            let checked = match mark {
                Some(cur) if cur == write => knew,
                Some(0) => None,
                _ => rest(0, || host.texture_slot_checked(index)),
            };
            if let Some(expected @ (at, len, print, looks, uploaded)) = checked {
                // An ordinary pass can leave a recheck to another pass.
                // Bakes must record their own inputs before sampling them.
                if frame_pass && queue_batch() {
                    let claim = match cached_claim {
                        Some(claim) if mark == Some(write) && knew == Some(expected) => claim,
                        other => {
                            drop(other);
                            if claim_cache.is_empty() && mark == Some(write) && knew == Some(expected) {
                                let mut cands = Vec::with_capacity(Tells::BATCH);
                                let mut cand_pos = Vec::with_capacity(Tells::BATCH);
                                cands.push((index, write, expected));
                                cand_pos.push(pos);
                                let look_end = (pos + 1 + Tells::BATCH * 2).min(due.len());
                                for j in (pos + 1)..look_end {
                                    if cands.len() >= Tells::BATCH {
                                        break;
                                    }
                                    if let Some(exp) = known[j] {
                                        let (idx, w) = due[j];
                                        if host.texture_slot_write(idx) == Some(w) {
                                            cands.push((idx, w, exp));
                                            cand_pos.push(j);
                                        }
                                    }
                                }
                                let mut claims = host.claim_texture_rechecks(&cands, frame).into_iter();
                                let first = claims.next().flatten();
                                for (j, claim) in cand_pos.into_iter().skip(1).zip(claims) {
                                    claim_cache.push_back((j, claim));
                                }
                                first
                            } else {
                                host.claim_texture_recheck(index, write, frame, expected)
                            }
                        }
                    };
                    let Some(claim) = claim else {
                        continue;
                    };
                    tells.rechecks.push(claim);
                }
                let looked = timed(0, || crate::texture::fingerprint(at, len));
                if looked == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::UNCHANGED);
                    let next = if looks == PAINTED && painted_every() > 0 {
                        Some((painted_every(), PAINTED))
                    } else {
                        RECHECK_FRAMES.get(usize::from(looks) + 1).map(|&wait| (wait, looks + 1))
                    };
                    tells.tell(index, write, match next {
                        Some((wait, looks)) => Told::Recheck(frame + wait, (at, len), print, looks, uploaded),
                        None => Told::Done(None),
                    });
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                if painted_every() > 0 {
                    (again_in, looks_next) = (painted_every(), PAINTED);
                    painted_at(at);
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let mut placed_len = 1u64;
            let mut is_texture = false;
            let mut first_upload = false;
            // The view the slot holds now, read once for the looks below.
            let (held, held_key) = rest(1, || {
                heap.handle(index).and_then(|handle| host.prepare_texture_slot(index, handle))
                    .map_or((None, None), |(view, key)| (Some(view), Some(key)))
            });
            if let Some(View::Placed(false, resource, desc)) = &held && resource[0] != 1 {
                is_texture = true;
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                placed_len = len;
                let mapped = timed(1, || crate::texture::mapped_bytes(address as *const u8, len as usize));
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::AWAY);
                    // Streamed out: what the slot showed is let go.
                    rest(0, || host.texture_slot_gone(index));
                    tells.tell(index, write, Told::Later(frame, most));
                    continue;
                }
                rest(0, || host.texture_slot_here(index));
                there = Some(mapped);
                if mapped < len {
                    if mapped <= rest(0, || host.texture_slot_mapped(index)) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::NO_MORE);
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            } else if let Some(View::Shader(object, _)) = &held
                && let Some(len) = crate::resource::object_texture_bytes(*object as This)
            {
                placed_len = len.max(1);
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = held
                && crate::resource::buffer_bytes(object as This).is_none()
            {
                if !crate::resource::title_fills(object as This) {
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
                is_texture = true;
                placed_len = crate::resource::texture_bytes(object as This).unwrap_or(1);
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `ARDEN_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room && is_texture {
                let made = rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)));
                let has_its_texture = reupload_when_full() && made;
                if !has_its_texture {
                    // A slot with no host texture at all is the black face:
                    // `reupload_when_full` cannot help it. Admit a bounded
                    // number of first uploads just over the line, up to the
                    // hard 80% ceiling that keeps the target/buffer reserves.
                    let reserve = placed_len;
                    let visible = crate::sampled::sampled_lately(index, 120).unwrap_or(true);
                    if visible && rest(6, || crate::resource::room_for_first_upload(memory, reserve)) {
                        let has_commit = rest(6, || crate::residency::admit_texture_pass(required));
                        match first_upload_reserve(reserve, memory, has_commit) {
                            WindowAdmission::Admitted => first_upload = true,
                            WindowAdmission::Full => {}
                            WindowAdmission::CommitDeferred => {
                                served = false;
                                break;
                            }
                        }
                    }
                    // Not admitted whole: the texture is made from its small
                    // levels instead of waiting (`resource::make_small`), so
                    // its slot shows it, blurred, not the neutral texture or
                    // the texture it showed before; it grows when there is
                    // room (`resource::grow_small`).
                    // A texture evicted to its tiny copy by texture
                    // residency: that copy is made whatever the room (it
                    // is tiny), so that its slots let the whole one go.
                    // (Mode 2: one back from its tiny copy likewise, whole.)
                    let tiny = !first_upload
                        && (is_urgent || crate::resource::tex_residency_watching()
                        && match &held {
                            Some(View::Shader(object, _)) => crate::resource::tex_residency_evicted(*object as This),
                            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, resource)
                                    .is_some_and(crate::resource::tex_residency_evicted)
                            }),
                            _ => false,
                        });
                    // `ARDEN_TEX_PARK=1`: never made small. Its whole copy
                    // is made now, in a card hole or else in the PC's memory
                    // (`crate::pool::park_on`), within a pass's bytes.
                    // (The texture admitted: its bytes are weighed as the
                    // copy will have them, less what `ARDEN_TEXTURE_QUALITY`
                    // cuts.)
                    let admitted = if first_upload || tiny || !crate::pool::park_on() {
                        None
                    } else if park_bytes >= PARK_PER_PASS {
                        PARK_PASS_FULL.fetch_add(1, Ordering::Relaxed);
                        None
                    } else {
                        match &held {
                            Some(View::Shader(object, _)) => {
                                let object = *object as This;
                                rest(1, || crate::resource::park_admit(object).then_some(object))
                            }
                            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, resource).filter(|&t| crate::resource::park_admit(t))
                            }),
                            _ => None,
                        }
                    };
                    let pass_full = !first_upload && !tiny && crate::pool::park_on() && park_bytes >= PARK_PER_PASS;
                    // Nothing it could weigh, or not parkable: made all the
                    // same, never held (`PARK_THROUGH`).
                    let through = !first_upload && !tiny && crate::pool::park_on() && !pass_full && admitted.is_none();
                    if through {
                        PARK_THROUGH.fetch_add(1, Ordering::Relaxed);
                        park_bytes += placed_len;
                    }
                    let parked = admitted.is_some() || through;
                    if let Some(texture) = admitted {
                        park_bytes += crate::resource::quality::scaled_len(texture, placed_len);
                    }
                    let small = !first_upload
                        && !tiny
                        && !parked
                        && !crate::pool::park_on()
                        && if small_made >= SMALL_PER_PASS {
                            crate::resource::SMALL_WHY[7].fetch_add(1, Ordering::Relaxed);
                            false
                        } else if !crate::resource::small_room(memory) {
                            crate::resource::SMALL_WHY[8].fetch_add(1, Ordering::Relaxed);
                            false
                        } else {
                            match held {
                                Some(View::Shader(object, _)) => rest(1, || crate::resource::make_small(object as This)),
                                // A texture placed in the title's heap (what
                                // the title streams in, a face's skin among
                                // them): its resource, as `placed_texture`
                                // finds it.
                                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                    crate::resource::texture_at(address, &resource).is_some_and(crate::resource::make_small)
                                }),
                                ref other => {
                                    crate::resource::SMALL_WHY[9].fetch_add(1, Ordering::Relaxed);
                                    let kind = match other {
                                        None => 0,
                                        Some(View::Placed(false, ..)) => 1,
                                        Some(View::Unordered(..) | View::Placed(true, ..)) => 2,
                                        Some(_) => 3,
                                    };
                                    crate::resource::SMALL_NO_VIEW[kind].fetch_add(1, Ordering::Relaxed);
                                    false
                                }
                            }
                        };
                    if small {
                        small_made += 1;
                    } else if pass_full {
                        // Not held back for seconds: due again at the next
                        // pass, which lets the next bytes be made.
                        break;
                    } else if !first_upload && !tiny && !parked {
                        refused += 1;
                        SLOTS_HELD.fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::HELD);
                        if full_card_pass() {
                            // Held back for the frames of about four seconds
                            // (`most`), or until the card has room; the pass
                            // goes on, within a count that bounds one pass.
                            tells.tell(index, write, Told::Held(frame + most));
                            if refused > 1024 {
                                break;
                            }
                        } else if refused > 256 {
                            break;
                        }
                        continue;
                    }
                    let n = if first_upload { HEAP_TEXTURES_FIRST_FULL.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
                    if n == 1 || n > 0 && n.is_multiple_of(250) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            bytes = reserve,
                            "a first host texture was admitted just over the room line (black face fix)"
                        );
                    }
                } else {
                    let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(500) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            "a texture already on the card is brought up to date although the card has no room for new ones"
                        );
                    }
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !first_upload && !rest(6, || crate::residency::admit_texture_pass(required)) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            // `ARDEN_TEX_PARK=2`: a texture whose host copy was moved whole
            // likewise: the slot holds the old copy and shows it until the
            // new one's upload has run (made from this very record, so made
            // again by force then: `texture_slot_flip_moved`). Made at once,
            // it showed the new copy's piece before its bytes were in: what
            // the piece held before, another texture's (run p2-park2).
            let moved = !baking
                && !sync_bake
                && crate::pool::park_on()
                && match &held {
                    Some(View::Shader(object, _)) => crate::resource::park_moved(*object as This),
                    Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        crate::resource::texture_at(address, resource).is_some_and(crate::resource::park_moved)
                    }),
                    _ => false,
                };
            let shows_other = moved
                || !baking
                    && !sync_bake
                    && crate::resource::held_only()
                    && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && rest(1, || heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle)));
            let (view, upload_key) = timed(6, || {
                if sync_bake {
                    match heap.handle(index).and_then(|handle| host.prepare_texture_slot(index, handle)) {
                        Some((view, key)) => (Some(view), Some(key)),
                        None => (None, None),
                    }
                } else if shows_other || late {
                    // The view read at the start of this slot's turn (read
                    // again, the views' table was asked twice a slot).
                    (held, held_key)
                } else {
                    (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                }
            });
            let bake_key = if sync_bake { upload_key } else { None };
            // (`nothing`: the slot has nothing to bring up to date.)
            let at_once = |nothing: bool| {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                    shown(0, || {
                        let _ = host.mirror(index, handle, true);
                    });
                }
            };
            let placed = timed(6, || view.as_ref().and_then(crate::descriptor::host::placed_texture));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once(true);
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            };
            // `ARDEN_TEX_PARK_CHECK=1`: a slot made at once from a copy no
            // upload has filled yet is counted (the park's line).
            if !shows_other && !late && park_check() {
                crate::resource::park_check_at_once(resource);
            }
            // A view over a texture the host copied into takes its levels
            // from it first (`crate::texture::seed_later`).
            crate::texture::seed_pending(list, resource);
            let Ok(texture) = timed(5, || crate::resource::host_resource_for_upload(resource)) else {
                served = false;
                break;
            };
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = rest(6, || texture.is_some_and(crate::texture::title_written));
            if !title_fills {
                at_once(true);
                // a render target, a depth or unordered access texture: the host's own
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = rest(6, || crate::texture::is_staged(resource));
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && timed(2, || crate::texture::unchanged(resource, first));
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::SAME);
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || {
                            let _ = host.mirror(index, handle, true);
                        });
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                            shown(1, || host.texture_slot_show_after(list, index, handle, key));
                        }
                    } else {
                        at_once(false);
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = rest(2, || {
                    let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                    memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                });
                tells.tell(index, write, match memory {
                    Some((at, len, print)) => {
                        let (wait, looks) = first_look(at, again_in, looks_next);
                        Told::Recheck(frame + wait, (at, len), print, looks, frame)
                    }
                    None => Told::Done(again),
                });
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                rest(3, || {
                    crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                })
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                rest(3, || {
                    if let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                        host.texture_slot_show_ahead(job, index, handle, key);
                    }
                    if let Taken::New(job) = ahead {
                        crate::texture::ahead::send(job);
                    }
                });
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                timed(3, || readable(list, sampled.kind, view));
                crate::texture::PICKING.set(None);
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if moved && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                crate::resource::PARK_CHECK[crate::resource::CHECK_DEFERRED].fetch_add(1, Ordering::Relaxed);
                shown(2, || host.texture_slot_flip_moved(list, index, handle, key));
            } else if shows_other && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                shown(2, || host.texture_slot_flip(list, index, handle, key));
            }
            if late && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                shown(1, || host.texture_slot_show_after(list, index, handle, key));
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it. (With
            // `removed_once`, asked once after the pass's slots instead, below.)
            if removed_once() {
                reached = (reached.0 + 1, index);
            } else if !GONE.load(Ordering::Relaxed)
                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) = rest(5, || crate::texture::staged(resource, there.is_none())).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(again));
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
            let staged_fingerprint = rest(2, || {
                let memory = if again.is_none() && heap_recheck() { crate::texture::staged_memory(resource) } else { None };
                memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
            });
            rest(6, || crate::texture::unstage(resource));
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if first_upload || (room && since_asked >= 32 << 20) {
                since_asked = 0;
                // The next first-upload check and its window use this same budget sample.
                (memory, room) = rest(6, || {
                    let current = crate::host::host().and_then(|h| h.video_memory());
                    (current, crate::resource::room(current))
                });
                if crate::pool::park_on() {
                    crate::pool::park_card_room(room, memory);
                }
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            tells.tell(index, write, match staged_fingerprint {
                // Whole and uploaded: looked at again (see above).
                Some((at, len, print)) => {
                    let (wait, looks) = first_look(at, again_in, looks_next);
                    Told::Recheck(frame + wait, (at, len), print, looks, frame)
                }
                None => Told::Done(again),
            });
        }
        // Told before anything after the loop looks at the queue.
        tells.flush();
        if let Some(mut slot_claims) = slot_claims.take() {
            slot_claims.release();
            crate::texture::claim::PASSED.fetch_add(slot_claims.passed, Ordering::Relaxed);
        }
        // (`removed_once`: the device asked about once, for all the slots made ready above.)
        if reached.0 > 0
            && !GONE.load(Ordering::Relaxed)
            && let Some(why) = rest(6, crate::descriptor::host::device_removed)
        {
            GONE.store(true, Ordering::Relaxed);
            tracing::error!(
                why,
                slots = reached.0,
                last = reached.1,
                "the host device went while textures picked by index were made ready: one of this pass's slots (ARDEN_REMOVED_ONCE=0 asks after each and names the view)"
            );
            crate::host::log_removal_context();
            return false;
        }
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        // (From the two readings above: no clock read of its own, and
        // nothing with the record off.)
        if crate::bench::on() {
            TEX_PASS[0].fetch_add(before_loop.saturating_add(took), Ordering::Relaxed);
            TEX_PASS[1].fetch_add(1, Ordering::Relaxed);
        }
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if self.sky_miss_left_out(p) {
            self.zero_miss_output(list, p);
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, arden_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        note_defrag(p, Some(u64::from(x) * u64::from(y) * u64::from(z)));
        #[cfg(windows)]
        if crate::hwrt::requested()
            && let Some(s) = p.stages.first()
        {
            crate::hwrt::note_dispatch(&s.translated().host.ray_queries);
        }
        crate::tail::note(&list.list, crate::tail::Kind::Dispatch);
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        if crate::barstat::on() {
            let access = self.barstat_access(p, true);
            self.bar.dispatch(access, false);
        }
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
            && ![x, y, z].contains(&0)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        self.finish_depth_writes(list);
    }

    /// Which surfaces a dispatch of the reflections' miss program (tag `ambient:miss`) is of: its first
    /// root constant (`crate::ambient::MISS_OPAQUE`, `MISS_ALPHA`, then water's); `u32::MAX` if unknown.
    fn miss_layer(&self, p: &HostPipeline) -> u32 {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants(c)) => c.first().copied(),
                _ => None,
            })
            .unwrap_or(u32::MAX)
    }

    /// Whether this dispatch of `p` is the reflections' miss program for opaque surfaces, which
    /// is left out (`ARDEN_RAYMISS_KEEP=1`: run, as before). Without the ray-tracing structures
    /// nearly every ray the screen-space march does not resolve reaches it, and it gives each the
    /// sky's light: on floors seen at a grazing angle, a white grain the title's denoiser cannot
    /// smooth (play session 2026-11-27, the house's parquet). Left out, those rays keep what the
    /// screen-space passes found. The transparent layer's runs: left out too, glass reflections
    /// formed in squares and slow shapes (RTX 5060 Ti, 2026-12-01). Water's are kept: without
    /// them its reflections hold earlier frames' bytes.
    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*KEEP.get_or_init(|| crate::switch::on("ARDEN_RAYMISS_KEEP"))
            && p.stages.first().and_then(|s| s.shader.ambient) == Some(crate::ambient::Role::Miss)
            && crate::ambient::slots().is_some_and(|s| self.miss_layer(p) == s.miss_opaque)
    }

    /// In place of a left-out dispatch of the reflections' miss program: its
    /// output (`crate::ambient::MISS_LIGHT`) cleared to zero, so the texels
    /// the screen-space resolve does not write afterwards hold no reflection
    /// instead of earlier frames' bytes (coloured blocks and white frost on
    /// glass). `ARDEN_RAYMISS_ZERO=0`: left as it is, as before.
    fn zero_miss_output(&mut self, list: &HostList, p: &HostPipeline) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("ARDEN_RAYMISS_ZERO").is_none_or(|v| v != "0")) {
            return;
        }
        let Some(&crate::ambient::Slots { miss_light: (slot, offset), .. }) = crate::ambient::slots() else {
            return;
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return;
        };
        if !t.used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        }) {
            once!("reflections' miss program without its output at the usual place: not cleared");
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)).cloned() else {
            return;
        };
        let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else {
            return;
        };
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        let View::Unordered(resource, _, desc) = view else {
            return;
        };
        if crate::list::clear_uav_on_host(list, resource as This, desc, crate::list::ClearValues::Float([0.0; 4]), &[]) {
            once!("reflections' miss program left out: its output cleared to zero instead (ARDEN_RAYMISS_ZERO=0: not)");
        }
        // The clear set its own descriptor heaps on the list: the next bind sets the title's again.
        self.host_heaps_set = false;
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{MissNote, Role, Views};
        let Some(&crate::ambient::Slots { light, depth: depth_at, radiance, air, miss_light, miss_depth, miss_opaque, miss_alpha }) =
            crate::ambient::slots()
        else {
            return false;
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it).
        let layer = match role {
            Role::Miss => self.miss_layer(p),
            _ => 0,
        };
        // The alpha layer only with ARDEN_AMBIENT_SPECULAR_ALPHA=1: its pixels
        // are of transparent surfaces (glass, foam, wakes on water) and the
        // depth read is the opaque one behind them; outdoors on water that is
        // the bottom, the reflected direction is wrong and the estimate dark
        // (play session 2026-11-27: dark patches on a water surface).
        // On again by default (2026-11-27): those dark patches were water tiles the tile
        // list had dropped (`ARDEN_LOOPS_WAVE`), not this; without it glass in a dark room
        // mirrors the bright sky (run fix2, spectacles 75 s into the opening). `=0`: off.
        let alpha_too = !std::env::var("ARDEN_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0");
        if role == Role::Miss
            && !(layer == miss_opaque || (alpha_too && layer == miss_alpha))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        // The title resources of the shader views found, by their handle: the
        // depth the pass reads is made readable before it runs (it may still
        // be in the depth-read state the title's draws left it in).
        let found_views: std::cell::RefCell<Vec<(u64, usize)>> = std::cell::RefCell::default();
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            // A view of a texture the title placed in its memory is a placed
            // record; its host texture is the one placed_texture names (run
            // final-3: the miss program's depth and most of its textures).
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let handle = heap.gpu_handle((start + offset * 4) / 32);
            if kind == ResourceType::Srv {
                found_views.borrow_mut().push((handle.ptr, resource));
            }
            Some((desc, handle))
        };
        let at = match role {
            Role::Resolve => light,
            Role::Radiance => radiance,
            Role::Air => air,
            Role::Miss => miss_light,
        };
        // Variants of the miss program bind the rays' image and the depth at
        // other places of their tables than the one found first (run
        // final-1: 416 of 472 dispatches had "other tables"): where the
        // usual place has none, the first table entry of that kind that
        // fits (a 2D R11G11B10 image; a 2D 32-bit depth at least its size).
        // A depth-stencil texture's view of its stencil plane (formats
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of plane
        // 1) is no depth: the estimate made of it puts every point far away
        // with its normal to the camera (flat floors). Seen in the capture
        // haze2: after the _ReflectiveCaustics variant the
        // place (0,464) named object 6481's stencil plane.
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6; word 5 is
        // its levels, which run final-3 mistook for the plane.)
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => entry(ResourceType::Uav, at),
        };
        // The optional neutral probe pass has no depth dependency. It has
        // its own root signature and must also work when real depth exists.
        let neutral_view = || {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(at.0)) else { return false };
            let Some(view) = crate::descriptor::view(table + u64::from(at.1) * 4) else { return false };
            match crate::descriptor::host::placed_texture(&view).unwrap_or(view) {
                View::Unordered(_, _, words) => crate::ambient::neutral_uav(words.as_ref()),
                _ => false,
            }
        };
        if role == Role::Resolve && crate::ambient::neutral_level().is_some() && neutral_view()
            && let Some((desc, handle)) = image.as_ref()
            && crate::ambient::neutral_after(list, role, desc, *handle)
        {
            return true;
        }
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(depth_at).or_else(|| {
                let size = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(miss_depth)
                .filter(|(d, _)| {
                    image.as_ref().is_some_and(|(i, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                let half = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                // The picture's depth: twice the rays' image each way (run
                // final-4: a looser match took another depth texture, which the
                // size check then refused, "another image").
                scan(ResourceType::Srv, &|d| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    depth_like(d)
                        && matches!(
                            d.Format,
                            DXGI_FORMAT_R32_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT
                                | DXGI_FORMAT_R32G8X24_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        )
                        && half.is_some_and(|(w, h)| {
                            d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                        })
                })
            })
            .or_else(|| {
                // In the opening's cutscenes the miss program's own places hold no depth of
                // the picture (its usual place a 1x1 texture; run loops1: no stand-in for 80 s,
                // reflections of the bright sky in dark rooms and on eyes). The picture's
                // depth is still in the frame's table, at a place this program does not read
                // (capture haze2: place 752 of table 0, the depth plane of the depth-stencil
                // target; place 448 its stencil plane). So: every place of that table, the
                // depth-stencil target's depth plane first, then any 32-bit depth of that size.
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                let (w, h) = image.as_ref().map(|(d, _)| (d.Width, d.Height))?;
                let Some(Root::Table(table)) = self.roots_ref(true).first() else { return None };
                let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                    Some(m) => m.1,
                    None => self.user_value(true, 0, RootType::Table, 0),
                };
                let mut plain = None;
                for offset in (0..1600u32).step_by(8) {
                    let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else { continue };
                    if stencil_view(Some(view.clone())) {
                        continue;
                    }
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(resource, _) = view else { continue };
                    let Some(host) = crate::resource::host_resource(resource as This) else { continue };
                    // SAFETY: a live resource.
                    let d = unsafe { host.GetDesc() };
                    let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Width.abs_diff(w * 2) <= 1
                        && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                    if !fits {
                        continue;
                    }
                    let found = (d, heap.gpu_handle((start + offset * 4) / 32));
                    found_views.borrow_mut().push((found.1.ptr, resource));
                    match d.Format {
                        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                            static WIDE: AtomicU64 = AtomicU64::new(0);
                            if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                                tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                            }
                            return Some(found);
                        }
                        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(found),
                        _ => {}
                    }
                }
                plain
            }),
            Role::Radiance | Role::Air => image,
        };
        // The rays' image alone, for a miss program whose tables hold no depth
        // of the picture (`crate::ambient::without_depth`).
        let without_depth = |of: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE| {
            role == Role::Miss
                && of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && of.Format.0 == 26
                && crate::ambient::without_depth(list, &Views {
                    image,
                    depth: image,
                    size: [of.Width as u32, of.Height],
                    slices: 1,
                    depth_size: [of.Width as u32, of.Height],
                })
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            // With the image and no depth: the light around, without a
            // direction, if that is asked for.
            let bound = image.is_some_and(|(of, image)| without_depth(&of, image));
            if role == Role::Miss {
                crate::ambient::note_miss(if bound { MissNote::Bound } else { MissNote::NotReady });
                // Once per program: what its tables hold, so one run names
                // the place of the rays' image and of the depth.
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 16 && !seen.contains(&p.name) {
                    seen.push(p.name.clone());
                    let held: Vec<String> = t
                        .used
                        .iter()
                        .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                        .map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            match entry(u.kind, at) {
                                Some((d, _)) => format!(
                                    "{:?}{:?} {}x{} f{} dim{}{}",
                                    u.kind,
                                    at,
                                    d.Width,
                                    d.Height,
                                    d.Format.0,
                                    d.Dimension.0,
                                    if stencil_at(at) { " stencil" } else { "" }
                                ),
                                None => format!("{:?}{:?} -", u.kind, at),
                            }
                        })
                        .collect();
                    tracing::info!(program = %p.name, tables = %held.join("; "), "reflections stand-in: a miss program whose rays' image or depth was not found");
                }
            }
            return bound;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        // The miss program's image is of half the picture's size, its depth
        // (32-bit) of the whole.
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            // The image is the rays', the depth found is not the picture's.
            if without_depth(&of, image) {
                crate::ambient::note_miss(MissNote::Bound);
                return true;
            }
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        // The depth the pass reads (Resolve and Miss; Radiance and Air read
        // none): a shader resource, and still depth-read for the title's
        // draws that test it (D3D12 debug layer message 538 otherwise). A
        // texture that is no depth target takes the shader states only.
        let depth_title = found_views.borrow().iter().find(|(h, _)| *h == depth.ptr).map(|&(_, r)| r);
        if let Some(resource) = depth_title {
            let state = if seen.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            // The depth is read by the pass, not by the title's program
            // (a place of its tables it may not even declare): mode 2 reads
            // an aliased one only if this list shows it still holds its
            // tiles (the title's own use of it in this list, the program's
            // binding included, nothing on its pages since); else no
            // stand-in for this one (counted).
            if !list.layer_may_read(resource as This, crate::alias_rt::Site::Ambient) {
                return false;
            }
            // (The ambient pass's read: the layer's, `crate::alias_rt::Via::Layer`.)
            crate::alias_rt::layer(crate::alias_rt::Site::Ambient, || {
                crate::list::ensure_state(list, resource as This, state);
            });
        }
        let ran = crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
        });
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for (&RootViewBinding { slot, .. }, is_cbv) in stage
                .root_cbvs
                .iter()
                .map(|b| (b, true))
                .chain(stage.root_srvs.iter().chain(&stage.root_uavs).map(|b| (b, false)))
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = if is_cbv {
                        match crate::shadow::find_root_cbv(*address) {
                            Some(crate::shadow::RootCbv::Shadow(s)) => Some((s.gpu(*address), s.left(*address))),
                            _ => None,
                        }
                    } else {
                        crate::shadow::find(*address, 1).map(|s| (s.gpu(*address), s.left(*address)))
                    };
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `ARDEN_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `ARDEN_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&mut self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = clamp_scissor(RECT { left: 0, top: 0, right: 1, bottom: 1 }, self.target_bounds);
            self.host_scissors.clear();
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else {
            self.sync_scissors(list, true);
        }
    }

    /// Records the three group counts supplied by the command list.
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, groups: [u32; 3]) {
        self.window = None;
        let grid = direct_mesh_grid(groups);
        if grid.map(|(dims, _)| dims) != Some(groups) {
            once!(?groups, "mesh dispatch exceeds D3D12 grid limits");
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", groups[0], 0);
        let ran = if let Some(([x, y, z], _total)) = grid
            && mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
        {
            match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}x{y}x{z}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, _total, &self.user);
                    }
                    // SAFETY: an open list with the pipeline bound and a grid within host limits.
                    unsafe { l6.DispatchMesh(x, y, z) };
                    crate::tail::note(&list.list, crate::tail::Kind::Mesh);
                    self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    self.finish_depth_writes(list);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            }
        } else {
            false
        };
        if !ran {
            list.taint_queries();
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        // The culling programs: the title pack's tags `census:<label>`, at most 16 of them.
        static CULL: std::sync::LazyLock<Vec<&'static str>> = std::sync::LazyLock::new(|| {
            let mut labels = crate::title::census_labels();
            labels.truncate(16);
            labels
        });
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 16]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 16]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{c}={n}"))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 16];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.tags.iter().any(|t| t.strip_prefix("census:") == Some(c))) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The GPU address of a snapshot of the constant buffer the table entry
    /// `p` names, taken when the list is submitted (as a table's constant
    /// buffer is, [`State::tables`]): for its root SRV. With it, whether the
    /// table names a constant buffer there: where it names none the root SRV
    /// reads zeros, as the null view the table's slot was made read. (The
    /// port: the ported change dropped such a draw. A root SRV must be bound to
    /// something, and now that the end of the reads is known, `max_end`, it
    /// can be as many zeros.)
    fn promoted_constants(&mut self, list: &HostList, p: &arden_shader::emit::PromotedCbv, compute: bool) -> Option<(u64, bool)> {
        let named = match self.roots_ref(compute).get(usize::from(p.table_slot)) {
            Some(&Root::Table(table)) => match crate::descriptor::view(table + u64::from(p.table_offset_dwords) * 4) {
                Some(View::Constant(address, size)) => Some((address as usize, size as usize)),
                _ => None,
            },
            _ => None,
        };
        // At least what the shader reads; zeros past the buffer's own bytes
        // (the console's bounds), as a root SRV has none. (No constant
        // buffer: no bytes of it, at address 0.)
        let (key, named) = match named {
            Some((address, size)) => ((address, size, size.max(p.max_end as usize)), true),
            None => ((0, 0, (p.max_end as usize).max(4)), false),
        };
        // (The port: what was found holds while nothing changed in the list,
        // as a fresh table's readers do, [`HostList::epoch`]. A copy the
        // title records into the list writes title memory between two draws
        // of it, on the CPU at submission or on the card at its place
        // (`HostList::place_copy`): the draws behind it read other bytes at
        // the same address. The ported change kept a snapshot until the reset.)
        let epoch = list.epoch();
        if self.promoted_epoch != epoch {
            self.promoted_epoch = epoch;
            self.promoted_snapshots.clear();
        }
        if let Some(&gpu) = self.promoted_snapshots.get(&key) {
            return Some((gpu, named));
        }
        let gpu = self.promoted_snapshot(list, key.0, key.1, key.2)?;
        self.promoted_snapshots.insert(key, gpu);
        Some((gpu, named))
    }

    /// [`State::promoted_constants`]' snapshot of `size` bytes at `address`,
    /// `need` bytes long (zeros past `size`).
    fn promoted_snapshot(&self, list: &HostList, address: usize, size: usize, need: usize) -> Option<u64> {
        if size >= need {
            if let Some((buffer, gpu)) = list.place_constant(address, size) {
                list.keep(&buffer);
                return Some(gpu);
            }
            // The list's own copy of these bytes as of its submission, one
            // for every ask until it next writes title memory: what root
            // constant buffers not on 256 bytes read ([`root_view_len_at`]).
            // Filled where it lies. (The port: on this base the list keeps
            // them, `HostList::fill_scratch`, so a range asked for again
            // after the list's epoch moved for another reason than a write
            // of title memory is still not filled twice.)
            // A fill the card can do at its place in the chunk
            // (`ARDEN_CARD_STEPS`), so constants shaders of a flight write no
            // longer hold the submitting thread until the flight lands: 41 -> 3
            // ms of waits, frame -20 ms (A/B 29.11, on its author's PC).
            // `ARDEN_CBV_CARD=0`: on the CPU. (The port: the chunk the card
            // can write is one of the list's shared scratch here, which root
            // constant buffers are filled in the same way on this base,
            // `ARDEN_SCRATCH_SHARED`; the pull request gave `FillTo::Buffer`
            // its offset and its scratch chunks a mark for it.)
            return list.fill_scratch_as(address as *const u8, size as u64, crate::toggled!("ARDEN_CBV_CARD"));
        }
        let (gpu, to) = list.scratch(need as u64)?;
        // SAFETY: `need` bytes of this list's scratch, written by no one else.
        unsafe { std::ptr::write_bytes(to.add(size), 0, need - size) };
        // On the CPU, where it lies: a program that reads past its constant
        // buffer's end is the rare one. (Not `defer_fill_buffer`: it fills
        // from the buffer's start, over others' bytes; the device hung, 29.11.)
        if size > 0 {
            list.defer_fill(to, address as *const u8, size);
        }
        Some(gpu)
    }

    /// `ARDEN_TABLES_LIGHT` ([`crate::light`]): the host address of this
    /// draw's records for a stage that reads `views` through them, written
    /// into the list's scratch memory: for each view the slot of the bound
    /// view heap that shows the whole host buffer its bytes lie in, its first
    /// byte there and its bytes. `None`: no view heap is bound, or the list
    /// has no scratch memory left.
    ///
    /// What a draw does, at the street's heaviest view some 13,000 times a
    /// frame with nine views each (2026-12-01: 1.6 us a set as first made,
    /// 21 ms of the list threads a frame): it reads each view's title record
    /// and marks its title slot the draw's; then
    /// - a set whose title records the list has written a set for already is
    ///   that set again, wherever this draw's table lies
    ///   (`ARDEN_TABLES_LIGHT_SETS`): nothing more is done;
    /// - else each view is one the list knows (found once, while nothing
    ///   changes in the list that could make it stale: for the list's whole
    ///   recording if it lies in title memory in place,
    ///   `ARDEN_TABLES_LIGHT_KEEP`) or is found now, and 16 bytes a view
    ///   are written.
    fn light_records(
        &mut self,
        list: &HostList,
        views: &[arden_shader::emit::LightView],
        compute: bool,
        stage: arden_shader::HwStage,
    ) -> Option<u64> {
        use crate::light::Count;
        const VIEWS: usize = arden_shader::emit::LIGHT_VIEWS;
        // (Diagnostics, `ARDEN_LIST_CENSUS=1`: the views by what the card
        // could read through port 1, `crate::census::c`.)
        #[cfg(feature = "diagnostics")]
        let c_on = crate::census::on();
        #[cfg(feature = "diagnostics")]
        let c_stage = crate::census::c::stage_of(compute, stage);
        #[cfg(not(feature = "diagnostics"))]
        let _ = stage;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // (Diagnostics, `ARDEN_CALL_STATS=1`: the parts of a set, `light.*`.)
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let (title_heap, heap, host) = heap.and_then(|h| Some((h, std::ptr::from_ref(h) as usize, h.host()?)))?;
        self.light.begin(list, heap);
        let n = views.len().min(VIEWS);
        crate::light::count(Count::Sets, 1);
        // A view's place in its table (none: no table there), with the
        // title's slot marked this draw's to read, as a table made afresh
        // said of its slots ([`State::tables`]): without it the pass over
        // the heap's buffer views made a host view for every such slot the
        // title wrote, which nothing reads any more (three threads of it 1.5
        // processors and the frame 43 ms for 38 at the street's heaviest
        // view, 2026-12-01).
        let place = |state: &Self, v: &arden_shader::emit::LightView| {
            let handle = match state.roots_ref(compute).get(usize::from(v.table_slot)) {
                Some(&Root::Table(table)) => table.checked_add(u64::from(v.table_offset_dwords) * 4),
                _ => None,
            };
            let words = handle.and_then(crate::descriptor::record_at);
            if let Some(index) = handle.and_then(|handle| title_heap.index(handle)).filter(|&index| index < host.count()) {
                host.slot_tabled(index);
                // (`ARDEN_TABLED_STAYS=1`: and stays so while it holds this
                // record, `HostHeap::tabled_stays`.)
                if let Some([_, i, generation]) = words {
                    host.slot_tabled_as(index, u64::from(generation) << 32 | u64::from(i));
                }
            }
            (handle, words)
        };
        if crate::light::bind_same() {
            // From the stage's last set (`crate::light::Memo`): a view whose
            // title record is the one it was is the record it was.
            use crate::light::{NO_RECORD, NO_TABLE};
            let mut memo = self.light.memo(views.as_ptr() as usize, n);
            let epoch = self.light.epoch();
            let same_epoch = memo.epoch == epoch;
            let mut changed = 0u64;
            #[cfg(feature = "diagnostics")]
            let mut c_all_port = n > 0;
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("light.begin", &mut mark);
            for (i, v) in views[..n].iter().enumerate() {
                let (handle, words) = place(self, v);
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("light.place", &mut mark);
                #[cfg(feature = "diagnostics")]
                let c_class = if c_on {
                    crate::census::c::table(handle);
                    let class = crate::census::c::class(words);
                    c_all_port &= class != crate::census::c::OTHER;
                    crate::copystat::stage("light.c", &mut mark);
                    class
                } else {
                    crate::census::c::OTHER
                };
                let from = match (handle, words) {
                    (None, _) => NO_TABLE,
                    (_, None) => NO_RECORD,
                    (_, Some(words)) => u64::from(words[1]) << 32 | u64::from(words[2]),
                };
                let (was, kept) = memo.from[i];
                if was == from && (kept || same_epoch) {
                    crate::census::count(crate::census::Site::light(words), crate::census::Lies::Same);
                    #[cfg(feature = "diagnostics")]
                    if c_on {
                        crate::census::c::view(c_stage, c_class, crate::census::c::SAME);
                    }
                    continue;
                }
                changed += 1;
                let ([slot, first, bytes], kept) = self.light_record(list, heap, host, handle.unwrap_or(0), words);
                #[cfg(feature = "diagnostics")]
                if c_on {
                    crate::census::c::view(c_stage, c_class, crate::census::c::take_path());
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("light.record", &mut mark);
                memo.from[i] = (from, kept);
                memo.set[i] = [slot, first, bytes, 0];
            }
            memo.epoch = epoch;
            #[cfg(feature = "diagnostics")]
            if c_on {
                crate::census::c::set(c_stage, changed > 0, c_all_port);
            }
            let gpu = if changed == 0 && memo.gpu != 0 {
                crate::light::count(Count::SetsSame, 1);
                Some(memo.gpu)
            } else {
                crate::light::count(Count::Views, n as u64);
                crate::light::count(Count::ViewsSame, n as u64 - changed);
                let bytes = size_of_val(&memo.set[..]);
                match self.light.room(list, bytes.max(16) as u32) {
                    Some((gpu, to)) => {
                        // SAFETY: `bytes` of this list's scratch memory, written
                        // by no one else, from the stage's set.
                        unsafe { std::ptr::copy_nonoverlapping(memo.set.as_ptr().cast::<u8>(), to, bytes) };
                        memo.gpu = gpu;
                        Some(gpu)
                    }
                    // (No memory: the set written last is not this one.)
                    None => {
                        memo.gpu = 0;
                        None
                    }
                }
            };
            self.arena_ready(list, host, &memo.set[..n]);
            self.light.keep_memo(memo);
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("light.write", &mut mark);
            #[cfg(feature = "diagnostics")]
            crate::light::count(Count::Nanos, started.elapsed().as_nanos() as u64);
            return gpu;
        }
        // Each view's place and the title's record there (no table, or no
        // record of a view: none), and a hash of them all.
        let mut records = [(0u64, None::<[u32; 3]>); VIEWS];
        let mut contents = RecordHash::default();
        for (v, record) in views.iter().zip(&mut records) {
            let (handle, words) = place(self, v);
            *record = (handle.unwrap_or(0), words);
            // (A place without a table and a table's place without a view
            // are told apart: the tag of a view's record is not 0 or 1.)
            contents.add(record.1.unwrap_or([u32::from(handle.is_some()), 0, 0]));
        }
        let contents = contents.0 ^ n as u64;
        let again = if crate::light::sets_shared() { self.light.set(contents) } else { None };
        if let Some(gpu) = again {
            crate::light::count(Count::SetsAgain, 1);
            #[cfg(feature = "diagnostics")]
            crate::light::count(Count::Nanos, started.elapsed().as_nanos() as u64);
            return Some(gpu);
        }
        crate::light::count(Count::Views, n as u64);
        let mut set = [[0u32; arden_shader::emit::LIGHT_VIEW_DWORDS as usize]; VIEWS];
        // Whether nothing that changes in the list can make the set another
        // one (`crate::light::Records::begin`).
        let mut stable = true;
        #[cfg(feature = "diagnostics")]
        let mut c_all_port = n > 0;
        for (&(handle, words), out) in records[..n].iter().zip(&mut set) {
            let ([slot, first, bytes], kept) = self.light_record(list, heap, host, handle, words);
            #[cfg(feature = "diagnostics")]
            if c_on {
                crate::census::c::table((handle != 0).then_some(handle));
                let class = crate::census::c::class(words);
                c_all_port &= class != crate::census::c::OTHER;
                crate::census::c::view(c_stage, class, crate::census::c::take_path());
            }
            stable &= kept;
            *out = [slot, first, bytes, 0];
        }
        #[cfg(feature = "diagnostics")]
        if c_on {
            crate::census::c::set(c_stage, true, c_all_port);
        }
        let bytes = size_of_val(&set[..n.max(1)]);
        let (gpu, to) = self.light.room(list, bytes as u32)?;
        // SAFETY: `bytes` of this list's scratch memory, written by no one
        // else, from the records made above.
        unsafe { std::ptr::copy_nonoverlapping(set.as_ptr().cast::<u8>(), to, bytes) };
        if crate::light::sets_shared() {
            self.light.note_set(contents, gpu, stable);
        }
        self.arena_ready(list, host, &set[..n]);
        #[cfg(feature = "diagnostics")]
        crate::light::count(Count::Nanos, started.elapsed().as_nanos() as u64);
        Some(gpu)
    }

    /// With `ARDEN_ARENA_VIEWS`: the pages of title memory the records of
    /// `set` name ([`State::arena_record`]) are in the directory and current
    /// when the list runs ([`crate::memory::ready`], once a list and page;
    /// the draw's own call of it, [`State::memory_ready`], came before the
    /// records were known, and its heap's run of copies is this one). Only
    /// for a view whose first page the list has not named so: most draws
    /// take no lock.
    fn arena_ready(&self, list: &HostList, host: &crate::descriptor::host::HostHeap, set: &[[u32; 4]]) {
        if !arden_shader::emit::arena_views() {
            return;
        }
        let views: Vec<(u64, u64)> = set
            .iter()
            .filter(|r| r[2] != 0)
            .map(|r| (u64::from(r[0]) | u64::from(r[1]) << 32, u64::from(r[2])))
            .filter(|&(at, _)| list.first_use(usize::MAX - (8 << 33) - (at >> 16) as usize))
            .collect();
        if !views.is_empty() && crate::memory::ready(list, host, &[], &views, &[], &[], crate::memory::Use::Reads, None).is_none() {
            once!("title memory by address cannot be held: views read by address read zeros");
        }
    }

    /// With `ARDEN_ARENA_VIEWS`: the record of the view whose title record
    /// at `handle` is `words`: its title address (dwords 0 and 1) and its
    /// bytes, which the program reads through the directory of title memory
    /// (`arden_shader::emit::arena_views`). Nothing is looked up, refreshed
    /// or copied for it, and no slot made: a view's record is the same in
    /// every list. What cannot be read: no bytes (zeros).
    fn arena_record(&mut self, handle: u64, words: Option<[u32; 3]>) -> [u32; 3] {
        use crate::light::Count;
        let Some(words) = words else {
            crate::light::count(if handle == 0 { Count::NoTable } else { Count::NoView }, 1);
            return [0; 3];
        };
        if let Some((record, _)) = self.light.known(words) {
            crate::light::count(Count::Known, 1);
            return record;
        }
        let range = match crate::descriptor::view(handle) {
            Some(View::Constant(address, size)) => Some((address, u64::from(size))),
            Some(view) => crate::descriptor::host::buffer_range(&view),
            None => None,
        };
        let record = match range {
            Some((address, bytes)) if address != 0 && bytes != 0 => {
                // (Counted as read where it lies.)
                crate::light::count(Count::InPlace, 1);
                [address as u32, (address >> 32) as u32, bytes.min(u64::from(u32::MAX)) as u32]
            }
            _ => {
                crate::light::count(Count::NotBuffer, 1);
                [0; 3]
            }
        };
        self.light.note(words, record, true);
        record
    }

    /// [`State::light_records`]: the record of the view whose title record
    /// at `handle` is `words` (no handle: no table there; no words: no view's
    /// record), the list's known one or found now; and whether nothing that
    /// changes in the list can make it another one
    /// (`crate::light::Records::begin`). What cannot be read is a record
    /// without bytes, through a slot that reads zeros (the heap's null slot
    /// if the list has none of its own).
    fn light_record(
        &mut self,
        list: &HostList,
        heap: usize,
        host: &crate::descriptor::host::HostHeap,
        handle: u64,
        words: Option<[u32; 3]>,
    ) -> ([u32; 3], bool) {
        use crate::light::Count;
        if arden_shader::emit::arena_views() {
            return (self.arena_record(handle, words), true);
        }
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        if words.is_none() {
            crate::census::count(crate::census::Site::light(None), crate::census::Lies::None);
        }
        let found = match words {
            None if handle == 0 => Err(Count::NoTable),
            None => Err(Count::NoView),
            Some(words) => match self.light.known(words) {
                Some((record, kept)) => {
                    crate::light::count(Count::Known, 1);
                    crate::census::count(crate::census::Site::light(Some(words)), crate::census::Lies::Known);
                    #[cfg(feature = "diagnostics")]
                    crate::census::c::path(crate::census::c::KNOWN);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("light.known", &mut mark);
                    Ok((record, kept))
                }
                None => {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("light.unknown", &mut mark);
                    let began = crate::late::begin_often(crate::late::What::Placed);
                    // (Found by this thread for another list: `ARDEN_LIGHT_FOUND`.)
                    let mut ported = None;
                    let place = match crate::light::place_found(list, words) {
                        Some(place) => {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::stage("light.found", &mut mark);
                            place
                        }
                        None => {
                            let view = crate::descriptor::view(handle);
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::stage("light.view", &mut mark);
                            ported = view
                                .as_ref()
                                .filter(|_| crate::port::light())
                                .and_then(|view| self.port_light(list, heap, host, view));
                            match ported {
                                // (Not looked at: `ported` is the record.)
                                Some(_) => Err(Count::InPlace),
                                None => view.ok_or(Count::NoView).and_then(|view| crate::light::place(list, &view, Some(words))),
                            }
                        }
                    };
                    crate::late::took_often(crate::late::What::Placed, began);
                    if place.is_err() {
                        crate::census::count(crate::census::Site::light(Some(words)), crate::census::Lies::None);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("light.find", &mut mark);
                    let record = match ported {
                        Some(record) => Ok(record),
                        None => place.and_then(|place| {
                            let slot = self.light_home(heap, host, Some(&place.buffer)).ok_or(Count::NoRoom)?;
                            crate::light::count(place.kind, 1);
                            Ok(([slot, place.first, place.bytes], place.kind == Count::InPlace))
                        }),
                    };
                    // (What reads zeros is known as that too, by a record
                    // without bytes: counted here, once. No view and no
                    // buffer view are so for good.)
                    let record = record.or_else(|why| match self.light_home(heap, host, None) {
                        Some(zeros) => {
                            crate::light::count(why, 1);
                            Ok(([zeros, 0, 0], matches!(why, Count::NoView | Count::NotBuffer)))
                        }
                        None => Err(why),
                    });
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("light.home", &mut mark);
                    if let Ok((record, kept)) = record {
                        self.light.note(words, record, kept);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("light.note", &mut mark);
                    record
                }
            },
        };
        match found {
            Ok(found) => found,
            Err(why) => {
                crate::light::count(why, 1);
                let zeros = self.light_home(heap, host, None);
                // (No table, no record: so whatever changes in the list,
                // while the slot is the list's own.)
                let kept = zeros.is_some() && matches!(why, Count::NoTable | Count::NoView);
                ([zeros.unwrap_or_else(arden_shader::emit::view_heap_limit), 0, 0], kept)
            }
        }
    }

    /// [`State::light_records`]: the slot of the bound view heap (title heap
    /// `heap`, its host heap `host`) that shows all of `buffer` as raw bytes:
    /// the one every list uses for that buffer (`crate::light`'s shared
    /// homes, `ARDEN_TABLES_LIGHT_HOMES`), made here if no list has; else
    /// one of the list's own dynamic slots, made on the buffer's first use
    /// in this list. For `None`, a slot of the list's own that reads zeros.
    /// `None`: no slot is free.
    fn light_home(&mut self, heap: usize, host: &crate::descriptor::host::HostHeap, buffer: Option<&ID3D12Resource>) -> Option<u32> {
        let _making = crate::census::making(crate::census::Maker::LightHome);
        let known = match buffer {
            Some(buffer) => self.light.home(heap, host.id(), buffer),
            None => self.light.zeros(heap),
        };
        if known.is_some() {
            return known;
        }
        let index = host.dynamic(1).or_else(|| unparked_room(heap, host, 1)).or_else(|| {
            crate::host::settle_for_fence();
            host.dynamic(1)
        })?;
        match buffer {
            Some(buffer) => {
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                host.raw_at(index, buffer, 0, width);
                // (A shared home is no list's to give back: it goes when
                // none has used it for a while.)
                if !self.light.note_home(heap, host.id(), buffer, index) {
                    self.dynamic.push((heap, host.id(), index, 1));
                }
            }
            None => {
                host.null_raw_at(index);
                self.light.note_zeros(heap, index);
                self.dynamic.push((heap, host.id(), index, 1));
            }
        }
        Some(index)
    }

    /// Diagnostics, `ARDEN_BIND_CENSUS=1`: how much of this bind repeats the
    /// bind before it in the same list (same recording, draws against draws
    /// and dispatches against dispatches): the host pipeline; the root
    /// tables' addresses; the root constants; the root views; the title's
    /// records at the places the programs read through view records
    /// (`crate::light`), each told as a constant buffer's or another buffer
    /// view's; and the records of the entries left in the tables. Counted
    /// by what differs, and logged once a second ([`bind_census`]).
    #[cfg(feature = "diagnostics")]
    fn bind_census(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        let roots = self.roots_ref(compute);
        let (mut constants, mut views) = (RecordHash::default(), RecordHash::default());
        let mut tables = Vec::new();
        for (i, root) in roots.iter().enumerate() {
            match root {
                Root::Table(table) => tables.push(*table),
                Root::Constants(values) => {
                    for (k, v) in values.iter().enumerate() {
                        constants.add([i as u32, k as u32, *v]);
                    }
                }
                Root::View(address) => views.add([i as u32, *address as u32, (*address >> 32) as u32]),
                Root::None => {}
            }
        }
        let record = |slot: u8, dwords: u32| match roots.get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::record_at(table + u64::from(dwords) * 4),
            _ => None,
        };
        let mut light = Vec::new();
        let mut textures = RecordHash::default();
        for stage in &p.stages {
            let t = stage.translated();
            for v in &t.host.light_views {
                let words = record(v.table_slot, v.table_offset_dwords).unwrap_or([0; 3]);
                // (A constant buffer's record says so in its kind bits.)
                light.push((u64::from(words[1]) << 32 | u64::from(words[2]), words[2] >> 30 == 1));
            }
            for &(g, e) in &t.tables.direct {
                let u = &t.tables.groups[g].entries[e];
                textures.add(record(u.slot, u.table_offset_dwords).unwrap_or([0; 3]));
            }
        }
        let now = BindPrint {
            list: (list.recording(), compute),
            pipeline: p.pso.as_raw() as usize,
            tables,
            words: [constants.0, views.0, textures.0],
            light,
        };
        bind_census(self.bind_print.as_ref(), &now);
        self.bind_print = Some(now);
    }

    /// `ARDEN_TABLES_LIGHT_SAME`: a hash of what `table` holds for the
    /// program of `group` ([`TableGroup::whole`]): the records of its slots,
    /// those the program names whatever they are, the others unless they
    /// name a constant buffer or a buffer view by themselves
    /// (`crate::descriptor::names_buffer`: another stage's, or this one's
    /// read through its records; they are no part of what this program reads
    /// of the table's slots, and they differ from draw to draw). `None`: not
    /// a table of the bound view heap whose slots the host has.
    /// `ARDEN_ARENA_TABLES` ([`crate::arena_tables`]): whether the entries of `group` at `table`
    /// are such that [`State::table_entry`] would do nothing for them again now: each host slot shows
    /// its record and stays so ([`crate::descriptor::host::HostHeap::shows_record`]), shows no window taken
    /// over, and each view is known readable at the list's ready epoch for `tested` ([`READY_VIEWS`]).
    fn settled(&self, list: &HostList, group: &TableGroup, table: u64, tested: usize) -> bool {
        let epoch = list.ready_epoch();
        group.entries.iter().all(|u| {
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(handle) else {
                return false;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
                return false;
            };
            let Some([_, i, generation]) = crate::descriptor::record_at(handle) else {
                return false;
            };
            let key = u64::from(generation) << 32 | u64::from(i);
            host.shows_record(index, key)
                && !host.shows_taken_over(index)
                && ready_view(list_at(list), epoch, (key, ready_kind(u.kind), tested)).is_some()
        })
    }

    fn table_contents(&self, group: &TableGroup, table: u64) -> Option<u64> {
        let heap = self.heap_of(table)?;
        if heap.samplers() || !(table - heap.start).is_multiple_of(32) {
            return None;
        }
        let host = heap.host()?;
        heap.index(table).filter(|first| first + group.whole <= host.count())?;
        let mut contents = RecordHash::default();
        for k in 0..group.whole {
            // SAFETY: a descriptor slot in title memory, inside the heap.
            let words = unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() };
            let read = group.entry(k).is_some() || !crate::descriptor::names_buffer(words);
            contents.add(if read { words } else { [0, 0, k] });
        }
        Some(contents.0)
    }

    /// `ARDEN_TABLES_LIGHT_SAME`: where a draw reads the views of `table`
    /// (bytes into the view heap), if the list brought another table of the
    /// same `contents` up to date for the same reader in this recording: that
    /// table's own slots.
    ///
    /// Why: with light tables what is left of a table is its textures, and
    /// the title writes them into a table of its own for every draw: 19,326
    /// tables a frame of which some 250 differ, each entry a slot of the
    /// host's to bring up to date at its new place (`State::table_entry`:
    /// tables.direct 22.4 ms a frame at the street's heaviest view,
    /// 2026-12-01, and no less with the views known ready by their records).
    /// The program does not care where its table lies: its user data says
    /// where, as it did when the table was made afresh in dynamic slots. So
    /// the first table of a kind is brought up to date as before and noted
    /// ([`State::note_same_table`]), and a later one whose slots hold the
    /// same records is read at the first one's place, with nothing made.
    ///
    /// What it rests on:
    /// - the first table's slots hold their records until the list runs: the
    ///   title's own draw of that table needs the same, and the records are
    ///   compared again here, at each draw that reads them;
    /// - the same slots are the same views over the whole range the table had
    ///   when it was made afresh (`TableGroup::whole`), so an entry the
    ///   program reads past the one it names (an array) is the same too;
    /// - what the views show is readable at this epoch: made so when the
    ///   table was noted, and made so again here after the list changed
    ///   ([`State::table_readable`]).
    ///
    /// What differs: this table's own slots are marked the draw's but their
    /// host slots are not made, so a program that picked one of them by a
    /// computed index would read what the slot showed before.
    fn same_table(&mut self, list: &HostList, group: &TableGroup, table: u64, contents: u64) -> Option<u32> {
        let recording = list.recording();
        if self.same_tables.0 != recording {
            self.same_tables.0 = recording;
            self.same_tables.1.clear();
        }
        let key = same_table_key(group, contents);
        let &(first, first_heap, epoch, depth) = self.same_tables.1.get(&key)?;
        let heap = self.heap_of(table)?;
        if first_heap != std::ptr::from_ref(heap) as usize || (first != table && self.table_contents(group, first) != Some(contents)) {
            return None;
        }
        let depth = if epoch == list.ready_epoch() {
            depth
        } else {
            let depth = self.table_readable(list, group, first)?;
            self.same_tables.1.insert(key, (first, first_heap, list.ready_epoch(), depth));
            depth
        };
        if depth {
            TESTED_DEPTH.set((TESTED_DEPTH.get().0, true));
        }
        // This table's own slots are the draw's, as if it had read them.
        let (host, own) = (heap.host()?, heap.index(table)?);
        for u in &group.entries {
            let index = own + u.table_offset_dwords / 8;
            if u.dwords == 8 {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
        Some(heap.index(first)? * 32)
    }

    /// [`State::same_table`]: the entries of `group` at `table` were brought
    /// up to date by this draw; if what each of them shows is known readable
    /// at this epoch (not one whose texture was left for later), the table
    /// is the one later draws of the same contents read.
    fn note_same_table(&mut self, list: &HostList, group: &TableGroup, table: u64, contents: u64) {
        let epoch = list.ready_epoch();
        let mut depth = false;
        for u in &group.entries {
            let ready = crate::descriptor::record_at(table + u64::from(u.table_offset_dwords) * 4)
                .and_then(|[_, i, generation]| ready_view(list_at(list), epoch, (u64::from(generation) << 32 | u64::from(i), ready_kind(u.kind), TESTED_DEPTH.get().0)));
            match ready {
                Some(read_depth) => depth |= read_depth,
                None => return,
            }
        }
        let Some(heap) = self.heap_of(table) else {
            return;
        };
        if self.same_tables.0 == list.recording() {
            self.same_tables.1.insert(same_table_key(group, contents), (table, std::ptr::from_ref(heap) as usize, epoch, depth));
        }
    }

    /// [`State::same_table`]: what the entries of `group` at `table` show is
    /// made readable for this epoch (each view once, [`READY_VIEWS`]), and
    /// whether that read the tested depth target; `None` if one of them
    /// cannot be now.
    fn table_readable(&self, list: &HostList, group: &TableGroup, table: u64) -> Option<bool> {
        let mut depth = false;
        for u in &group.entries {
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let [_, i, generation] = crate::descriptor::record_at(handle)?;
            let key = (u64::from(generation) << 32 | u64::from(i), ready_kind(u.kind), TESTED_DEPTH.get().0);
            depth |= match ready_view(list_at(list), list.ready_epoch(), key) {
                Some(depth) => depth,
                None => made_readable(list, u.kind, key, &crate::descriptor::view(handle)?)?,
            };
        }
        Some(depth)
    }

    fn table_entry(
        &self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        flusher: &mut Option<crate::descriptor::host::QueueFlusher<'static>>,
        last_heap: &mut Option<&'static crate::descriptor::Heap>,
    ) -> u8 {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return 0;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        // (`ARDEN_ARENA_DIRECT`: the heap of the entry before, if it holds this one: a table's
        // entries lie in one heap. Else looked for among the bound ones, as without.)
        let heap = match *last_heap {
            Some(h) if crate::arena_tables::direct_lean() && h.index(handle).is_some() => h,
            _ => {
                let Some(heap) = self.heap_of(handle) else {
                    return 0;
                };
                *last_heap = Some(heap);
                heap
            }
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return 0;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TableEntries, 1);
        // The same entry brought up to date in this list for the same
        // reader, with nothing changed in the list since: done already.
        // (`ARDEN_TABLES_LIGHT_READY` in its place: there a view is known by
        // its record, whichever table holds it, see below. This one knows an
        // entry by its place too, and looks through all it has for each.)
        // (With `ARDEN_DRAW_CACHES` shader resources so too without light
        // tables, unless `ARDEN_TABLE_SAME` knows them by their place.)
        let ready = u.kind != ResourceType::Uav
            && (ready_views() || u.kind == ResourceType::Srv && draw_caches() && !table_same());
        let key: Option<SameEntry> = (!ready && table_same() && u.kind != ResourceType::Uav).then(|| {
            // SAFETY: a descriptor slot in title memory.
            let record = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            (handle, std::ptr::from_ref(heap) as usize, u.kind, record, TESTED_DEPTH.get().0)
        });
        if let Some(key) = &key {
            let epoch = list.ready_epoch();
            let known = SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
                if *at != epoch {
                    *at = epoch;
                    seen.clear();
                }
                seen.iter().find(|(k, _)| k == key).map(|&(_, depth)| depth)
            });
            if let Some(depth) = known {
                if depth {
                    TESTED_DEPTH.set((key.4, true));
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TableEntriesSame, 1);
                return 0;
            }
        }
        // `ARDEN_ARENA_QUICK` (`crate::arena_tables::quick`): an entry whose slot shows its record
        // already, whose view still exists and is known readable at this epoch is what the way below
        // finds with nothing to do but the slot's stamp; that, without the view (the views' lock and
        // a copy of it) and without a flusher.
        if ready
            && key.is_none()
            && crate::arena_tables::quick()
            && let Some([_, i, generation]) = crate::descriptor::record_at(handle)
        {
            let record = u64::from(generation) << 32 | u64::from(i);
            let tested = TESTED_DEPTH.get().0;
            if let Some(texture) = host.shows_record_texture(index, record)
                && crate::descriptor::live(i, generation)
                && (texture || !host.shows_taken_over_lean(index))
                && let Some(depth) = ready_view(list_at(list), list.ready_epoch(), (record, ready_kind(u.kind), tested))
            {
                if crate::arena_tables::counting() {
                    crate::arena_tables::entry(Some(false));
                }
                if depth {
                    TESTED_DEPTH.set((tested, true));
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TableEntriesSame, 1);
                if texture {
                    host.texture_slot_tabled(index, true);
                } else {
                    host.slot_tabled(index);
                }
                #[cfg(test)]
                crate::arena_tables::QUICK_HITS.set(crate::arena_tables::QUICK_HITS.get() + 1);
                return 0;
            }
        }
        let depth_before = TESTED_DEPTH.get();
        if key.is_some() {
            TESTED_DEPTH.set((depth_before.0, false));
        }
        if !flusher.as_ref().is_some_and(|f| f.same_host(host)) {
            *flusher = Some(crate::descriptor::host::QueueFlusher::new(host));
        }
        let batch = flusher.as_mut().expect("flusher initialized");
        // (Inside `tables.direct`, with `ARDEN_CALL_STATS=1`: the slot brought up to date, the view
        // made readable, the rest; for `crate::arena_tables`.)
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mirrored = batch.mirror_tabled(index, handle);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("direct.mirror", &mut mark);
        if crate::arena_tables::counting() {
            crate::arena_tables::entry(mirrored.as_ref().map(|&(_, made)| made));
        }
        // (What work this entry did, `crate::arena_tables`' kinds: for `ARDEN_ARENA_TABLES`' check
        // of what it skips.)
        let mut worked = if mirrored.as_ref().is_some_and(|&(_, made)| made) { crate::arena_tables::MADE } else { 0 };
        if let Some((mut view, mut already_tabled)) = mirrored {
            // A slot made on a window a longer one took the place of is made
            // again on the longer one here, as the pass over the heap does
            // for the slots it looks at (`crate::shadow::grow`): the pass
            // leaves a draw's table to the draw, and the slot would show the
            // shorter window until the title wrote it again, while root
            // views, vertex buffers and the slots made since use the longer
            // one. What shaders write through the one is in the other only
            // after the copy back and a refresh: a frame late.
            // (`ARDEN_ARENA_DIRECT`, `crate::arena_tables::direct_lean`: a texture's view keeps a
            // texture, never a window; others are looked for by address.)
            let taken_over = if crate::arena_tables::direct_lean() {
                !crate::descriptor::host::is_texture_view(&view) && host.shows_taken_over_lean(index)
            } else {
                host.shows_taken_over(index)
            };
            if taken_over {
                host.make_again(index);
                match batch.mirror_tabled(index, handle) {
                    Some((again, tabled)) => {
                        view = again;
                        already_tabled = tabled;
                    }
                    None => return worked | crate::arena_tables::AGAIN,
                }
                crate::shadow::GROWN[2].fetch_add(1, Ordering::Relaxed);
                worked |= crate::arena_tables::AGAIN;
            }
            // With light tables what is left of a table is its textures, and
            // the title writes them into a table of its own for every draw:
            // 20,000 tables a frame of some 250 that differ (2026-12-01, the
            // street's heaviest view; tables.direct 21 ms a frame). The
            // table's own slot is this draw's to bring up to date, above:
            // its shaders read it there, and so may one that picks it by
            // index. But what the view shows (a texture's state for this
            // reader, its levels, a copy's range) the list made readable
            // when it first met the same record read the same way, at
            // whichever table, and nothing changed in the list since
            // (`ARDEN_TABLES_LIGHT_READY`, [`READY_VIEWS`]). Not a view
            // whose texture was left for later for want of room: that one
            // is asked for again.
            let known = match (ready, crate::descriptor::record_at(handle)) {
                (true, Some([_, i, generation])) => Some((u64::from(generation) << 32 | u64::from(i), ready_kind(u.kind), TESTED_DEPTH.get().0)),
                _ => None,
            };
            let epoch = list.ready_epoch();
            let was_ready = known.and_then(|key| ready_view(list_at(list), epoch, key));
            match (known, was_ready) {
                (_, Some(depth)) => {
                    if depth {
                        TESTED_DEPTH.set((TESTED_DEPTH.get().0, true));
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TableEntriesSame, 1);
                }
                (Some(key), None) => {
                    worked |= if crate::alias_rt::slot_idle(index) { crate::arena_tables::IDLE } else { crate::arena_tables::MISS };
                    // Read through slot `index` of the title's heap (main's `crate::alias_rt::in_slot`):
                    // with the sampled marks on, a slot no shader sampled lately is no read there.
                    // Such a first reading is not remembered as the list's, so that the next one,
                    // through a slot that is sampled, is told to it.
                    if crate::alias_rt::slot_idle(index) {
                        crate::alias_rt::in_slot(index, || readable(list, u.kind, &view));
                    } else {
                        let _ = crate::alias_rt::in_slot(index, || made_readable(list, u.kind, key, &view));
                    }
                }
                (None, None) => {
                    worked |= crate::arena_tables::PLAIN;
                    crate::alias_rt::in_slot(index, || readable(list, u.kind, &view));
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("direct.ready", &mut mark);
            // Up to date by this draw: not the texture pass's to make.
            if !already_tabled {
                if crate::descriptor::host::is_texture_view(&view) {
                    host.texture_slot_tabled(index, true);
                } else {
                    host.slot_tabled(index);
                }
            }
            if let Some(key) = key {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                // (The epoch as it is now: what this entry changed itself it
                // need not do again.)
                let epoch = list.ready_epoch();
                SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
                    if *at != epoch {
                        *at = epoch;
                        seen.clear();
                    }
                    if seen.len() < 256 {
                        seen.push((key, depth));
                    }
                });
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("direct.after", &mut mark);
        } else if key.is_some() {
            TESTED_DEPTH.set(depth_before);
        }
        worked
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        // A program that reads nothing through a table (with light tables:
        // one whose tables held buffer views alone): nothing to look at.
        if plan.groups.is_empty() {
            return Few::default();
        }
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("tables.check", &mut mark);
        let mut made = Few::default();
        // `ARDEN_TABLES_LIGHT_SAME` ([`State::same_table`]): a table whose
        // views the list brought up to date already at another table is read
        // there; one met for the first time is noted once its entries are.
        let mut again = [0u64; 4];
        let mut met: Few<(usize, u64, u64), 4> = Few::default();
        if tables_again() {
            for (g, group) in plan.groups.iter().enumerate() {
                if group.whole == 0 || selected_slot(&fresh, group.slot) {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
                    continue;
                };
                let Some(contents) = self.table_contents(group, table) else {
                    continue;
                };
                match self.same_table(list, group, table, contents) {
                    Some(offset) => {
                        made.push((group.slot, offset));
                        again[usize::from(group.slot / 64)] |= 1u64 << (group.slot % 64);
                        crate::light::count(crate::light::Count::TablesSame, 1);
                        #[cfg(test)]
                        {
                            self.tables_again += 1;
                        }
                    }
                    None => met.push((g, table, contents)),
                }
            }
        }
        // `ARDEN_ARENA_TABLES` ([`crate::arena_tables`]): a table read in place that this list
        // brought up to date already for the same program, with the same records, in this epoch and
        // frame, is not looked at again.
        let memo = crate::arena_tables::on() && ready_views() && !plan.direct.is_empty();
        let mut skipped = [0u64; 4];
        let mut checked = [0u64; 4];
        let mut to_note: Few<(usize, u64), 8> = Few::default();
        if memo {
            let now = (list.recording(), list.ready_epoch(), crate::frame::current(), crate::shadow::taken_over_since());
            if self.table_memo.0 != now {
                self.table_memo.0 = now;
                self.table_memo.1.clear();
            }
            let reader = std::ptr::from_ref(plan) as usize;
            let tested = TESTED_DEPTH.get().0;
            for (g, group) in plan.groups.iter().enumerate() {
                let slot = group.slot;
                if group.has_uav || selected_slot(&fresh, slot) || selected_slot(&again, slot) {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    continue;
                };
                // (Its slots in a heap of the list's: the records are read below.)
                if self.heap_of(table).is_none_or(|heap| heap.index(table + u64::from(group.max_dword) * 4).is_none()) {
                    continue;
                }
                let contents = named_contents(group, table);
                match self.table_memo.1.get(&(table, reader, g, tested)) {
                    Some(&(known, depth)) if known == contents => {
                        if crate::arena_tables::check_this() {
                            checked[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                            to_note.push((g, contents));
                        } else {
                            skipped[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                            if depth {
                                TESTED_DEPTH.set((tested, true));
                            }
                            crate::arena_tables::skipped();
                            #[cfg(test)]
                            {
                                self.tables_memo_skipped += 1;
                            }
                        }
                    }
                    _ => to_note.push((g, contents)),
                }
            }
        }
        {
            let mut flusher: Option<crate::descriptor::host::QueueFlusher<'static>> = None;
            let mut last_heap: Option<&'static crate::descriptor::Heap> = None;
            // (By root parameter: the kinds of work its entries did, `crate::arena_tables::MADE` and on.)
            let mut worked = [0u8; 256];
            let mut depths = [0u64; 4];
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                let slot = group.slot;
                if selected_slot(&fresh, slot) || selected_slot(&again, slot) || selected_slot(&skipped, slot) {
                    continue;
                }
                if !memo {
                    self.table_entry(list, &group.entries[e], compute, &mut flusher, &mut last_heap);
                    continue;
                }
                // (What this group's entries did, and whether they read the tested depth target.)
                let before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((before.0, false));
                let state_before = list.epoch();
                let mut did = self.table_entry(list, &group.entries[e], compute, &mut flusher, &mut last_heap);
                // (The list's state changed: a barrier recorded, a texture first used, a copy refreshed.)
                if list.epoch() != state_before {
                    did |= crate::arena_tables::STATE;
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((before.0, before.1 || depth));
                worked[usize::from(slot)] |= did;
                if depth {
                    depths[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                }
            }
            if memo {
                // (The epoch as it is now: what these entries changed themselves they need not do
                // again.)
                let now = (list.recording(), list.ready_epoch(), crate::frame::current(), crate::shadow::taken_over_since());
                if self.table_memo.0 != now || self.table_memo.1.len() >= TABLE_MEMO_MOST {
                    self.table_memo.0 = now;
                    self.table_memo.1.clear();
                }
                let reader = std::ptr::from_ref(plan) as usize;
                let tested = TESTED_DEPTH.get().0;
                for &(g, contents) in to_note.iter() {
                    let slot = plan.groups[g].slot;
                    let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                        continue;
                    };
                    let bit = 1u64 << (slot % 64);
                    if checked[usize::from(slot / 64)] & bit != 0 {
                        crate::arena_tables::checked(worked[usize::from(slot)]);
                    }
                    // Kept only if what the old way finds next time is nothing to do: each slot shows
                    // its record for good (not a stand-in, not left for later) and each view is known
                    // readable at this epoch (not one left for want of room, nor one read through a
                    // slot no shader sampled lately: those are asked again by every draw).
                    if !self.settled(list, &plan.groups[g], table, tested) {
                        crate::arena_tables::unsettled();
                        continue;
                    }
                    let depth = depths[usize::from(slot / 64)] & bit != 0;
                    self.table_memo.1.insert((table, reader, g, tested), (contents, depth));
                }
            }
        }
        for &(g, table, contents) in met.iter() {
            self.note_same_table(list, &plan.groups[g], table, contents);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("tables.direct", &mut mark);
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Few<u32, 16> = Few::default();
            for index in &group.indexed {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
            }
            if selected.len() > 1 {
                selected.sort_unstable();
                selected.dedup();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = ReadyReader {
                plan: std::ptr::from_ref(plan) as usize,
                tested_depth: TESTED_DEPTH.get().0,
                direct_len: plan.direct.len() as u32,
                stores: STORES.get(),
                depth: false,
            };
            let heap_key = (std::ptr::from_ref(heap) as usize, key);
            if shared_tables()
                && !self.fresh_tables.contains_key(&key)
                && let Some(first) = SharedTables::find(heap_key, host.id())
            {
                // Another list made it this frame, with no constant views in
                // it: its slots are used as they are, brought up to date for
                // this list's draw below.
                self.shared.push((heap_key.0, host.id(), first));
                self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("tables.key", &mut mark);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once && let Some(depth) = known.find_ready(list.ready_epoch(), &reader) {
                    if depth {
                        TESTED_DEPTH.set((reader.tested_depth, true));
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("tables.hit", &mut mark);
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let caches = draw_caches();
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    // (A shader resource this list brought up to date
                    // already, wherever its record lies: `ARDEN_DRAW_CACHES`.)
                    if caches
                        && u.kind == ResourceType::Srv
                        && let Some([_, i, generation]) = crate::descriptor::record_at(handle)
                    {
                        let key = (u64::from(generation) << 32 | u64::from(i), ready_kind(u.kind), depth_before.0);
                        match ready_view(list_at(list), list.ready_epoch(), key) {
                            Some(depth) => {
                                if depth {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                            }
                            None => {
                                if let Some(view) = crate::descriptor::view(handle) {
                                    let _ = made_readable(list, u.kind, key, &view);
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for &k in selected.iter() {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    known.note_ready(list.ready_epoch(), reader, depth);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("tables.hit", &mut mark);
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n).or_else(|| unparked_room(heap_key.0, host, n)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(n)
            }) else {
                // No room, but another list made a table of the same
                // records this frame at another table: the draw reads that
                // run, and this table's title slots are marked a table's as
                // a made one's are.
                if shared_tables()
                    && same_tables()
                    && let Some(first) = SharedTables::find_same(heap_key.0, host.id(), n, key.2)
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::FreshSameUsed, 1);
                        crate::copystat::add(crate::copystat::C::FreshSameUsedSlots, u64::from(n));
                    }
                    self.shared.push((heap_key.0, host.id(), first));
                    self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
                    for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some(view) = crate::descriptor::view(handle) {
                            readable(list, u.kind, &view);
                        }
                    }
                    for &k in selected.iter() {
                        if group.entry(k).is_some() {
                            continue;
                        }
                        let handle = table + u64::from(k) * 32;
                        if let Some(view) = crate::descriptor::view(handle)
                            && let Some(kind) = view_kind(&view)
                        {
                            readable(list, kind, &view);
                        }
                    }
                    if let Some(title) = heap.index(table).filter(|first| first + n <= host.count()) {
                        for k in 0..n {
                            let read = group.entry(k).is_some() || selected.binary_search(&k).is_ok();
                            if n <= 64 || group.entry(k).is_some() {
                                host.slot_tabled(title + k);
                            }
                            let at = table + u64::from(k) * 32;
                            if let Some(view) = crate::descriptor::view(at)
                                && crate::descriptor::host::is_texture_view(&view)
                            {
                                host.texture_slot_tabled(title + k, read);
                                if read {
                                    host.mirror_after(list, title + k, at);
                                }
                            }
                        }
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                // The draw must not run with the title's own offsets
                // (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            // A constant view's bytes are this list's (copied at its
            // submission), so a table holding one is not shared.
            let mut constants = false;
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let card_table = CARD_TABLE.get();
            // The list holds what this table's buffer views show, and nulls
            // its slots before it gives them back; such a table is the
            // list's alone, never shared (`ARDEN_LIST_HOLDS`).
            let holds = list_views && crate::descriptor::host::list_holds();
            if holds {
                self.nulled.push((heap_key.0, host.id(), first, n));
            }
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A small placed buffer the shader reads, from its copy on
                // the card. The copy is this list's: the table is not shared.
                if card_table
                    && group.entry(k).is_some_and(|u| u.kind == ResourceType::Srv)
                    && let Some(view @ View::Placed(false, ..)) = crate::descriptor::view(table + u64::from(k) * 32)
                    && let Some((start, len, element)) = crate::descriptor::host::placed_buffer_bytes(&view)
                    && let Some(shadow) = crate::shadow::find(start, len)
                    && let Some((ring, at)) = list.card_copy(&shadow, start, len, element)
                    && host.placed_copy_at(index, &view, &ring, at)
                {
                    readable(list, ResourceType::Srv, &view);
                    constants = true;
                    continue;
                }
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(mut listed) = host.make_listed(recording, words, index, holds.then_some(&mut self.held))
                {
                    let kind = group
                        .entry(k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        if kind == ResourceType::Srv && listed.ready.0 == list.ready_epoch() && listed.ready.1 == tested.0 {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            let _ = crate::residency::take_staging_deferred();
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, &view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                                listed.ready = (list.ready_epoch(), tested.0, depth);
                            }
                        }
                    }
                    // (Told once per record and recording; with
                    // `ARDEN_TABLED_REREAD=1` also of a slot the queue
                    // holds again since: written after its first read.)
                    if let Some(title) = title_first
                        && listed.texture
                        && (listed.tabled != Some((title + k, kind.is_some()))
                            || (crate::descriptor::host::tabled_reread()
                                && kind.is_some()
                                && host.texture_slot_queued(title + k)))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        constants = true;
                        // In its section's copy on the card
                        // (`ARDEN_ARENA_MEMORY=1`): nothing is copied here.
                        if let Some((buffer, first)) = crate::arena_memory::constant(address, u64::from(size)) {
                            // SAFETY: a live buffer.
                            let gpu = unsafe { buffer.GetGPUVirtualAddress() } + first;
                            if host.constant_raw_at(index, &buffer, gpu, size) {
                                continue;
                            }
                        }
                        // Renderer port 5: title memory in place is the
                        // card's to read where it is; nothing is copied.
                        if crate::port_cbv::in_place_on() {
                            match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                Some(shadow) => {
                                    if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                                        crate::port_cbv::in_place(size);
                                        continue;
                                    }
                                    crate::port_cbv::copied(false);
                                }
                                None => crate::port_cbv::copied(true),
                            }
                        }
                        if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                            host.constant_at(index, &buffer, gpu, size);
                            continue;
                        }
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        let Some((buffer, gpu)) = list.constants_held(address as *const u8, u64::from(size), slot) else {
                            host.make_null(index);
                            continue;
                        };
                        host.constant_at(index, &buffer, gpu, size);
                    }
                    Some(view) => {
                        let made = host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // Not made: the neutral texture, unless
                        // `ARDEN_NO_NEUTRAL` makes it now that its upload
                        // is in this list, or shows its tiny copy.
                        if !made && crate::descriptor::host::is_texture_view(&view) {
                            host.table_slot_unmade(index, &view, kind.is_some());
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if shared_tables() && !constants && !holds {
                SharedTables::add(heap_key, host.id(), first, n);
                self.shared.push((heap_key.0, host.id(), first));
            } else {
                self.dynamic.push((heap_key.0, host.id(), first, n));
            }
            #[cfg(feature = "diagnostics")]
            if table_census_on() {
                table_census(table, n);
            }
            // `ARDEN_TABLES_LIGHT`: what the records left to the tables.
            #[cfg(feature = "diagnostics")]
            if crate::light::on() {
                use crate::light::Count;
                let buffers = (0..n)
                    .filter_map(|k| crate::descriptor::view(table + u64::from(k) * 32))
                    .filter(|v| matches!(v, View::Constant(..)) || crate::descriptor::host::buffer_range(v).is_some())
                    .count();
                crate::light::count(Count::Fresh, 1);
                crate::light::count(Count::FreshConstants, u64::from(group.has_cbv));
                crate::light::count(Count::FreshSlots, u64::from(n));
                crate::light::count(Count::FreshBufferSlots, buffers as u64);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("tables.new", &mut mark);
            made.push((slot, first * 32));
        }
        if crate::arena_tables::counting() {
            self.note_rewrites(plan, compute, &fresh, &again);
        }
        made
    }

    /// `ARDEN_TABLE_REWRITES=1`: the tables this draw reads, as the title's records are now, for the
    /// count at submission and landing (`crate::arena_tables`). Slots a shader picks by a root constant
    /// are not among those named.
    fn note_rewrites(&mut self, plan: &TablePlan, compute: bool, fresh: &[u64; 4], again: &[u64; 4]) {
        use crate::arena_tables::Read;
        let selected = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
                continue;
            };
            let named = group
                .entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .filter(|&k| k < 64)
                .fold(0u64, |bits, k| bits | 1 << k);
            let read = if selected(fresh, group.slot) {
                Read::Fresh
            } else if selected(again, group.slot) {
                Read::Again
            } else {
                Read::Direct
            };
            self.rewrites.note(table, group.max_dword / 8 + 1, named, read);
        }
    }

    /// The list is submitted (`ARDEN_TABLE_REWRITES=1`, `crate::arena_tables`).
    pub(crate) fn tables_submitted(&mut self) {
        self.rewrites.submitted();
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    fn record_framegen_camera(&self, list: &HostList) {
        if !crate::streamline::fsr::ml_active() {
            return;
        }
        let Some(pipeline) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        // The fullscreen velocity pass verified upstream.
        if !pipeline.stages.iter().any(|stage| stage.shader.has_tag("velocity_a"))
            || !pipeline.stages.iter().any(|stage| stage.shader.has_tag("velocity_b"))
        {
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::streamline::fsr::camera::record(list, address, size, [viewport.Width, viewport.Height]);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let expanded = if rects {
            (vertices / 3).checked_mul(6)
        } else {
            Some(vertices)
        };
        let ran = ready
            && expanded.is_some()
            && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (expanded.unwrap_or(0), 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            if count == 3 && instances == 1 {
                self.record_framegen_camera(list);
            }
            crate::tail::note(&list.list, crate::tail::Kind::Draw);
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            self.finish_depth_writes(list);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            list.taint_queries();
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With a 1440p output (`ARDEN_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later).
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("ARDEN_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.has_tag("composite_a"))
            || !pipeline.stages.iter().any(|stage| stage.shader.has_tag("composite_b"))
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let Some((from, src_bytes, dst_bytes)) = rectangle_vertex_bounds(v, count, first)
                .filter(|&(from, src_bytes, _)| crate::shadow::find(from, src_bytes).is_some())
            else {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            };
            let Some((gpu, to)) = list.scratch(u64::from(dst_bytes)) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, v.stride as usize);
            let (src_len, dst_len) = (src_bytes as usize, dst_bytes as usize);
            list.defer_host_read(from, src_len, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; src_len];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, src_len) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, dst_len),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: dst_bytes,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            crate::tail::note(&list.list, crate::tail::Kind::Indexed);
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            self.finish_depth_writes(list);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            list.taint_queries();
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    fn finish_depth_writes(&mut self, list: &HostList) {
        if list.twins_written() {
            self.replay(list);
        }
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.quiet = false;
        match &mut self.batch {
            Some(batch) if batches() >= 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// `ARDEN_BARRIER_STATS`: what a dispatch of `p` touches, from its bindings (`None`: not known).
    fn barstat_access(&self, p: &HostPipeline, compute: bool) -> Option<crate::barstat::Access> {
        use crate::barstat::{Access, Key};
        let mut a = Access::default();
        let roots = self.roots_ref(compute);
        // A view as the shader reads or writes it; false if it is not understood.
        let view = |a: &mut Access, v: &View| -> bool {
            let (resource, counter, write) = match v {
                View::Constant(address, size) => {
                    a.range(*address, u64::from(*size), false);
                    return true;
                }
                View::Sampler(_) | View::ConsoleSampler(_) => return true,
                View::Placed(..) => return false,
                View::Shader(r, _) => (*r, 0, false),
                View::Unordered(r, c, _) => (*r, *c, true),
            };
            let one = |a: &mut Access, r: usize, range: Option<(u64, u64)>| -> bool {
                if let Some((at, len)) = range {
                    a.range(at, len, write);
                } else if let Some((data, size)) = crate::resource::buffer_bytes(r as This) {
                    a.range(data as u64, size, write);
                } else if crate::resource::alias_of(r as This).is_some() {
                    return false;
                } else {
                    let twin = crate::resource::twin_resource(r as This).map(|t| t.as_raw() as usize);
                    let host = crate::resource::host_resource(r as This).map(|t| t.as_raw() as usize);
                    if twin.is_none() && host.is_none() {
                        return false;
                    }
                    for t in twin.into_iter().chain(host) {
                        a.0.push((Key::Texture(t), write));
                    }
                }
                true
            };
            if !one(a, resource, crate::descriptor::host::buffer_range(v).filter(|r| r.1 > 0)) {
                return false;
            }
            counter == 0 || one(a, counter, None)
        };
        for stage in &p.stages {
            let t = stage.translated();
            if stage.root_srvs.iter().any(|b| b.slot == arden_shader::emit::SLOT_MEMORY || b.slot == arden_shader::emit::SLOT_STRIDES) {
                return None;
            }
            for group in &t.tables.groups {
                if !group.indexed.is_empty() {
                    return None;
                }
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    return None;
                };
                for u in &group.entries {
                    let v = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)?;
                    if !view(&mut a, &v) {
                        return None;
                    }
                }
            }
            for (views, write) in [(&stage.root_cbvs, false), (&stage.root_srvs, false), (&stage.root_uavs, true)] {
                for &RootViewBinding { slot, .. } in views {
                    if slot == arden_shader::emit::SLOT_FAULTS || slot == arden_shader::emit::SLOT_TABLE_STRIDES {
                        continue;
                    }
                    let Some(&Root::View(address)) = roots.get(usize::from(slot)) else {
                        return None;
                    };
                    let (start, len) = crate::shadow::extent(address)?;
                    a.range(address, start + len - address.min(start + len), write);
                }
            }
        }
        Some(a)
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        if crate::barstat::on() {
            self.bar.other_work();
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().writes)) {
            self.quiet = false;
        }
    }

    /// A copy, clear or resolve was recorded ([`quiet_waits`]).
    pub(crate) fn wrote(&mut self) {
        self.quiet = false;
    }

    /// Whether a full wait recorded now in `list` has anything to wait for,
    /// or is kept anyway ([`quiet_waits`]).
    pub(crate) fn wait_needed(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        let needed = !self.quiet;
        self.quiet = true;
        #[cfg(feature = "diagnostics")]
        if !needed {
            crate::copystat::add(crate::copystat::C::WaitsQuiet, 1);
        }
        needed || !quiet_waits()
    }

    const QUIET_USE: usize = usize::MAX - 0x79;

    /// Whether anything that writes was recorded in `list` since our last
    /// full wait, without counting one (`list::uav_fold`).
    pub(crate) fn wrote_since_wait(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        !self.quiet
    }

    /// A full wait of the title's was kept (`list::uav_fold`).
    pub(crate) fn waited(&mut self) {
        self.quiet = true;
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.quiet = false;
        if crate::barstat::on() {
            self.bar.other_work();
        }
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.targets_synced = false;
        self.last_depth_state = 0;
        if self.batch.as_ref().is_some_and(|b| b.wrote && (batches() != 3 || b.anywhere)) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` (`len` bytes) of the copy `args`
    /// is, from the open batch or a new one ([`batches`]): the scratch
    /// buffer, the offset, the step between records there (a slot), and
    /// whether the pass of a new batch was recorded for it. `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        (arguments, len): (u64, u64),
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, u32, bool)> {
        const SLOT: u32 = crate::indirect::batch::SLOT;
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        if batches() == 3 && self.batch.is_some() && list.batch_written(arguments, len) {
            self.batch = None;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BatchArgsWritten, 1);
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at, SLOT, false));
        }
        self.batch = None;
        // What is held back runs before the new batch's pass.
        unsettle_indirect(list);
        let wait = self.wait_needed(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args), wait)?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, anywhere: false });
        if batches() == 3 {
            list.batch_opened();
        }
        Some((scratch, at, SLOT, true))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        if kind == DISPATCH && self.sky_miss_left_out(p) {
            once!("reflections' miss program left out for opaque surfaces (ARDEN_RAYMISS_KEEP=1 runs it)");
            // (Ours beside main's: the left-out program's output is cleared, as in another fork,
            // `ARDEN_RAYMISS_ZERO=0` not; main now leaves out the opaque layer's alone.)
            self.zero_miss_output(list, p);
            return false;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        // The copies and clamp passes below are recorded past no mesh
        // pipeline (`crate::mesh_rest`; an execution's own one is bound
        // again by its bind).
        list.leave_mesh();
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.lookup", &mut mark);
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (ARDEN_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, (arguments, len), kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step, false));
        // The scratch buffer, the record's offset there, the step to the
        // next record there, and whether a clamp pass was recorded for it.
        let (bounded, at, step, clamped) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0. What is held back runs before it.
                unsettle_indirect(list);
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let wait = self.wait_needed(list);
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records), wait)
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records), wait)
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    self.quiet = false;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0, step, true)
            }
        };
        // Joined to the run before it, or weighed for the frame line
        // (`crate::indirect::merge`).
        use crate::indirect::merge;
        let call = merge::Call {
            calls: list.title_calls(),
            rebinds: self.rebinds(),
            kind,
            pipeline: p.pso.as_raw() as usize,
            single: max == 1 && count.is_none(),
            alone: crate::pipeline::is_builder(self.pipeline as This) || kind == MESH && mesh_test() == 2,
            clamped,
            epoch: list.epoch(),
            buffer: bounded.as_raw() as usize,
            at,
            step,
        };
        let joining = merge::on();
        let verdict;
        let joined = {
            let mut run = list.indirect_run();
            verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &call);
            // One record more for the execution held back, recorded with a
            // signature of the run's step; this one's binding would be the
            // same as the run's.
            let joined = verdict == merge::Verdict::Joins
                && joining
                && match run.as_mut() {
                    Some((r, Some(held))) => match host_signature(kind, r.step) {
                        Some(signature) => {
                            if held.signature.as_raw() != signature.as_raw() {
                                held.signature = ID3D12CommandSignature::clone(signature);
                            }
                            r.join(&call, call.epoch);
                            true
                        }
                        None => false,
                    },
                    _ => false,
                };
            if !joined {
                // What is held back runs before this binding; a binding
                // that fails halfway leaves the list as no run's.
                list.record_held(&mut run);
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            joined
        };
        merge::count(verdict, joined);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.window_bound", &mut mark);
        if !joined {
            #[cfg(feature = "diagnostics")]
            crate::copystat::in_indirect(true);
            let ran = match kind {
                DRAW | INDEXED => self.prepare(list, kind == INDEXED),
                MESH => self.prepare_for(list, false, true),
                DISPATCH => {
                    let bound = self.bind(list, p, true);
                    if bound {
                        note_defrag(p, None);
                    }
                    bound
                }
                _ => false,
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::in_indirect(false);
            if !ran {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("ei.prepare_bind", &mut mark);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
            });
            let epoch = list.epoch();
            if joining && call.single && !call.alone {
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&call, epoch),
                    Some(merge::Held {
                        signature: ID3D12CommandSignature::clone(signature),
                        buffer: bounded.clone(),
                    }),
                ));
                list.hold_indirect();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                // SAFETY: an open list with everything set; the scratch buffer and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    crate::tail::note(&list.list, crate::tail::Kind::Indirect);
                    list.list.ExecuteIndirect(
                        signature,
                        max,
                        &bounded,
                        at,
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                };
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                let mut run = list.indirect_run();
                match run.as_mut() {
                    Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&call, epoch),
                    _ => *run = Some((merge::Run::of(&call, epoch), None)),
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == DISPATCH {
            if crate::barstat::on() {
                let access = self.barstat_access(p, true).map(|mut a| {
                    a.range(arguments, u64::from(stride) * u64::from(max.max(1)), false);
                    if let Some(c) = count {
                        a.range(c, 4, false);
                    }
                    a
                });
                self.bar.dispatch(access, true);
            }
            self.buffers_written();
        } else {
            self.drew(Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`): the
        // execution held back is recorded first. (Not after one joined to
        // the run before: the tables noted are another program's.)
        if kind == DISPATCH
            && !joined
            && let Some(role @ crate::ambient::Role::Miss) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
        {
            unsettle_indirect(list);
            if self.ambient(list, p, role) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        }
        self.finish_depth_writes(list);
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.after", &mut mark);
        true
    }
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass, a binding): the execution held back is recorded first, and
/// the list's run is no longer one the next execution can join without
/// binding again ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom's fork bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `ARDEN_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and cached per thread as a `'static` reference (zero COM refcount
/// traffic per indirect execution and zero COM calls during thread teardown).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    type Entry = ((u32, u32), &'static ID3D12CommandSignature);
    static MADE: std::sync::Mutex<Vec<Entry>> = std::sync::Mutex::new(Vec::new());
    thread_local! {
        static CACHE: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (kind, stride);
    if let Ok(Some(sig)) = CACHE.try_with(|cache| {
        cache
            .borrow()
            .iter()
            .find_map(|&(k, s)| (k == key).then_some(s))
    }) {
        return Some(sig);
    }
    let sig = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, s)) = made.iter().find(|&&(k, _)| k == key) {
            s
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let sig: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
            made.push((key, sig));
            sig
        }
    };
    let _ = CACHE.try_with(|cache| {
        let mut cache = cache.borrow_mut();
        if !cache.iter().any(|&(k, _)| k == key) {
            cache.push((key, sig));
        }
    });
    Some(sig)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }

    fn dedup(&mut self)
    where
        T: PartialEq,
    {
        if self.many.is_empty() {
            if self.len <= 1 {
                return;
            }
            let mut write = 1;
            for read in 1..self.len {
                if self.few[read] != self.few[write - 1] {
                    self.few[write] = self.few[read];
                    write += 1;
                }
            }
            self.len = write;
        } else {
            self.many.dedup();
            if self.many.len() <= N {
                let n = self.many.len();
                self.few[..n].copy_from_slice(&self.many);
                self.len = n;
                self.many.clear();
            }
        }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for Few<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A reader whose entries of a [`FreshTable`] were brought up to date at the
/// table's epoch, plus whether those entries read the tested depth target.
#[derive(Clone, Copy, Default)]
struct ReadyReader {
    plan: usize,
    tested_depth: usize,
    direct_len: u32,
    stores: bool,
    depth: bool,
}

impl ReadyReader {
    #[inline]
    fn same_reader(&self, other: &Self) -> bool {
        self.plan == other.plan
            && self.direct_len == other.direct_len
            && self.stores == other.stores
            && self.tested_depth == other.tested_depth
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<ReadyReader>,
}

impl FreshTable {
    fn find_ready(&self, epoch: u64, reader: &ReadyReader) -> Option<bool> {
        (self.epoch == epoch)
            .then(|| self.ready.iter().find(|r| r.same_reader(reader)).map(|r| r.depth))
            .flatten()
    }

    fn note_ready(&mut self, epoch: u64, mut reader: ReadyReader, depth: bool) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.ready.clear();
        }
        if self.ready.len() < 16 {
            reader.depth = depth;
            self.ready.push(reader);
        }
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`ARDEN_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("ARDEN_READY_ONCE")
}

/// Whether a table made afresh with no constant views in it is used as it
/// is by the frame's other lists that ask for the same one
/// (`ARDEN_SHARED_TABLES=1`; off, each list makes its own, as before).
fn shared_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("ARDEN_SHARED_TABLES"))
}

/// Whether a shared table whose last list has run is kept for the frame's
/// later lists (parked) instead of going back at once
/// (`ARDEN_PARK_TABLES=1`, with [`shared_tables`]). In one run lists asked
/// again for 516 million slots' worth of tables another list had made that
/// frame with no constant views, of 656 million made, and found none of
/// them shared: the first list had run and given them back before the next
/// one asked.
fn park_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("ARDEN_PARK_TABLES"))
}

/// Whether a table that finds no dynamic slots reads a run another list
/// made this frame from the same records at another table, rather than
/// its draw being dropped (`ARDEN_SAME_TABLES=1`, with [`shared_tables`];
/// off, dropped as before). In one frame of a flash of light the title asked
/// for 451,641 slots against a ring of 606,784, 340,417 of them for tables
/// remade, and 4,531 tables were refused.
fn same_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("ARDEN_SAME_TABLES"))
}

/// `n` dynamic slots of `host` once the tables parked in the title heap at
/// `heap` went back, if any were.
fn unparked_room(heap: usize, host: &crate::descriptor::host::HostHeap, n: u32) -> Option<u32> {
    SharedTables::unpark(heap, host).then(|| host.dynamic(n)).flatten()
}

/// Title heap, then the table, its slot count and a hash of its records.
type FreshKey = (usize, (u64, u32, u64));

/// Tables made afresh this frame that other lists use as they are
/// ([`shared_tables`]). A run of dynamic slots is given back once the last
/// list using it has run, or with [`park_tables`] kept until the next frame
/// or until a table finds no room.
#[derive(Default)]
struct SharedTables {
    frame: u64,
    /// Key and host heap id: first dynamic slot, made this frame.
    made: std::collections::HashMap<(FreshKey, u64), u32>,
    /// (title heap, host heap id, first dynamic slot): slot count, lists
    /// using it (0: parked), key.
    held: std::collections::HashMap<(usize, u64, u32), (u32, u32, (u64, u32, u64))>,
    /// (title heap, host heap id, slot count, contents): the run of `made`
    /// last made from them, at whichever table ([`same_tables`]).
    same: std::collections::HashMap<(usize, u64, u32, u64), u32>,
    /// Runs parked.
    parked: u32,
    /// Parked runs of past frames, to go back once the lock is let go:
    /// (title heap, host heap id, first dynamic slot, slot count).
    gone: Vec<(usize, u64, u32, u32)>,
}

static SHARED_TABLES: std::sync::Mutex<Option<SharedTables>> = std::sync::Mutex::new(None);

impl SharedTables {
    fn this_frame(&mut self, frame: u64) {
        if self.frame != frame {
            self.frame = frame;
            self.made.clear();
            self.same.clear();
            self.unparked(None);
        }
    }

    /// Moves the parked runs of one title heap and host heap (of all for
    /// `None`) to `gone`; whether there were any.
    fn unparked(&mut self, heap: Option<(usize, u64)>) -> bool {
        if self.parked == 0 {
            return false;
        }
        let before = self.gone.len();
        let (made, same, gone) = (&mut self.made, &mut self.same, &mut self.gone);
        self.held.retain(|&(at, id, first), &mut (n, users, key)| {
            if users > 0 || heap.is_some_and(|h| h != (at, id)) {
                return true;
            }
            if made.get(&((at, key), id)) == Some(&first) {
                made.remove(&((at, key), id));
            }
            if same.get(&(at, id, key.1, key.2)) == Some(&first) {
                same.remove(&(at, id, key.1, key.2));
            }
            gone.push((at, id, first, n));
            false
        });
        let taken = self.gone.len() - before;
        self.parked -= taken as u32;
        taken > 0
    }

    /// The first slot of the table made this frame for `key`, now used by
    /// one list more.
    fn found(&mut self, frame: u64, key: FreshKey, id: u64) -> Option<u32> {
        self.this_frame(frame);
        let first = *self.made.get(&(key, id))?;
        self.used(key.0, id, first)
    }

    /// The first slot of a run made this frame from the records `contents`
    /// of `n` slots in title heap `heap` and host heap `id`, at any table,
    /// now used by one list more.
    fn found_same(&mut self, frame: u64, heap: usize, id: u64, n: u32, contents: u64) -> Option<u32> {
        self.this_frame(frame);
        let first = *self.same.get(&(heap, id, n, contents))?;
        self.used(heap, id, first)
    }

    fn used(&mut self, heap: usize, id: u64, first: u32) -> Option<u32> {
        let users = &mut self.held.get_mut(&(heap, id, first))?.1;
        if *users == 0 {
            self.parked -= 1;
        }
        *users += 1;
        Some(first)
    }

    fn added(&mut self, frame: u64, key: FreshKey, id: u64, first: u32, n: u32) {
        self.this_frame(frame);
        self.made.insert((key, id), first);
        self.same.insert((key.0, id, key.1.1, key.1.2), first);
        self.held.insert((key.0, id, first), (n, 1, key.1));
    }

    /// One list less uses the run at `first`: its slot count once none does
    /// and it is not parked.
    fn dropped(&mut self, heap: usize, id: u64, first: u32, park: bool) -> Option<u32> {
        let held = self.held.get_mut(&(heap, id, first))?;
        held.1 -= 1;
        if held.1 > 0 {
            return None;
        }
        // Still the run a list asking for this table would find.
        if park && self.made.get(&((heap, held.2), id)) == Some(&first) {
            self.parked += 1;
            return None;
        }
        let (n, _, key) = self.held.remove(&(heap, id, first))?;
        if self.made.get(&((heap, key), id)) == Some(&first) {
            self.made.remove(&((heap, key), id));
        }
        if self.same.get(&(heap, id, key.1, key.2)) == Some(&first) {
            self.same.remove(&(heap, id, key.1, key.2));
        }
        Some(n)
    }

    fn find(key: FreshKey, id: u64) -> Option<u32> {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        let found = shared.found(crate::frame::current(), key, id);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
        found
    }

    fn find_same(heap: usize, id: u64, n: u32, contents: u64) -> Option<u32> {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        let found = shared.found_same(crate::frame::current(), heap, id, n, contents);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
        found
    }

    fn add(key: FreshKey, id: u64, first: u32, n: u32) {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        shared.added(crate::frame::current(), key, id, first, n);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
    }

    /// Runs parked in past frames go back.
    fn give_back(gone: Vec<(usize, u64, u32, u32)>) {
        for (heap, id, first, n) in gone {
            crate::descriptor::release_dynamic(heap, id, first, n, true);
        }
    }

    /// The runs parked in the title heap at `heap` go back to `host`, its
    /// host heap; whether there were any.
    fn unpark(heap: usize, host: &crate::descriptor::host::HostHeap) -> bool {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shared) = guard.as_mut() else {
            return false;
        };
        let before = shared.gone.len();
        if !shared.unparked(Some((heap, host.id()))) {
            return false;
        }
        let ours = shared.gone.split_off(before);
        drop(guard);
        for (_, id, first, n) in ours {
            host.release(id, first, n, true);
        }
        true
    }

    /// The runs in `shared` have one list less: those no list uses any
    /// more (and that are not parked) are added to `gone`, to be given back
    /// by the caller.
    fn let_go_all(shared: &mut Vec<(usize, u64, u32)>, gone: &mut Vec<(usize, u64, u32, u32)>) {
        if shared.is_empty() {
            return;
        }
        let park = park_tables();
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tables) = guard.as_mut() else {
            shared.clear();
            return;
        };
        for (heap, id, first) in shared.drain(..) {
            if let Some(n) = tables.dropped(heap, id, first, park) {
                gone.push((heap, id, first, n));
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`ready_views`] and what rests on it, as
    /// with `ARDEN_TABLES_LIGHT=1`.
    pub(crate) static LIGHT_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a view a table not made afresh holds, which the list made
/// readable already for a reader of the same kind with nothing changed in
/// the list since, is left as it is whichever table holds it this time: only
/// the table's own slot is brought up to date (`State::table_entry` says
/// why). With light tables (`ARDEN_TABLES_LIGHT=1`), where such tables are
/// the rule; `ARDEN_TABLES_LIGHT_READY=0`: every entry is gone through at
/// every draw, as before. Not entries read as unordered access.
fn ready_views() -> bool {
    #[cfg(test)]
    if LIGHT_HERE.get() {
        return true;
    }
    arden_shader::emit::tables_light() && crate::toggled!("ARDEN_TABLES_LIGHT_READY")
}

/// `ARDEN_DRAW_CACHES=1` (off unless set; `ARDEN_AB` can flip it while
/// the title runs, see [`HostList::ready_epoch`]): what a list's draws
/// brought up to date for reading is kept while the list only reads.
///
/// - The epoch the list's knowledge of what it made readable goes by
///   ([`READY_VIEWS`], the entries of `ARDEN_TABLE_SAME`, the tables made
///   afresh known ready (`ARDEN_READY_ONCE`), a recording's views
///   (`ARDEN_LIST_VIEWS`), `ARDEN_TABLES_LIGHT_SAME`) does not move when
///   a texture the list had not used is first used in it in a read state
///   ([`HostList::ready_epoch`]); before, each such first read made every
///   view of the list be gone through again at the next draw.
/// - A shader resource's view a draw reads through a table not made afresh
///   is known by its record wherever it lies ([`READY_VIEWS`]) without light
///   tables too, where only `ARDEN_TABLES_LIGHT_READY` did so (with
///   `ARDEN_TABLES_LIGHT=1`), unless `ARDEN_TABLE_SAME` knows it by its
///   place; and so are those of a table made afresh that the list has made
///   before, when the table as a whole is not known ready for the reader.
///
/// From MTrv0's fork d72a1ed5a (after eikkapine's jaxe), where the
/// lists keep two small tables of their own for the second part; this
/// fork's [`READY_VIEWS`] and `ARDEN_TABLE_SAME` already did what those
/// do, so only what they did not is taken. Their numbers, on an RX 9070 XT,
/// not measured here: three in four shader-resource entries left alone, the
/// median frame 1.8 ms lower standing, nothing gained moving.
pub(crate) fn draw_caches() -> bool {
    crate::asked_for!("ARDEN_DRAW_CACHES")
}

/// A view's record, as what it is read ([`ready_kind`]) and the depth target
/// the draw only tests.
type ReadyView = (u64, u8, usize);

/// Whether the list at `epoch` made the view `key` readable ([`READY_VIEWS`]),
/// and if so whether that read the tested depth target.
/// (`list`: the list's address, [`list_at`].)
fn ready_view(list: usize, epoch: u64, key: ReadyView) -> Option<bool> {
    READY_VIEWS.with_borrow_mut(|m| {
        if m.at.1 != epoch {
            if !ready_lists() || !m.others.iter().any(|o| o.0 == (list, epoch)) {
                return None;
            }
            m.go_by(list, epoch);
        }
        m.seen.get(&key).copied()
    })
}

/// The list `list` at `epoch` made the view `key` readable; `depth`: that
/// read the tested depth target. What another list made at its epoch is
/// forgotten, or kept with `ARDEN_READY_LISTS=1` ([`ready_lists`]).
fn note_ready_view(list: usize, epoch: u64, key: ReadyView, depth: bool) {
    READY_VIEWS.with_borrow_mut(|m| {
        if m.at.1 != epoch {
            if ready_lists() {
                m.go_by(list, epoch);
            } else {
                #[cfg(feature = "diagnostics")]
                if !m.seen.is_empty() && m.at.0 != list {
                    crate::copystat::add(crate::copystat::C::ReadyMemoLeft, 1);
                }
                m.at = (list, epoch);
                m.seen.clear();
            }
        }
        m.seen.insert(key, depth);
    });
}

/// A list as [`READY_VIEWS`] tells lists apart: its address. (Another list
/// at the same address later has another epoch.)
fn list_at(list: &HostList) -> usize {
    std::ptr::from_ref(list) as usize
}

/// A memo of [`READY_VIEWS`].
type ReadyMap = std::collections::HashMap<ReadyView, bool, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

/// [`READY_VIEWS`]: the memo of the list (its address) and epoch a list
/// thread went by last, and with `ARDEN_READY_LISTS=1` those of the lists
/// before it, newest last.
#[derive(Default)]
struct ReadyMemos {
    at: (usize, u64),
    seen: ReadyMap,
    others: Vec<((usize, u64), ReadyMap)>,
}

/// The most memos of other lists a list thread keeps ([`ReadyMemos`]).
const READY_LISTS_MOST: usize = 7;

impl ReadyMemos {
    /// The memo of `list` at `epoch` is the one gone by: the one kept of it
    /// if it is at that epoch still (one at an earlier epoch is of no use),
    /// else an empty one. The memo gone by till now is kept, unless empty
    /// or of the same list (at an earlier epoch).
    fn go_by(&mut self, list: usize, epoch: u64) {
        let kept = match self.others.iter().position(|o| o.0.0 == list) {
            Some(i) => {
                let (at, seen) = self.others.remove(i);
                (at.1 == epoch).then_some(seen)
            }
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        if kept.is_some() {
            crate::copystat::add(crate::copystat::C::ReadyMemoKept, 1);
        }
        let mut seen = kept.unwrap_or_default();
        std::mem::swap(&mut self.seen, &mut seen);
        let was = std::mem::replace(&mut self.at, (list, epoch));
        if !seen.is_empty() && was.0 != list {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::ReadyMemoLeft, 1);
            if self.others.len() >= READY_LISTS_MOST {
                self.others.remove(0);
            }
            self.others.push((was, seen));
        }
    }
}

/// `ARDEN_READY_LISTS=1` (off; `ARDEN_AB` flips it while the title runs): a
/// list thread keeps what the last few lists it translated made readable
/// ([`READY_VIEWS`]), each for its epoch, not only the last one's.
///
/// Why: with `ARDEN_THIN` a recording is translated chunk by chunk, by
/// whichever list thread is free (`list/thin.rs`: a recording that has
/// caught up with the title goes back to the queue), so a thread goes from
/// list to list many times a frame, and each time it forgot what the list
/// before had made readable: when it came back to that list, at the same
/// epoch, each view of its tables was made readable again
/// (`direct.ready`, 10.5 ms a frame of the list threads in arena-bind's
/// census of 12-04, release, about 0.19 processors). What a note says holds
/// for its list while its epoch stands, whichever thread noted it, as
/// before. Step B of the parent fork's `LISTS-NEXT.md`.
fn ready_lists() -> bool {
    #[cfg(test)]
    if READY_LISTS_HERE.get() {
        return true;
    }
    crate::asked_for!("ARDEN_READY_LISTS")
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`ready_lists`] on.
    static READY_LISTS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `ARDEN_TABLES_LIGHT_SAME=0`: every table not made afresh is read at
/// its own place, as before. On (with `ARDEN_TABLES_LIGHT_READY`, whose
/// knowledge of the views it rests on), a table of the same views as one
/// the list brought up to date is read there ([`State::same_table`]).
fn tables_again() -> bool {
    ready_views() && crate::toggled!("ARDEN_TABLES_LIGHT_SAME")
}

/// [`State::same_table`]'s key: a table's contents for the program of
/// `group` (whose plan is the reader: the entries it names) and the depth
/// target the draw only tests.
fn same_table_key(group: &TableGroup, contents: u64) -> u64 {
    contents ^ (std::ptr::from_ref(group) as u64).rotate_left(21) ^ (TESTED_DEPTH.get().0 as u64).rotate_left(43)
}

/// Makes what `view` shows readable for a reader of `kind` in the list,
/// and notes it for the list's epoch under `key` ([`READY_VIEWS`]); whether
/// that read the tested depth target. `None`, and nothing noted: its texture
/// was left for later for want of room, and is asked for again.
fn made_readable(list: &HostList, kind: ResourceType, key: ReadyView, view: &View) -> Option<bool> {
    let _making = crate::census::making(crate::census::Maker::Readable);
    let before = TESTED_DEPTH.get();
    TESTED_DEPTH.set((before.0, false));
    let _ = crate::residency::take_staging_deferred();
    readable(list, kind, view);
    let depth = TESTED_DEPTH.get().1;
    TESTED_DEPTH.set((before.0, before.1 || depth));
    if crate::residency::take_staging_deferred() {
        return None;
    }
    // (The epoch as it is now: what this changed itself it need not do
    // again.)
    note_ready_view(list_at(list), list.ready_epoch(), key, depth);
    Some(depth)
}

/// A kind of table entry, for [`READY_VIEWS`]' keys.
fn ready_kind(kind: ResourceType) -> u8 {
    match kind {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(x) => 4u8.saturating_add(x),
    }
}

/// Whether an entry of a table not made afresh, read again in a list for the
/// same reader with nothing changed in the list since, is left as it is
/// (`ARDEN_TABLE_SAME=1`; off by default: every entry is gone through again
/// at every draw). Not entries read as unordered access.
fn table_same() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("ARDEN_TABLE_SAME") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("ARDEN_TABLE_SAME"))
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

/// `ARDEN_ARENA_TABLES` ([`crate::arena_tables`]): the records of the slots of `table` that
/// `group`'s program names, hashed with where each lies.
fn named_contents(group: &TableGroup, table: u64) -> u64 {
    let mut h = RecordHash::default();
    for u in &group.entries {
        let at = table + u64::from(u.table_offset_dwords) * 4;
        // SAFETY: a descriptor slot in title memory, read as `State::table_entry` reads it.
        let [a, b, c] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        h.add([a ^ u.table_offset_dwords.rotate_left(16), b, c]);
    }
    h.0
}

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// Diagnostics, with `ARDEN_CBV_ROOT=1`: per second, promoted constant
/// buffers bound as root SRVs, and those whose table named none (bound to
/// zeros). (The ported change has these two in the counts of its
/// `table_stats`, which this base does not have.)
#[cfg(feature = "diagnostics")]
fn promoted_stats(bound: bool) {
    static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    STATS[usize::from(!bound)].fetch_add(1, Ordering::Relaxed);
    let now = crate::host::now_ms();
    let last = LOGGED.load(Ordering::Relaxed);
    if now >= last + 1000 && LOGGED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() && last != 0 {
        let s = STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
        tracing::info!(
            "promoted constant buffers per second: bound {}, without a constant buffer {} (ARDEN_CBV_ROOT)",
            s[0], s[1]
        );
    }
}

/// What a bind bound, for [`State::bind_census`]: the list's recording and
/// whether it was a dispatch's, the host pipeline, the root tables, hashes of
/// the root constants, the root views and the records of the entries left
/// in the tables, and of each light view its title record and whether it is
/// a constant buffer's.
#[cfg(feature = "diagnostics")]
struct BindPrint {
    list: (u64, bool),
    pipeline: usize,
    tables: Vec<u64>,
    words: [u64; 3],
    light: Vec<(u64, bool)>,
}

/// [`State::bind_census`]: counts the bind `now` by what differs from `last`,
/// the bind before it in its list, and says so once a second.
#[cfg(feature = "diagnostics")]
fn bind_census(last: Option<&BindPrint>, now: &BindPrint) {
    // All; the first of its list; another pipeline; all the same, and of
    // those the tables at the same place; the same but root constants; the
    // same but light views, by how many (1, 2, 3-4, more), the constant
    // buffers and the other views among them, and those with other root
    // constants too; root views differing; table entries differing.
    static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let add = |i: usize, n: u64| COUNTS[i].fetch_add(n, Ordering::Relaxed);
    add(0, 1);
    match last.filter(|last| last.list == now.list) {
        None => {
            add(1, 1);
        }
        Some(last) if last.pipeline != now.pipeline || last.light.len() != now.light.len() => {
            add(2, 1);
        }
        Some(last) => {
            let [constants, views, entries] = [0, 1, 2].map(|i| last.words[i] == now.words[i]);
            let differing: Vec<bool> = last.light.iter().zip(&now.light).filter(|(a, b)| a.0 != b.0).map(|(_, b)| b.1).collect();
            if !views {
                add(13, 1);
            } else if !entries {
                add(14, 1);
            } else if differing.is_empty() && constants {
                add(3, 1);
                add(4, u64::from(last.tables == now.tables));
            } else if differing.is_empty() {
                add(5, 1);
            } else {
                add(6, 1);
                add(match differing.len() { 1 => 7, 2 => 8, 3 | 4 => 9, _ => 10 }, 1);
                let buffers = differing.iter().filter(|&&constant| constant).count() as u64;
                add(11, buffers);
                add(12, differing.len() as u64 - buffers);
                // (Those with other root constants as well, counted apart.)
                if !constants {
                    BOTH.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    static BOTH: AtomicU64 = AtomicU64::new(0);
    let ms = crate::host::now_ms();
    let logged = LOGGED.load(Ordering::Relaxed);
    if ms < logged + 1000 || LOGGED.compare_exchange(logged, ms, Ordering::Relaxed, Ordering::Relaxed).is_err() || logged == 0 {
        return;
    }
    let c = COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    tracing::info!(
        "binds per second against the bind before in their list (ARDEN_BIND_CENSUS): {} binds; {} first of their list; {} another pipeline; \
         {} all the same ({} with their tables at the same place); {} the same but root constants; {} the same but light views \
         (1 view: {}, 2: {}, 3-4: {}, more: {}; the differing views: {} constant buffers, {} others; {} with other root constants too); \
         {} with other root views; {} with other table entries",
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
        BOTH.swap(0, Ordering::Relaxed),
        c[13], c[14],
    );
}

/// Diagnostics, `ARDEN_TABLE_CENSUS=1`: what the tables made afresh hold,
/// and what makes one differ from every other of its frame.
#[cfg(feature = "diagnostics")]
fn table_census_on() -> bool {
    crate::asked_for!("ARDEN_TABLE_CENSUS")
}

/// [`table_census_on`]: per frame, averaged over a hundred frames, the
/// tables made afresh and their slots by what they hold (constant buffers,
/// other buffer views, textures, nothing, anything else), and how many
/// distinct tables there are when all records count, when constant buffers
/// are left out, and when all buffer views are: the tables a store by
/// contents could give again within the frame if those views were bound
/// another way (root descriptors). With them the distinct records of
/// constant buffers and of other buffer views. On the street's heaviest
/// view (2026-11-30, Series X, scene 1920x1080) 17,200 tables a frame were
/// made afresh, 5.7 us each: 99 ms of the list threads' 144.
#[cfg(feature = "diagnostics")]
fn table_census(table: u64, n: u32) {
    use std::collections::HashSet;
    #[derive(Default)]
    struct Census {
        frame: u64,
        frames: u64,
        tables: u64,
        slots: [u64; 5],
        distinct: [HashSet<u64>; 3],
        records: [HashSet<[u32; 3]>; 2],
        sums: [u64; 6],
        /// Constant buffers and other buffer views in title memory in place
        /// (renderer port 1), and those no host copy was found for.
        in_place: [u64; 2],
        homeless: [u64; 2],
        /// The host buffers behind the frame's buffer views.
        homes: HashSet<usize>,
        /// Tables by their buffer views of both kinds: none, 1-2, 3-4, 5-8, more.
        sizes: [u64; 5],
    }
    static CENSUS: std::sync::LazyLock<std::sync::Mutex<Census>> = std::sync::LazyLock::new(Default::default);
    let mut hashes = [RecordHash::default(), RecordHash::default(), RecordHash::default()];
    let mut kinds = [0u64; 5];
    let mut seen: Vec<(usize, [u32; 3])> = Vec::new();
    let (mut in_place, mut homeless, mut homes) = ([0u64; 2], [0u64; 2], Vec::new());
    for k in 0..n {
        let at = table + u64::from(k) * 32;
        // SAFETY: a descriptor slot in title memory, as the table's key reads it.
        let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
        let view = crate::descriptor::view(at);
        let home = match &view {
            Some(View::Constant(address, size)) => Some(crate::shadow::find(*address, u64::from(*size))),
            Some(view) => crate::descriptor::host::buffer_copy(view).map(|(shadow, _, _)| Some(shadow)),
            None => None,
        };
        let kind = match view {
            Some(View::Constant(..)) => 0,
            Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                if crate::resource::buffer_bytes(r as This).is_some() { 1 } else { 2 }
            }
            Some(View::Placed(_, resource, _)) => {
                if resource[0] == 1 { 1 } else { 2 }
            }
            Some(_) => 4,
            None => 3,
        };
        kinds[kind] += 1;
        let left_out = [0, 0, k];
        hashes[0].add(words);
        hashes[1].add(if kind == 0 { left_out } else { words });
        hashes[2].add(if kind <= 1 { left_out } else { words });
        if kind <= 1 {
            seen.push((kind, words));
            match home.flatten() {
                Some(shadow) => {
                    in_place[kind] += u64::from(shadow.in_place());
                    homes.push(windows::core::Interface::as_raw(&shadow.buffer) as usize);
                }
                None => homeless[kind] += 1,
            }
        }
    }
    let frame = crate::queue::presented();
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    if c.frame != frame {
        if c.tables > 0 {
            c.frames += 1;
            for i in 0..3 {
                c.sums[i] += c.distinct[i].len() as u64;
            }
            for i in 0..2 {
                c.sums[3 + i] += c.records[i].len() as u64;
            }
            c.sums[5] += c.homes.len() as u64;
        }
        c.homes.clear();
        for set in &mut c.distinct {
            set.clear();
        }
        for set in &mut c.records {
            set.clear();
        }
        c.frame = frame;
        if c.frames >= 100 {
            let f = c.frames as f64;
            tracing::info!(
                "tables made afresh per frame (ARDEN_TABLE_CENSUS): {:.0} tables of {:.1} slots; slots: constant buffers {:.0}, other buffer views {:.0}, textures {:.0}, empty {:.0}, others {:.0}; distinct tables: {:.0} by all records, {:.0} without constant buffers, {:.0} without any buffer view; distinct records: {:.0} of constant buffers, {:.0} of other buffer views",
                c.tables as f64 / f,
                c.slots.iter().sum::<u64>() as f64 / c.tables.max(1) as f64,
                c.slots[0] as f64 / f,
                c.slots[1] as f64 / f,
                c.slots[2] as f64 / f,
                c.slots[3] as f64 / f,
                c.slots[4] as f64 / f,
                c.sums[0] as f64 / f,
                c.sums[1] as f64 / f,
                c.sums[2] as f64 / f,
                c.sums[3] as f64 / f,
                c.sums[4] as f64 / f,
            );
            tracing::info!(
                "tables made afresh per frame, their buffer views (ARDEN_TABLE_CENSUS): in title memory in place {:.0} constant buffers and {:.0} others; without a host copy {:.0} and {:.0}; {:.0} host buffers behind them; tables with no buffer view {:.0}, 1-2 {:.0}, 3-4 {:.0}, 5-8 {:.0}, more {:.0}",
                c.in_place[0] as f64 / f,
                c.in_place[1] as f64 / f,
                c.homeless[0] as f64 / f,
                c.homeless[1] as f64 / f,
                c.sums[5] as f64 / f,
                c.sizes[0] as f64 / f,
                c.sizes[1] as f64 / f,
                c.sizes[2] as f64 / f,
                c.sizes[3] as f64 / f,
                c.sizes[4] as f64 / f,
            );
            c.in_place = [0; 2];
            c.homeless = [0; 2];
            c.sizes = [0; 5];
            c.frames = 0;
            c.tables = 0;
            c.slots = [0; 5];
            c.sums = [0; 6];
        }
    }
    c.tables += 1;
    for (i, kind) in kinds.iter().enumerate() {
        c.slots[i] += kind;
    }
    for (i, h) in hashes.iter().enumerate() {
        c.distinct[i].insert(h.0 ^ u64::from(n));
    }
    let views = seen.len();
    c.sizes[match views {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }] += 1;
    for i in 0..2 {
        c.in_place[i] += in_place[i];
        c.homeless[i] += homeless[i];
    }
    c.homes.extend(homes);
    for (kind, words) in seen {
        c.records[kind].insert(words);
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.read_by_draw();
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.shader_writes(list, address, len, 0);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("rd.buffer", &mut mark);
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            // (Both copies on the host stand in for title memory the
            // console reads as it is: the layer's uses of the textures,
            // `crate::alias_rt::Via::Layer`.)
            crate::alias_rt::layer(crate::alias_rt::Site::Seed, || {
                crate::texture::seed_pending(list, *resource as This);
            });
            let aliased = crate::alias_rt::layer(crate::alias_rt::Site::FormatAlias, || {
                crate::resource::alias_of(*resource as This)
                    .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()))
            });
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.texture", &mut mark);
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            // (A slot the draw's shaders declare: a read, for aliased
            // textures, `crate::alias_rt::Via`.)
            crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                crate::list::ensure_state(list, *resource as This, state);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.state", &mut mark);
            // `ARDEN_DUMP_READS=1`: textures shaders read are dumped with the targets too
            // (a pass's input written in an earlier frame, which no pass of the frame writes).
            #[cfg(feature = "diagnostics")]
            {
                static READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                // Only textures the card writes (targets, depth, unordered access), not materials.
                if *READS.get_or_init(|| crate::switch::on("ARDEN_DUMP_READS"))
                    && crate::resource::host_copy(*resource as This).is_some_and(|t| t.flags() & 0x7 != 0)
                {
                    crate::capture::note_target(*resource as This);
                }
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            crate::readwatch::written(*resource as This, crate::readwatch::UAV);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                    crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
                });
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.uav", &mut mark);
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `ARDEN_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("ARDEN_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Effective `(width, height)` of a bound render target view at its mip slice.
fn rtv_bounds(texture: &ID3D12Resource, desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>) -> Option<(i32, i32)> {
    // SAFETY: a live resource.
    let r = unsafe { texture.GetDesc() };
    if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let mip = match desc {
        // SAFETY: each arm reads the union variant matching `d.ViewDimension`.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_RTV_DIMENSION_TEXTURE1D => d.Anonymous.Texture1D.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE1DARRAY => d.Anonymous.Texture1DArray.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE3D => d.Anonymous.Texture3D.MipSlice,
                _ => 0,
            }
        },
        None => 0,
    };
    let w = (r.Width >> mip).max(1).min(i32::MAX as u64) as i32;
    let h = if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (r.Height >> mip).max(1).min(i32::MAX as u32) as i32
    };
    Some((w, h))
}

/// Effective `(width, height)` of a bound depth-stencil view at its mip slice.
fn dsv_bounds(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> (i32, i32) {
    // SAFETY: a live resource.
    let r = unsafe { texture.GetDesc() };
    let mip = match desc {
        // SAFETY: each arm reads the union variant matching `d.ViewDimension`.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => d.Anonymous.Texture1D.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => d.Anonymous.Texture1DArray.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.MipSlice,
                _ => 0,
            }
        },
        None => 0,
    };
    let w = (r.Width >> mip).max(1).min(i32::MAX as u64) as i32;
    let h = if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (r.Height >> mip).max(1).min(i32::MAX as u32) as i32
    };
    (w, h)
}

/// Clamps `rect` to `[0..width, 0..height]` when target bounds are present so
/// the viewport/scissor render area never exceeds the smallest bound target.
fn clamp_scissor(rect: RECT, bounds: Option<(i32, i32)>) -> RECT {
    match bounds {
        Some((w, h)) => {
            let left = rect.left.clamp(0, w);
            let top = rect.top.clamp(0, h);
            RECT {
                left,
                top,
                right: rect.right.clamp(left, w),
                bottom: rect.bottom.clamp(top, h),
            }
        }
        None => rect,
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// take together at most (`ARDEN_TEXSPK_PASS_MS=<n>`, 1 to 1000; unset or
/// 0: each run within `ARDEN_TEXTURE_STAGE_MS` alone, as before). The
/// slots left wait for the next frame's runs, as those past a run's time do
/// now; runs before a bake keep their own budget.
///
/// The pass runs several times a frame (its own, the early one at the
/// frame's first draw, 16 ms each in the launcher): walking through the
/// world it took 2.2-2.7 s of each 5 seconds in the stretches with frames
/// over 50 ms (3,000 uploads a second, every one through a staging buffer
/// made for it and detiled whole), 0.6-0.9 s in calm ones. With 8 ms (RTX
/// 4090, Ryzen 9 7950X3D, DLSS Quality, no frame cap, the walking route
/// through the first boat mission) the mean went from 39.4 to 47.0 fps.
/// What changes for the picture: a texture picked by index may show a frame
/// or more later in such a burst (its slot shows what it showed until then,
/// `ARDEN_SHOW_NEW_LATER`).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ARDEN_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// `ARDEN_TEXSPK_FLAT=1` (off by default; `ARDEN_AB` turns it on and off
/// while the title runs): a frame's runs of the pass take the configured
/// `ARDEN_TEXSPK_PASS_MS` together, with no more on a card over 12 GiB or
/// in a catch-up ([`texspk_cap_ms`]'s doubling and tripling).
///
/// Why: on the drive (12-03, RX 7900 XTX 24 GB, `ARDEN_TEXSPK_PASS_MS=8`,
/// runs 210915 and 213723, no arena switches) two thirds of the 5-second
/// stretches ran at 21-25 fps with a quarter of the frames over 50 ms, the
/// rest at the paced 30 fps with none. The card's time per frame was the
/// same in both (26.7 against 25.4 ms). What differed is this pass, which
/// runs inside list recording: the frame's own runs and the early ones
/// 15 ms a frame (920 + 750 ms per 5 s), about 150 runs per 5 s stopped at
/// their time, against 3 ms in the calm ones; on a 24 GB card the cap was
/// 16 ms, and 24 in a catch-up. Over the stretches, the pass's time and
/// the frames per stretch go together at -0.65 and -0.43. What it costs:
/// a texture picked by index may show more frames later in a burst (its
/// slot keeps what it showed, `ARDEN_SHOW_NEW_LATER`); the line 'served
/// for the first time ... frames after they were due' tells how many.
fn texspk_flat() -> bool {
    crate::asked_for!("ARDEN_TEXSPK_FLAT")
}

/// The frame's cap of the pass's runs: [`texspk_cap_ms`], or the configured
/// cap alone with [`texspk_flat`].
fn texspk_frame_cap_ms(base_cap_ms: u64, vram_budget: Option<u64>, room: bool, pressured: bool, catchup_active: bool) -> u64 {
    if texspk_flat() {
        return base_cap_ms;
    }
    texspk_cap_ms(base_cap_ms, vram_budget, room, pressured, catchup_active)
}

/// A run's time within the frame's cap of `cap_ms` milliseconds when the
/// frame's runs took `spent_ns` nanoseconds already: no more than `span`.
fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

/// Effective per-frame texture pass cap in milliseconds from the configured
/// `ARDEN_TEXSPK_PASS_MS` baseline.
///
/// Cards with > 12 GiB VRAM and free room get twice the baseline cap (capped
/// at 1000 ms) so larger staging budgets can drain, and an active catch-up
/// burst (`on_time >= 1024`, `room`, not pressured) triples the baseline cap
/// instead of being clamped back down to the calm-frame cap. Cards at
/// `<= 12 GiB`, full cards (`!room`), or pressured host RAM keep the baseline
/// cap.
fn texspk_cap_ms(
    base_cap_ms: u64,
    vram_budget: Option<u64>,
    room: bool,
    pressured: bool,
    catchup_active: bool,
) -> u64 {
    const GIB: u64 = 1 << 30;
    if !room || pressured {
        return base_cap_ms;
    }
    let scaled = if catchup_active {
        base_cap_ms.saturating_mul(3)
    } else if vram_budget.is_some_and(|b| b > 12 * GIB) {
        base_cap_ms.saturating_mul(2)
    } else {
        base_cap_ms
    };
    scaled.min(1000)
}

/// Preserve the existing per-axis clamp and check the grid before submitting it.
fn direct_mesh_grid(groups: [u32; 3]) -> Option<([u32; 3], u32)> {
    // DirectX-Headers d3d12.h. The pinned windows bindings omit this constant.
    const D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID: u64 = 0x3f_ffff;
    let dims = groups.map(|n| n.min(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION));
    let [x, y, z] = dims.map(u64::from);
    let total = x * y * z;
    (total <= D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID).then_some((dims, total as u32))
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::{SharedTables, staging_budget_per_frame};

    /// `ARDEN_TABLES_LIGHT_READY`: a view the list made readable is known
    /// by its record, as what it was read and with which depth target only
    /// tested, while the list's epoch stands; another epoch knows nothing of
    /// it, and forgets it.
    #[test]
    fn a_view_made_readable_is_known_by_its_record_for_the_lists_epoch() {
        let key = (0x4000_0001_0000_0007u64, super::ready_kind(super::ResourceType::Srv), 0usize);
        assert_eq!(super::ready_view(1, 71, key), None);
        super::note_ready_view(1, 71, key, false);
        assert_eq!(super::ready_view(1, 71, key), Some(false));
        assert_eq!(super::ready_view(1, 71, (key.0, super::ready_kind(super::ResourceType::Sampler), key.2)), None, "read as another kind");
        assert_eq!(super::ready_view(1, 71, (key.0, key.1, 0x5000)), None, "with a depth target only tested");
        super::note_ready_view(1, 71, (key.0, key.1, 0x5000), true);
        assert_eq!(super::ready_view(1, 71, (key.0, key.1, 0x5000)), Some(true), "which this view is");
        assert_eq!(super::ready_view(1, 72, key), None, "something changed in the list");
        super::note_ready_view(1, 72, (key.0 + 1, key.1, key.2), false);
        assert_eq!(super::ready_view(1, 71, key), None);
        assert_eq!(super::ready_view(1, 72, key), None, "what the other epoch knew is forgotten");
        // Off, another list's note forgets this one's, as before.
        super::note_ready_view(2, 90, key, false);
        assert_eq!(super::ready_view(1, 72, (key.0 + 1, key.1, key.2)), None, "forgotten for another list");
    }

    /// `ARDEN_READY_LISTS`: a list thread that goes from list to list keeps
    /// what each made readable for its epoch; a list's memo at an earlier
    /// epoch is no use, and the oldest go once more lists than kept went by.
    #[test]
    fn a_thread_keeps_what_each_list_made_readable_for_its_epoch() {
        super::READY_LISTS_HERE.set(true);
        let key = (0x4000_0002_0000_0009u64, super::ready_kind(super::ResourceType::Srv), 0usize);
        super::note_ready_view(10, 1000, key, false);
        super::note_ready_view(11, 1100, (key.0 + 1, key.1, key.2), true);
        assert_eq!(super::ready_view(10, 1000, key), Some(false), "list 10, back at its epoch");
        assert_eq!(super::ready_view(11, 1100, (key.0 + 1, key.1, key.2)), Some(true), "list 11 too");
        assert_eq!(super::ready_view(10, 1000, (key.0 + 1, key.1, key.2)), None, "what list 11 made is its own");
        // List 10 moved on: its new epoch knows nothing, and the old one is gone.
        super::note_ready_view(10, 1001, (key.0 + 2, key.1, key.2), false);
        assert_eq!(super::ready_view(10, 1001, key), None);
        assert_eq!(super::ready_view(10, 1000, key), None, "an earlier epoch of the same list");
        assert_eq!(super::ready_view(11, 1100, (key.0 + 1, key.1, key.2)), Some(true));
        // More lists than are kept: the oldest goes.
        for list in 20..20 + super::READY_LISTS_MOST {
            super::note_ready_view(list, 2000 + list as u64, key, false);
        }
        super::note_ready_view(99, 9900, key, false);
        assert_eq!(super::ready_view(11, 1100, (key.0 + 1, key.1, key.2)), None, "the oldest went");
        assert_eq!(super::ready_view(20 + super::READY_LISTS_MOST - 1, 2000 + (20 + super::READY_LISTS_MOST - 1) as u64, key), Some(false));
        super::READY_LISTS_HERE.set(false);
    }

    /// `ARDEN_TABLES_LIGHT`: a list reads a host buffer through one slot
    /// that shows all of it, the one every list uses
    /// (`ARDEN_TABLES_LIGHT_HOMES`; a second list finds the first one's,
    /// and it stays when the first list's slots go back) or, without that,
    /// one of its own dynamic slots; and it has a slot of its own that reads
    /// zeros. Once its slots went back nothing is known by them.
    #[test]
    fn a_list_has_one_home_for_each_host_buffer_until_its_slots_go_back() {
        let Some(heap) = crate::descriptor::host::HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let host = crate::host::host().expect("the heap's host");
        let (Some((a, _)), Some((b, _))) = (host.upload_buffer_own(4096), host.upload_buffer_own(1 << 16)) else {
            return;
        };
        // (No title heap is registered at this address: the slots stay taken
        // in the test's host heap when the state gives its own back.)
        let base = 0x1000usize;
        let shared = crate::light::homes_shared();
        let mut state = super::State::default();
        let first = state.light_home(base, &heap, Some(&a)).expect("a free slot");
        assert!(first >= heap.count(), "a dynamic slot");
        assert_eq!(state.light_home(base, &heap, Some(&a)), Some(first), "the same buffer again");
        let second = state.light_home(base, &heap, Some(&b)).expect("a free slot");
        let zeros = state.light_home(base, &heap, None).expect("a free slot");
        assert!(first != second && first != zeros && second != zeros);
        assert_eq!(state.light_home(base, &heap, None), Some(zeros));
        assert!(state.light_home(base + 0x1000, &heap, Some(&a)).is_some_and(|other| other != first), "another heap's slot");
        // (A shared home is no list's own: only the slot of zeros is.)
        assert_eq!(state.dynamic.len(), if shared { 1 } else { 4 }, "its own are held as the list's other dynamic slots are");
        let mut other = super::State::default();
        let theirs = other.light_home(base, &heap, Some(&a)).expect("a free slot");
        assert_eq!(theirs == first, shared, "another list uses the same home if homes are shared");
        state.tables_done(true);
        assert!(state.dynamic.is_empty());
        let after = state.light_home(base, &heap, Some(&a)).expect("a free slot");
        if shared {
            assert_eq!(after, first, "the home stayed for the lists that use it");
        } else {
            assert!(![first, second, zeros, theirs].contains(&after), "made again, in a slot the list holds now");
        }
    }

    #[test]
    fn shared_tables_go_back_with_the_last_list() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 4, 9)));
        assert_eq!(shared.found(5, a, 7), None);
        shared.added(5, a, 7, 100, 4);
        // Same records at another table, another title heap or another host
        // heap: not the same table.
        assert_eq!(shared.found(5, b, 7), None);
        assert_eq!(shared.found(5, (2, a.1), 7), None);
        assert_eq!(shared.found(5, a, 8), None);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.dropped(1, 7, 100, false), None);
        assert_eq!(shared.dropped(1, 7, 100, false), None);
        // The next frame makes its own; the last list still using the old
        // run gives it back.
        assert_eq!(shared.found(6, a, 7), None);
        assert_eq!(shared.dropped(1, 7, 100, false), Some(4));
        assert_eq!(shared.dropped(1, 7, 100, false), None);
        // Two lists that made the same table at once: each run goes back
        // with its own list, and the one found later is the last made.
        shared.added(6, a, 7, 200, 4);
        shared.added(6, a, 7, 300, 4);
        assert_eq!(shared.found(6, a, 7), Some(300));
        assert_eq!(shared.dropped(1, 7, 200, false), Some(4));
        assert_eq!(shared.found(6, a, 7), Some(300));
        assert_eq!(shared.dropped(1, 7, 300, false), None);
        assert_eq!(shared.dropped(1, 7, 300, false), None);
        assert_eq!(shared.dropped(1, 7, 300, false), Some(4));
        assert_eq!(shared.found(6, a, 7), None);
        assert!(shared.gone.is_empty());
    }

    #[test]
    fn same_records_at_another_table_are_found_until_their_run_goes() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 4, 9)));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        shared.added(5, a, 7, 100, 4);
        // Another table of the same records, not another heap, host heap,
        // count or contents.
        assert_eq!(shared.found(5, b, 7), None);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(100));
        assert_eq!(shared.found_same(5, 2, 7, 4, 9), None);
        assert_eq!(shared.found_same(5, 1, 8, 4, 9), None);
        assert_eq!(shared.found_same(5, 1, 7, 8, 9), None);
        assert_eq!(shared.found_same(5, 1, 7, 4, 7), None);
        // Parked, it is used again; once it goes back, it is not found.
        assert_eq!(shared.dropped(1, 7, 100, true), None);
        assert_eq!(shared.dropped(1, 7, 100, true), None);
        assert_eq!(shared.parked, 1);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(100));
        assert_eq!(shared.parked, 0);
        assert_eq!(shared.dropped(1, 7, 100, false), Some(4));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        // The last made of the same records is the one found; a parked
        // run unparked for room is not.
        shared.added(5, a, 7, 200, 4);
        shared.added(5, b, 7, 300, 4);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(300));
        assert_eq!(shared.dropped(1, 7, 300, true), None);
        assert_eq!(shared.dropped(1, 7, 300, true), None);
        assert!(shared.unparked(Some((1, 7))));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        // Nor one of a frame gone by.
        assert_eq!(shared.found_same(6, 1, 7, 4, 9), None);
        assert_eq!(shared.dropped(1, 7, 200, true), Some(4));
    }

    #[test]
    fn parked_tables_wait_for_the_next_list_or_frame() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 8, 9)));
        shared.added(5, a, 7, 100, 4);
        shared.added(5, b, 7, 200, 8);
        // The list that made them has run: they stay for a later list.
        assert_eq!(shared.dropped(1, 7, 100, true), None);
        assert_eq!(shared.dropped(1, 7, 200, true), None);
        assert_eq!(shared.parked, 2);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.parked, 1);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.dropped(1, 7, 100, true), None);
        assert_eq!(shared.dropped(1, 7, 100, true), None);
        // No room in another title heap or host heap leaves them; in theirs
        // they go.
        assert!(!shared.unparked(Some((2, 7))));
        assert!(!shared.unparked(Some((1, 8))));
        assert!(shared.unparked(Some((1, 7))));
        assert_eq!(shared.parked, 0);
        shared.gone.sort_unstable();
        assert_eq!(std::mem::take(&mut shared.gone), [(1, 7, 100, 4), (1, 7, 200, 8)]);
        assert_eq!(shared.found(5, a, 7), None);
        // A run parked at the end of a frame goes back with the next.
        shared.added(5, a, 7, 300, 4);
        assert_eq!(shared.dropped(1, 7, 300, true), None);
        assert_eq!(shared.found(6, a, 7), None);
        assert_eq!(shared.gone, [(1, 7, 300, 4)]);
        assert_eq!(shared.parked, 0);
        // Of a frame gone by, nothing is parked.
        shared.gone.clear();
        shared.added(6, a, 7, 400, 4);
        assert_eq!(shared.found(7, b, 7), None);
        assert_eq!(shared.dropped(1, 7, 400, true), Some(4));
        assert_eq!(shared.parked, 0);
    }

    #[test]
    fn direct_mesh_grid_limits() {
        use super::direct_mesh_grid;
        assert_eq!(direct_mesh_grid([2047, 2049, 1]), Some(([2047, 2049, 1], 4_194_303)));
        assert_eq!(direct_mesh_grid([2048, 2048, 1]), None);
        assert_eq!(direct_mesh_grid([u32::MAX; 3]), None);
        assert_eq!(direct_mesh_grid([65_536, 1, 1]), Some(([65_535, 1, 1], 65_535)));
        assert_eq!(direct_mesh_grid([4, 0, 2]), Some(([4, 0, 2], 0)));
        assert_eq!(direct_mesh_grid([4, 3, 0]), Some(([4, 3, 0], 0)));
    }

    #[test]
    fn view_address_snapshot_resolves_each_descriptor_once() {
        use super::{RootType, USER_VIEW_ADDRESS, UserData, snapshot_view_addresses};
        let word = |index, slot, dword, kind| UserData { index, slot, dword, root: RootType::Other(kind) };
        let data = [
            word(0, 1, 4, USER_VIEW_ADDRESS + 1),
            word(1, 1, 8, USER_VIEW_ADDRESS),
            word(2, 1, 4, USER_VIEW_ADDRESS),
            word(3, 2, 4, USER_VIEW_ADDRESS + 1),
            word(4, 3, 4, USER_VIEW_ADDRESS + 4),
        ];
        let mut seen = Vec::new();
        let addresses = snapshot_view_addresses(&data, |slot, dword| {
            seen.push((slot, dword));
            (seen.len() as u64) << 32 | u64::from(dword)
        });
        assert_eq!(seen, [(1, 4), (1, 8), (2, 4)]);
        assert_eq!(&*addresses, &[(seen[0], 0x1_0000_0004), (seen[1], 0x2_0000_0008), (seen[2], 0x3_0000_0004)]);
    }

    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use super::pass_span_left;
        use std::time::Duration;
        let ms = Duration::from_millis;
        // The first run of a frame: the run's own time, or the cap if less.
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        // Later runs: what the frame has left.
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        // Spent: nothing (the run stops at its first slot).
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    #[test]
    fn texspk_cap_scales_with_vram_and_catchup() {
        use super::texspk_cap_ms;
        const GIB: u64 = 1 << 30;
        // 12 GiB baseline keeps 8 ms when calm and scales to 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, false), 8);
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, true), 24);
        // >12 GiB (e.g. 16 GiB RTX 5080) with room doubles calm cap to 16 ms, 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, false), 16);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, true), 24);
        // Full card or host-RAM pressure never expands the cap.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), false, false, true), 8);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, true, true), 8);
        // Clamped at 1000 ms.
        assert_eq!(texspk_cap_ms(600, Some(16 * GIB), true, false, true), 1000);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// The bake's decoration records: the range at byte 0x78 of its
    /// constants, only a plausible one.
    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        use super::bake_record_range;
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty, reversed, implausibly long, or not there.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    /// Slot numbers among a bake's words: each once in the order they come,
    /// not 0, only those that hold a texture view, at most 1,024.
    #[test]
    fn bake_candidates_are_texture_slots_once() {
        use super::bake_candidates;
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }

    /// `OMSetRenderTargets` records references to the bound render-target and
    /// depth-stencil host textures straight onto the command list. Even when no
    /// draw runs with them (dropped draws or later target switches) and the
    /// title releases the resources before submission, the list must keep both
    /// host textures alive until `reset` releases them cleanly.
    #[test]
    fn render_and_depth_targets_stay_alive_until_list_reset() {
        use super::State;
        use crate::object::{S_OK, This};
        use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
        use windows::core::Interface;

        type Release = extern "system" fn(This) -> u32;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();

        let null = std::ptr::null();
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let make_target = |format: u32, flags: u32| -> This {
            let heap_props: [u32; 5] = [1, 0, 0, 0, 0];
            let desc: [u32; 14] = [
                3,
                0,
                0,
                0,
                16,
                0,
                16,
                1 | (1 << 16),
                format,
                1,
                0,
                0,
                flags,
                0,
            ];
            let mut out = null;
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    heap_props.as_ptr().cast(),
                    0,
                    desc.as_ptr().cast(),
                    0,
                    null.cast(),
                    &res_iid,
                    &mut out,
                ),
                S_OK
            );
            out
        };
        let release = |o: This| crate::object::slot::<Release>(o, 0x10)(o);
        let com_refs = |r: &ID3D12Resource| -> u32 {
            // SAFETY: `r` is a live COM object; one reference is added and released.
            unsafe {
                let raw = r.as_raw();
                let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
                ((**unknown).AddRef)(raw);
                ((**unknown).Release)(raw)
            }
        };

        let mut rtv_slot = [0u64; 16];
        let mut dsv_slot = [0u64; 16];
        let rtv = rtv_slot.as_mut_ptr() as u64;
        let dsv = dsv_slot.as_mut_ptr() as u64;

        // Part 1: bind RTV + DSV, switch away, release both title resources
        // with no probe held, close, and submit — D3D12 debug layer flags a
        // deleted resource on `Close` if the command list did not retain them.
        let rt1 = make_target(28, 1); // DXGI_FORMAT_R8G8B8A8_UNORM, ALLOW_RENDER_TARGET
        let ds1 = make_target(40, 2); // DXGI_FORMAT_D32_FLOAT, ALLOW_DEPTH_STENCIL
        crate::descriptor::create_rtv(null, rt1, std::ptr::null(), rtv);
        crate::descriptor::create_dsv(null, ds1, std::ptr::null(), dsv);
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_targets(&list, &[rtv], dsv);
        state.set_targets(&list, &[], 0);
        assert_eq!(release(rt1), 0);
        assert_eq!(release(ds1), 0);
        list.close();
        assert_eq!(
            host.log_messages(),
            None,
            "releasing bound render/depth targets before submission must not trigger D3D12 errors"
        );
        host.execute(&[&list]);
        assert_eq!(
            host.log_messages(),
            None,
            "submitting a list whose bound render/depth targets were released must stay valid"
        );
        list.reset();

        // Part 2: verify exact COM reference retention on the list across
        // target switch + submission and clean release on `HostList::reset`.
        let rt2 = make_target(28, 1);
        let ds2 = make_target(40, 2);
        crate::descriptor::create_rtv(null, rt2, std::ptr::null(), rtv);
        crate::descriptor::create_dsv(null, ds2, std::ptr::null(), dsv);
        let probe_rt = crate::resource::host_resource(rt2).cloned().expect("host RT");
        let probe_ds = crate::resource::host_resource(ds2).cloned().expect("host DS");
        let rt_base = com_refs(&probe_rt);
        let ds_base = com_refs(&probe_ds);
        state.reset(null);
        state.set_targets(&list, &[rtv], dsv);
        state.set_targets(&list, &[], 0);
        assert_eq!(
            com_refs(&probe_rt),
            rt_base + 1,
            "command list must keep bound render target alive after switching targets"
        );
        assert_eq!(
            com_refs(&probe_ds),
            ds_base + 1,
            "command list must keep bound depth target alive after switching targets"
        );
        assert_eq!(release(rt2), 0);
        assert_eq!(release(ds2), 0);
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        let rt_before_reset = com_refs(&probe_rt);
        let ds_before_reset = com_refs(&probe_ds);
        assert!(rt_before_reset > 1);
        assert!(ds_before_reset > 1);
        list.reset();
        assert_eq!(
            com_refs(&probe_rt),
            rt_before_reset - 1,
            "list reset must release its reference to the bound render target"
        );
        assert_eq!(
            com_refs(&probe_ds),
            ds_before_reset - 1,
            "list reset must release its reference to the bound depth target"
        );
        drop((probe_rt, probe_ds));
    }

    #[test]
    fn rectangle_vertex_bounds_widens_first_plus_count() {
        use super::{VertexView, rectangle_vertex_bounds};
        let view = VertexView {
            address: 0x1000_0000,
            size: 96,
            stride: 16,
        };
        assert_eq!(rectangle_vertex_bounds(view, 3, 1), Some((0x1000_0010, 48, 96)));
        assert_eq!(rectangle_vertex_bounds(view, 3, u32::MAX - 2), None);
        assert_eq!(rectangle_vertex_bounds(view, u32::MAX, 1), None);
        let wrap_addr = VertexView {
            address: u64::MAX - 16,
            ..view
        };
        assert_eq!(rectangle_vertex_bounds(wrap_addr, 3, 2), None);
        assert_eq!(rectangle_vertex_bounds(wrap_addr, 3, 0), None);
        let wide = VertexView {
            size: u32::MAX,
            stride: 0x4000_0000,
            ..view
        };
        assert_eq!(rectangle_vertex_bounds(wide, 3, 0), None);
    }

    #[cfg(windows)]
    fn test_title_list(kind: u32, pipeline: crate::object::This) -> (crate::object::This, crate::object::This) {
        use crate::object::{IUNKNOWN, S_OK};
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            crate::list::create_allocator(null, kind, &IUNKNOWN, &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            crate::list::create_list(null, 0, kind, allocator, pipeline, &IUNKNOWN, &mut list),
            S_OK
        );
        (list, allocator)
    }

    #[cfg(windows)]
    fn test_release(object: crate::object::This) {
        use crate::object::{This, slot};
        assert_eq!(slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
    }

    /// A Wave32 compute shader that stores a literal to the buffer UAV at table slot 0.
    #[cfg(windows)]
    fn test_store_pipeline(value: u32) -> crate::object::This {
        use crate::object::{IUNKNOWN, S_OK, This};
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_02FF, value, // v_mov_b32 v0, literal
            0xE070_0000, 0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let packet = [0u32, 0, 0, 0x0001_0001, 0x0010_0001, 0, 5 << 1];
        let meta = [
            0x403, 36, code.len() as u32, 0, 0, 0x0001_0440,
            // Resource record: a 4-dword UAV in the table passed in s4.
            0x41, 0x0303, 0, 0, 1, 0x0404, u32::MAX, 0,
        ];
        let code_offset = 64 + size_of_val(&packet) as u32;
        let meta_offset = code_offset + size_of_val(&code) as u32;
        let directory = [
            u32::from_le_bytes(*b"FSPX"), 1, 3, meta_offset + size_of_val(&meta) as u32,
            0, 64, size_of_val(&packet) as u32, 0,
            6, code_offset, size_of_val(&code) as u32, 0,
            7, meta_offset, size_of_val(&meta) as u32, 0,
        ];
        let part_size = directory[3];
        let header = [
            u32::from_le_bytes(*b"DXBC"), 0, 0, 0, 0, 1, 44 + part_size, 1, 36,
            u32::from_le_bytes(*b"ACCC"), part_size,
        ];
        let bytes: Vec<_> = header
            .into_iter()
            .chain(directory)
            .chain(packet)
            .chain(code)
            .chain(meta)
            .flat_map(u32::to_le_bytes)
            .collect();
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let desc = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let mut pipeline = null;
        assert_eq!(
            crate::pipeline::create_compute(
                null,
                std::ptr::from_ref(&desc).cast(),
                &IUNKNOWN,
                &mut pipeline
            ),
            S_OK
        );
        let started = std::time::Instant::now();
        while crate::pipeline::host_pipeline(pipeline).is_none() {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "the host did not make the compute pipeline"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        pipeline
    }

    #[cfg(windows)]
    #[test]
    fn clear_state_switches_compute_pipeline_without_losing_recorded_work() {
        use crate::object::{HRESULT, IUNKNOWN, S_OK, This, slot};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();
        let expected = [0x1357_9bdfu32, 0x2468_ace0];
        let [a, b] = expected.map(test_store_pipeline);
        let (list, allocator) = test_title_list(2, a);

        let heap_desc: [u32; 8] = [0, 64, 1, 1, 0, 0, 0, 0];
        let mut heap = std::ptr::null();
        assert_eq!(
            crate::descriptor::create_heap(std::ptr::null(), heap_desc.as_ptr().cast(), &IUNKNOWN, &mut heap),
            S_OK
        );
        let start = crate::descriptor::heap(heap).start;
        let handles = [start, start + 32];
        let buffers = [crate::resource::test_buffer(64), crate::resource::test_buffer(64)];
        let ptrs = buffers.map(|buf| {
            let (ptr, _) = crate::resource::buffer_bytes(buf).expect("test buffer bytes");
            // SAFETY: 64 bytes of committed test buffer memory.
            unsafe { ptr.write_bytes(0, 64) };
            ptr
        });
        let uav = [39u32, 1, 0, 0, 1, 0, 0, 0, 1, 0];
        let heaps = slot::<extern "system" fn(This, u32, *const This)>(list, 0x100);
        let table = slot::<extern "system" fn(This, u32, u64)>(list, 0x118);
        let dispatch = slot::<extern "system" fn(This, u32, u32, u32)>(list, 0x70);
        let record = |buffer, handle| {
            let null = std::ptr::null();
            crate::descriptor::create_uav(null, buffer, null, &uav, handle);
            heaps(list, 1, &heap);
            table(list, 0, handle);
            dispatch(list, 1, 1, 1);
        };
        record(buffers[0], handles[0]);
        slot::<extern "system" fn(This, This)>(list, 0x58)(list, b);
        record(buffers[1], handles[1]);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        test_release(a);
        test_release(b);
        host.execute(&[crate::list::host_list(list).expect("host list")]);
        assert_eq!(host.log_messages(), None);

        // SAFETY: both test buffers are mapped and the GPU has finished.
        let results = ptrs.map(|ptr| unsafe { ptr.cast::<u32>().read_volatile() });
        assert_eq!(results, expected);
        for object in [list, allocator, heap, buffers[0], buffers[1]] {
            test_release(object);
        }
    }

    #[cfg(windows)]
    #[test]
    fn clear_state_clears_graphics_bindings_retains_allocations_and_ignores_closed() {
        use super::FreshTable;
        use crate::object::{HRESULT, S_OK, This, slot};
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();
        let null = std::ptr::null();
        let (list, allocator) = test_title_list(0, null);
        crate::list::with_state(list, |host_list, state| {
            state.pipeline = 1;
            state.set_sample_mask(0x3);
            state.heaps = [0x100, 0x200];
            state.set_constants(false, 0, &[5], 0);
            state.set_view(true, 0, 7);
            state.vertex[0].address = 8;
            state.index.address = 16;
            state.targets.push(1);
            state.depth = 1;
            state.depth_state = 0x10;
            state.targets_synced = true;
            state.last_depth_state = 0x10;
            state.set_topology(host_list, 4);
            state.set_viewports(
                host_list,
                &[D3D12_VIEWPORT {
                    Width: 1.0,
                    Height: 1.0,
                    MaxDepth: 1.0,
                    ..Default::default()
                }],
            );
            state.set_scissors(
                host_list,
                &[RECT { right: 1, bottom: 1, ..Default::default() }],
            );
            state.set_blend_factor(host_list, Some(&[0.5; 4]));
            state.set_stencil_ref(host_list, 1);
            state.set_depth_bounds(host_list, 0.25, 0.75);
            state.host_pipeline = 1;
            state.host_roots = [1; 2];
            state.host_heaps = [1; 2];
            state.host_heaps_set = true;
            state.fresh_tables.insert(
                (1, 2, 3),
                FreshTable {
                    first: 4,
                    epoch: 5,
                    ready: Vec::new(),
                },
            );
            state.root_views.insert((0x1000, 1), (2, 3, 4, 5));
        });

        let clear = slot::<extern "system" fn(This, This)>(list, 0x58);
        clear(list, null);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, 0);
            assert_eq!(state.sample_mask, None);
            assert_eq!(state.heaps, [0; 2]);
            assert!(state.graphics.is_empty() && state.compute.is_empty());
            assert!(state.vertex.iter().all(|v| v.address == 0));
            assert_eq!(state.index.address, 0);
            assert!(state.targets.is_empty());
            assert_eq!(state.depth, 0);
            assert_eq!(state.depth_state, 0);
            assert!(!state.targets_synced);
            assert_eq!(state.last_depth_state, 0);
            assert_eq!(state.topology, 0);
            assert!(!state.topology_set);
            assert!(state.host_targets.is_none());
            assert!(state.target_bounds.is_none());
            assert!(state.viewports.is_empty());
            assert!(state.scissors.is_empty() && state.host_scissors.is_empty());
            assert_eq!(state.blend, None);
            assert_eq!(state.stencil, None);
            assert_eq!(state.depth_bounds, None);
            assert_eq!(state.host_pipeline, 0);
            assert_eq!(state.host_roots, [0; 2]);
            assert_eq!(state.host_heaps, [0; 2]);
            assert!(!state.host_heaps_set);
            assert_eq!(state.fresh_tables.get(&(1, 2, 3)).map(|t| t.first), Some(4));
            assert_eq!(state.root_views.get(&(0x1000, 1)), Some(&(2, 3, 4, 5)));
        });

        // Calling ClearState after Close must be ignored cleanly.
        let pso = test_store_pipeline(0x1111_2222);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        clear(list, pso);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, 0);
        });
        assert_eq!(host.log_messages(), None);

        // Reset re-opens the list so ClearState applies again.
        assert_eq!(
            slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50)(list, allocator, null),
            S_OK
        );
        clear(list, pso);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, pso as usize);
        });
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        assert_eq!(host.log_messages(), None);

        test_release(pso);
        test_release(list);
        test_release(allocator);
    }
}

#[cfg(test)]
mod scissor_clamp_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::s;

    #[test]
    fn scissors_clamp_to_smallest_target_and_preserve_unbounded_draws() {
        let full_1440p = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        assert_eq!(clamp_scissor(full_1440p, None), full_1440p);
        assert_eq!(
            clamp_scissor(full_1440p, Some((1706, 960))),
            RECT { left: 0, top: 0, right: 1706, bottom: 960 }
        );
        let inside = RECT { left: 531, top: 0, right: 1200, bottom: 800 };
        assert_eq!(clamp_scissor(inside, Some((1706, 960))), inside);
        let straddling = RECT { left: 531, top: 0, right: 1789, bottom: 1337 };
        assert_eq!(
            clamp_scissor(straddling, Some((1706, 960))),
            RECT { left: 531, top: 0, right: 1706, bottom: 960 }
        );
        let negative = RECT { left: -16, top: -8, right: 2560, bottom: 1440 };
        assert_eq!(
            clamp_scissor(negative, Some((1706, 960))),
            RECT { left: 0, top: 0, right: 1706, bottom: 960 }
        );
        let outside = RECT { left: 1800, top: 1000, right: 2560, bottom: 1440 };
        assert_eq!(
            clamp_scissor(outside, Some((1706, 960))),
            RECT { left: 1706, top: 960, right: 1706, bottom: 960 }
        );
    }

    /// Reproduces a reported DLSS Quality scenario (`2560x1440` viewport and
    /// scissor over a `1706x960` render target, switching targets in both
    /// orders, mip-sliced RTVs, and `State::replay`) on the hardware GPU with
    /// the D3D12 debug layer enabled when installed, asserting zero `id=1378`
    /// (`DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA`) warnings or errors.
    #[test]
    fn oversized_2560x1440_viewport_and_scissor_on_1706x960_target_runs_cleanly() {
        // SAFETY: optional debug-layer enablement before creating devices.
        unsafe {
            let mut dbg: Option<ID3D12Debug> = None;
            // Only when asked: the layer turned on after the host device was made (an
            // earlier test in this process) removes that device, and every later GPU
            // test fails (ARDEN_TEST_DEBUG_LAYER=1, the test alone).
            if std::env::var_os("ARDEN_TEST_DEBUG_LAYER").is_some_and(|v| v == "1")
                && D3D12GetDebugInterface(&mut dbg).is_ok()
                && let Some(d) = &dbg
            {
                d.EnableDebugLayer();
            }
        }
        let Some(host) = crate::host::host() else {
            return;
        };

        // 1. Verify `State` target/scissor tracking across all bind orders, mip slices, and `replay`.
        let make_title_rt = |width: u64, height: u32, mips: u16| -> This {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: mips,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            };
            let mut out: This = std::ptr::null();
            let hr = crate::resource::create_committed(
                std::ptr::null(),
                (&raw const heap).cast(),
                0,
                (&raw const desc).cast(),
                0x4,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out,
            );
            assert_eq!(hr, crate::object::S_OK);
            out
        };
        let rt_960 = make_title_rt(1706, 960, 1);
        let rt_1440 = make_title_rt(2560, 1440, 1);
        let rt_mipped = make_title_rt(2048, 2048, 4);
        let mut rtv_slots = vec![[0u64; 16]; 3];
        let h_960 = rtv_slots[0].as_mut_ptr() as u64;
        let h_1440 = rtv_slots[1].as_mut_ptr() as u64;
        let h_mip2 = rtv_slots[2].as_mut_ptr() as u64;
        crate::descriptor::create_rtv(std::ptr::null(), rt_960, std::ptr::null(), h_960);
        crate::descriptor::create_rtv(std::ptr::null(), rt_1440, std::ptr::null(), h_1440);
        // R8G8B8A8_UNORM (28), TEXTURE2D (4), MipSlice = 2 (512x512), PlaneSlice = 0
        let mip2_desc = [28u32, 4, 2, 0, 0, 0];
        crate::descriptor::create_rtv(std::ptr::null(), rt_mipped, &mip2_desc, h_mip2);

        let vp_1440 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let sc_1440 = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let sc_960 = RECT { left: 0, top: 0, right: 1706, bottom: 960 };

        let list1 = host.new_list().expect("host list");
        let mut state = State::default();
        // Order A: viewport & scissor set BEFORE binding the 1706x960 target.
        state.set_viewports(&list1, &[vp_1440]);
        state.set_scissors(&list1, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_1440]);
        state.set_targets(&list1, &[h_960], 0);
        assert_eq!(state.scissors, vec![sc_1440], "title scissor must remain untouched");
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960], "host scissor must clamp to 1706x960 target");

        // Switching to a 2560x1440 target without re-setting scissors widens back to 2560x1440.
        state.set_targets(&list1, &[h_1440], 0);
        assert_eq!(state.target_bounds, Some((2560, 1440)));
        assert_eq!(state.host_scissors, vec![sc_1440]);

        // Multiple targets (2560x1440 + 1706x960): clamps to the smallest (1706x960).
        state.set_targets(&list1, &[h_1440, h_960], 0);
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960]);

        // Mip-sliced RTV (MipSlice = 2 of 2048x2048 => 512x512).
        state.set_targets(&list1, &[h_mip2], 0);
        assert_eq!(state.target_bounds, Some((512, 512)));
        assert_eq!(state.host_scissors, vec![RECT { left: 0, top: 0, right: 512, bottom: 512 }]);

        // Order B + replay onto a second host list: 1706x960 target bound first, then 2560x1440 scissor.
        state.set_targets(&list1, &[h_960], 0);
        state.set_scissors(&list1, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_960]);
        list1.close();

        let list2 = host.new_list().expect("second host list");
        state.replay(&list2);
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960]);
        list2.close();

        // Command-list reuse via `State::reset` must clear `target_bounds` and `host_scissors`.
        state.reset(std::ptr::null());
        assert_eq!(state.target_bounds, None);
        assert!(state.host_scissors.is_empty());
        let list3 = host.new_list().expect("third host list");
        state.set_scissors(&list3, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_1440], "after reset, unbounded scissors must not stay clamped");
        list3.close();

        // 2. Execute the actual draw on a standalone hardware device + InfoQueue and read back corner texels.
        let Some((adapter, _, _)) = arden_shader::emit::host::hardware_adapter() else {
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain hardware device creation.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let Some(device) = device else { return };
        let info = device.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &info {
            // SAFETY: clears startup messages before recording.
            unsafe { q.ClearStoredMessages() };
        }

        const SHADER: &[u8] = br#"
#define RS "RootFlags(0)"
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
float4 ps() : SV_Target { return float4(0, 1, 0, 1); }
"#;
        // SAFETY: compiles a minimal fullscreen triangle PSO, draws with a 2560x1440 viewport
        // and clamped scissor onto 1706x960, and verifies InfoQueue + pixel readback.
        unsafe {
            let compile = |entry, target| -> ID3DBlob {
                let mut blob = None;
                D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), s!("sc"), None, None, entry, target, 0, 0, &mut blob, None).unwrap();
                blob.unwrap()
            };
            let (vs, ps) = (compile(s!("vs"), s!("vs_5_1")), compile(s!("ps"), s!("ps_5_1")));
            let vs_bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, vs_bytes).unwrap();
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.GetBufferPointer(), BytecodeLength: vs.GetBufferSize() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.GetBufferPointer(), BytecodeLength: ps.GetBufferSize() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).unwrap();

            let clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            };
            let mut target: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 1706,
                        Height: 960,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&clear),
                    &mut target,
                )
                .unwrap();
            let target = target.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);

            let mut readback: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
            let readback = readback.unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso).unwrap();

            let bounds = rtv_bounds(&target, None);
            assert_eq!(bounds, Some((1706, 960)));
            let clamped = clamp_scissor(sc_1440, bounds);
            assert_eq!(clamped, sc_960);

            list.ClearRenderTargetView(rtv, &[0.0; 4], None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetGraphicsRootSignature(&root);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[vp_1440]);
            list.RSSetScissorRects(&[clamped]);
            list.DrawInstanced(3, 1, 0, 0);

            if let Some(q) = &info {
                let mut bad = Vec::new();
                for i in 0..q.GetNumStoredMessages() {
                    let mut size = 0;
                    if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buf = vec![0u64; size.div_ceil(8)];
                    let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if q.GetMessage(i, Some(m), &mut size).is_ok()
                        && ((*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                            || (*m).ID == D3D12_MESSAGE_ID_DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA)
                    {
                        let text = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength);
                        bad.push(format!("id={} sev={}: {}", (*m).ID.0, (*m).Severity.0, String::from_utf8_lossy(text).trim_end_matches('\0')));
                    }
                }
                q.ClearStoredMessages();
                assert!(bad.is_empty(), "unexpected D3D12 draw validation messages: {bad:?}");
            }

            // Copy bottom-right pixel (1705, 959) to verify rasterization reached the target edge.
            list.ResourceBarrier(&[crate::host::transition(
                &target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let box_ = D3D12_BOX { left: 1705, top: 959, front: 0, right: 1706, bottom: 960, back: 1 };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&box_));
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);

            assert!(device.GetDeviceRemovedReason().is_ok());
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let pixel = ptr.cast::<[u8; 4]>().read();
            readback.Unmap(0, None);
            assert_eq!(pixel, [0, 255, 0, 255]);

            for r in [rt_960, rt_1440, rt_mipped] {
                crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
            }
        }
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[test]
    fn bake_pass_budget_skips_full_heap_when_sources_on() {
        assert_eq!(super::resolve_bake_ms(None, true), 0);
        assert_eq!(super::resolve_bake_ms(None, false), 1500);
        assert_eq!(super::resolve_bake_ms(Some(250), true), 250);
        assert_eq!(super::resolve_bake_ms(Some(0), false), 0);
    }
}

#[cfg(test)]
mod zero_alloc_tests {
    use super::{Few, FreshTable, ReadyReader, host_signature};

    #[test]
    fn fresh_table_fits_single_cache_line_bucket() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }
        const { assert!(std::mem::size_of::<FreshTable>() <= 48); }
        const { assert!(std::mem::size_of::<((u64, u32, u64), FreshTable)>() <= 64); }
    }

    #[test]
    fn ready_reader_layout_and_fresh_table_matching_and_clearing() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }

        let mut table = FreshTable { first: 10, epoch: 0, ready: Vec::new() };
        assert_eq!(table.ready.capacity(), 0);
        let r = |plan: usize, direct_len: u32, stores: bool, tested_depth: usize| ReadyReader {
            plan,
            tested_depth,
            direct_len,
            stores,
            depth: false,
        };

        let r0 = r(0x1000, 4, false, 0);
        let r1 = r(0x1000, 4, true, 0);
        let r2 = r(0x1000, 5, false, 0);
        let r3 = r(0x1000, 4, false, 0xdead);

        assert_eq!(table.find_ready(1, &r0), None);
        table.note_ready(1, r0, false);
        assert_eq!(table.find_ready(1, &r0), Some(false));
        assert_eq!(table.find_ready(1, &ReadyReader { depth: true, ..r0 }), Some(false));
        assert_eq!(table.find_ready(1, &r1), None);
        assert_eq!(table.find_ready(1, &r2), None);
        assert_eq!(table.find_ready(1, &r3), None);

        table.note_ready(1, r1, false);
        table.note_ready(1, r2, true);
        table.note_ready(1, r3, true);
        assert_eq!(table.ready.len(), 4);
        assert_eq!(table.find_ready(1, &r2), Some(true));
        assert_eq!(table.find_ready(1, &r3), Some(true));

        // 5th through 16th are retained; 17th+ are capped at 16.
        for i in 4..20usize {
            table.note_ready(1, r(0x2000 + i, 1, false, 0), i % 2 == 0);
        }
        assert_eq!(table.ready.len(), 16);
        assert_eq!(table.find_ready(1, &r(0x2000 + 15, 1, false, 0)), Some(false));
        assert_eq!(table.find_ready(1, &r(0x2000 + 16, 1, false, 0)), None);

        // Advancing epoch clears previous readers while preserving Vec capacity.
        let cap = table.ready.capacity();
        assert_eq!(table.find_ready(2, &r0), None);
        table.note_ready(2, r3, true);
        assert_eq!(table.epoch, 2);
        assert_eq!(table.ready.len(), 1);
        assert_eq!(table.ready.capacity(), cap);
        assert_eq!(table.find_ready(2, &r3), Some(true));
        assert_eq!(table.find_ready(2, &r0), None);
        assert_eq!(table.find_ready(1, &r3), None);
    }

    #[test]
    fn few_dedup_and_eq_preserve_inline_invariant() {
        // Empty and single-element inline dedup.
        let mut a: Few<u32, 4> = Few::default();
        a.dedup();
        assert!(a.is_empty() && a.many.is_empty());
        a.push(9);
        a.dedup();
        assert_eq!(&*a, &[9]);
        assert!(a.many.is_empty());

        // Inline duplicates and exact-boundary inline dedup.
        let mut b: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 2] {
            b.push(x);
        }
        assert!(b.many.is_empty());
        b.dedup();
        assert_eq!(&*b, &[1, 2]);
        assert!(b.many.is_empty());
        assert_eq!(format!("{b:?}"), "[1, 2]");

        let mut exact: Few<u32, 4> = Few::default();
        for x in [1, 2, 3, 4] {
            exact.push(x);
        }
        assert!(exact.many.is_empty());
        exact.dedup();
        assert_eq!(&*exact, &[1, 2, 3, 4]);
        assert!(exact.many.is_empty());

        // Spilled staying spilled.
        let mut spilled: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4, 4, 5] {
            spilled.push(x);
        }
        assert!(!spilled.many.is_empty());
        spilled.dedup();
        assert_eq!(&*spilled, &[1, 2, 3, 4, 5]);
        assert!(!spilled.many.is_empty());

        // Spilled shrinking to exact inline boundary (`len == N`) moves back inline.
        let mut shrink_exact: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4] {
            shrink_exact.push(x);
        }
        assert!(!shrink_exact.many.is_empty());
        shrink_exact.dedup();
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4]);
        assert!(shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, exact);
        assert_ne!(shrink_exact, b);
        shrink_exact.push(5);
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4, 5]);
        assert!(!shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, spilled);

        // Spilled all-equal shrinks back inline and stays inline on next push.
        let mut all_eq: Few<u32, 4> = Few::default();
        for _ in 0..7 {
            all_eq.push(7);
        }
        assert!(!all_eq.many.is_empty());
        all_eq.dedup();
        assert_eq!(&*all_eq, &[7]);
        assert!(all_eq.many.is_empty());
        all_eq.push(8);
        assert_eq!(&*all_eq, &[7, 8]);
        assert!(all_eq.many.is_empty());
        assert_ne!(all_eq, b);
    }

    #[test]
    fn host_signature_shares_static_com_pointer_across_threads() {
        use windows::core::Interface;

        if crate::host::host().is_none() {
            return; // no host GPU
        }
        const THREADS: usize = 4;
        const DRAW: u32 = 0;
        const DISPATCH: u32 = 2;

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let draw_first = host_signature(DRAW, 16).expect("draw signature");
                    let disp_first = host_signature(DISPATCH, 12).expect("dispatch signature");
                    let draw_raw = draw_first.as_raw() as usize;
                    let disp_raw = disp_first.as_raw() as usize;
                    for _ in 0..32 {
                        let d = host_signature(DRAW, 16).expect("cached draw signature");
                        let c = host_signature(DISPATCH, 12).expect("cached dispatch signature");
                        assert_eq!(d.as_raw() as usize, draw_raw);
                        assert_eq!(c.as_raw() as usize, disp_raw);
                    }
                    (draw_raw, disp_raw)
                })
            })
            .collect();

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("worker thread should exit cleanly"))
            .collect();
        let expected = results[0];
        assert_ne!(expected.0, 0);
        assert_ne!(expected.1, 0);
        assert_ne!(expected.0, expected.1);
        for &r in &results[1..] {
            assert_eq!(r, expected);
        }

        // Verify zero COM refcount churn on repeated TLS cache hits.
        let sig = host_signature(DRAW, 16).expect("main thread draw signature");
        assert_eq!(sig.as_raw() as usize, expected.0);
        let refs_before = crate::host::references(sig);
        for _ in 0..64 {
            let hit = host_signature(DRAW, 16).expect("hot draw signature");
            assert_eq!(hit.as_raw() as usize, expected.0);
        }
        assert_eq!(crate::host::references(sig), refs_before);
    }

    /// Opt-in release microbenchmark comparing per-draw state paths:
    /// baseline (`Vec<u32>` + SipHash + `Arc::clone` + 40-byte tuple) vs
    /// optimized (`Few<u32, 16>` + `AddressHash` + borrowed `&Arc` + 24-byte `ReadyReader`).
    #[test]
    #[ignore]
    fn draw_zero_alloc_bench() {
        use std::collections::HashMap;
        use std::hash::BuildHasherDefault;
        use std::hint::black_box;
        use std::sync::Arc;
        use std::time::Instant;

        const DRAWS: usize = 250_000;
        let keys: [(usize, u64); 16] =
            std::array::from_fn(|i| (0x7fff_0000usize, 0x1_0000_0000u64 + (i as u64) * 0x1000));
        let shadows: [Arc<u64>; 16] = std::array::from_fn(|i| Arc::new(i as u64 + 1));

        let mut base_map: HashMap<(usize, u64), (u32, Option<Arc<u64>>)> = HashMap::new();
        let mut fast_map: HashMap<
            (usize, u64),
            (u32, Option<Arc<u64>>),
            BuildHasherDefault<crate::host::AddressHash>,
        > = HashMap::default();
        for (i, (&key, shadow)) in keys.iter().zip(&shadows).enumerate() {
            base_map.insert(key, (i as u32, Some(shadow.clone())));
            fast_map.insert(key, (i as u32, Some(shadow.clone())));
        }

        // Baseline loop
        let mut base_ready: Vec<((usize, usize, bool, usize), bool)> = Vec::new();
        let mut base_acc = 0u64;
        let t_base = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables
            let mut sel: Vec<u32> = vec![3, 1, 3];
            sel.sort_unstable();
            sel.dedup();
            base_acc = base_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready epoch refresh (40-byte tuple)
            let reader = (0x8000usize + (i & 3), 6usize, false, 0x5000usize);
            if i & 7 == 0 {
                base_ready.clear();
            }
            if let Some((_, depth)) = base_ready.iter().find(|(r, _)| *r == reader) {
                base_acc = base_acc.wrapping_add(u64::from(*depth));
            } else if base_ready.len() < 16 {
                base_ready.push((reader, false));
            }
            // root_srv_slots SipHash + Arc::clone hit
            let lookup = black_box(keys[i & 15]);
            if let Some((slot, shadow)) = base_map.get(&lookup) {
                let cloned = shadow.clone();
                base_acc = base_acc
                    .wrapping_add(u64::from(*slot))
                    .wrapping_add(cloned.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(base_acc);
        let base_ns = t_base.elapsed().as_nanos() as f64;

        // Optimized loop
        let mut fast_table = FreshTable { first: 0, epoch: 0, ready: Vec::new() };
        let mut fast_acc = 0u64;
        let t_fast = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables (zero heap alloc)
            let mut sel: Few<u32, 16> = Few::default();
            sel.push(3);
            sel.push(1);
            sel.push(3);
            if sel.len() > 1 {
                sel.sort_unstable();
                sel.dedup();
            }
            fast_acc = fast_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready packed 24-byte ReadyReader in Vec<ReadyReader>
            let epoch = (i >> 3) as u64 + 1;
            let reader = ReadyReader {
                plan: 0x8000usize + (i & 3),
                tested_depth: 0x5000usize,
                direct_len: 6,
                stores: false,
                depth: false,
            };
            if let Some(depth) = fast_table.find_ready(epoch, &reader) {
                fast_acc = fast_acc.wrapping_add(u64::from(depth));
            } else {
                fast_table.note_ready(epoch, reader, false);
            }
            // root_srv_slots AddressHash + borrowed Arc hit (zero atomic)
            let lookup = black_box(keys[i & 15]);
            if let Some(&(slot, ref shadow)) = fast_map.get(&lookup) {
                fast_acc = fast_acc
                    .wrapping_add(u64::from(slot))
                    .wrapping_add(shadow.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(fast_acc);
        assert_eq!(base_acc, fast_acc);
        let fast_ns = t_fast.elapsed().as_nanos() as f64;

        println!(
            "Per-draw state ({DRAWS} draws): baseline(Vec+SipHash+Arc::clone+40B)={:.1} ns/draw | zero_alloc(Few+AddressHash+borrow+24B)={:.1} ns/draw | speedup={:.2}x",
            base_ns / DRAWS as f64,
            fast_ns / DRAWS as f64,
            base_ns / fast_ns
        );
    }
}

#[cfg(test)]
mod root_cbv_tests {
    use super::{RAW_CBV_ALIGN, root_view_len, root_view_len_at};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState,
        ID3D12RootSignature,
    };
    use windows::core::s;
    use crate::memcalls::sys::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    /// End-to-end D3D12 verification for `root_view_len` on root CBVs:
    /// - unaligned loose root CBVs (both inside a cell abutting an uncommitted
    ///   page and near a 4 MiB cell boundary, including `ARDEN_WINDOW_REACH_KB=0`)
    ///   allocate no `shadow::LOOSE` window for their address, return a 256-byte
    ///   aligned scratch GPU VA, copy exact committed bytes, and zero-fill past
    ///   uncommitted boundaries;
    /// - small (`< 64 KiB`) registered `BUFFERS` entries still hit `BUFFERS`
    ///   for both aligned and unaligned offsets without touching `LOOSE`;
    /// - aligned loose root CBV near a 4 MiB cell boundary binds directly through
    ///   the shared `shadow::find(_, 0)` loose window with exact bytes.
    #[test]
    fn root_cbv_scratch_small_registered_and_aligned_loose_read_exact_bytes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };

        // Reserve 12 MiB of exclusive virtual address space so `[cell0, cell0 + 8 MiB)`
        // contains two complete 4 MiB cells owned exclusively by this test (isolated
        // from any unrelated concurrent test's `LOOSE` allocations).
        let window = crate::shadow::TEST_WINDOW as usize;
        let reserve_len = 3 * window;
        const PAGE: usize = 4096;
        // SAFETY: reserving fresh virtual address space for synthetic testing.
        let base = unsafe { VirtualAlloc(std::ptr::null(), reserve_len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let cell0 = (base + window - 1) & !(window - 1);
        let cell1 = cell0 + window;
        assert!(cell1 + window <= base + reserve_len);

        // Commit ONLY:
        // - the first 4 KiB page of `cell0` (`cell0 + PAGE` stays uncommitted)
        // - the last 4 KiB page of `cell0` right before the 4 MiB boundary (`cell1` stays uncommitted!)
        // - a 4 KiB page at `cell0 + 0x1_0000` for the small registered buffer test
        for page in [cell0, cell1 - PAGE, cell0 + 0x1_0000] {
            // SAFETY: each page lies inside our reserved 12 MiB region.
            let p = unsafe { VirtualAlloc(page as *mut _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_eq!(p, page);
        }

        const UNALIGNED_OFF: usize = 0x10;
        let unaligned = cell0 + UNALIGNED_OFF;
        let near_end_unaligned = cell1 - PAGE + UNALIGNED_OFF;
        const COMMITTED_WORDS: usize = (PAGE - UNALIGNED_OFF) / 4; // 1020 u32s = 4080 B
        const READ_WORDS: usize = 1040; // 4160 B -> crosses 80 B into the uncommitted page
        let expected_word = |i: usize| -> u32 { 0x5a00_0001u32.wrapping_add((i as u32).wrapping_mul(0x0101_0003)) };
        let expected_near_end = |i: usize| -> u32 { 0x7c00_0001u32.wrapping_add((i as u32).wrapping_mul(0x0001_0007)) };
        // SAFETY: both pages are committed read-write memory of `PAGE` bytes.
        unsafe {
            let s0 = std::slice::from_raw_parts_mut(unaligned as *mut u32, COMMITTED_WORDS);
            for (i, slot) in s0.iter_mut().enumerate() {
                *slot = expected_word(i);
            }
            let s1 = std::slice::from_raw_parts_mut(near_end_unaligned as *mut u32, COMMITTED_WORDS);
            for (i, slot) in s1.iter_mut().enumerate() {
                *slot = expected_near_end(i);
            }
            let reg_words = std::slice::from_raw_parts_mut((cell0 + 0x1_0000) as *mut u32, PAGE / 4);
            for (i, slot) in reg_words.iter_mut().enumerate() {
                *slot = 0xa300_0000u32.wrapping_add(i as u32);
            }
        }

        // Compile a tiny compute shader that copies `dword_count` (<= 1040) u32s
        // from root CBV b0 into root UAV u0, bounding GPU loads strictly to the
        // bytes available in the bound CBV for each test case.
        const SHADER: &[u8] = br#"
#define RS "RootConstants(num32BitConstants=1, b1), CBV(b0), UAV(u0)"
cbuffer Params : register(b1) { uint dword_count; };
cbuffer Cb : register(b0) { uint4 cb_data[260]; };
RWStructuredBuffer<uint> out_buf : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void cs(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < dword_count) {
        uint4 v = cb_data[i >> 2];
        uint lane = i & 3;
        out_buf[i] = lane == 0 ? v.x : (lane == 1 ? v.y : (lane == 2 ? v.z : v.w));
    }
}
"#;
        // SAFETY: compiles a valid CS_5_1 shader and creates its root signature and PSO on `host.device`.
        let (root_sig, pso) = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            D3DCompile(
                SHADER.as_ptr().cast(),
                SHADER.len(),
                s!("root_cbv"),
                None,
                None,
                s!("cs"),
                s!("cs_5_1"),
                0,
                0,
                &mut blob,
                None,
            )
            .expect("compile compute shader");
            let cs = blob.unwrap();
            let cs_bytes = std::slice::from_raw_parts(cs.GetBufferPointer().cast::<u8>(), cs.GetBufferSize());
            let root_sig: ID3D12RootSignature = host.device.CreateRootSignature(0, cs_bytes).expect("root signature");
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root_sig),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.GetBufferPointer(),
                    BytecodeLength: cs.GetBufferSize(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&pso_desc).expect("compute PSO");
            (root_sig, pso)
        };

        let run_readback = |list: &crate::host::HostList, cbv_gpu: u64, dword_count: usize| -> Vec<u32> {
            assert!(dword_count > 0 && dword_count <= READ_WORDS);
            let (out_buf, out_ptr) = host.shared_buffer((dword_count * 4) as u64).expect("shared UAV");
            // SAFETY: open command list, valid root signature/PSO, 256-byte aligned CBV VA, and UAV buffer.
            unsafe {
                list.list.SetComputeRootSignature(&root_sig);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRoot32BitConstant(0, dword_count as u32, 0);
                list.list.SetComputeRootConstantBufferView(1, cbv_gpu);
                list.list.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
                crate::tail::note(&list.list, crate::tail::Kind::Dispatch);
                list.list.Dispatch(dword_count.div_ceil(64) as u32, 1, 1);
            }
            list.close();
            host.execute(&[list]);
            assert_eq!(host.log_messages(), None);
            // SAFETY: `out_ptr` is mapped for `dword_count * 4` bytes and GPU execution has finished.
            unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), dword_count).to_vec() }
        };

        let is_grow = crate::shadow::is_grow_for_test();

        // 1. Unaligned loose root CBV near an uncommitted 4 KiB page boundary:
        //    when `!grow()`, must allocate no LOOSE window covering `unaligned`,
        //    return aligned scratch GPU VA, and read exact bytes + zero tail.
        assert_eq!(crate::shadow::loose_covering(unaligned as u64), None);
        let list = host.new_list().expect("host list");
        let (gpu, refreshed) = root_view_len(&list, unaligned as u64, false).expect("unaligned loose root CBV");
        assert_eq!(refreshed, None, "unaligned loose root CBV must go through scratch");
        assert_eq!(gpu % 256, 0, "scratch root CBV GPU VA must be 256-byte aligned");
        if !is_grow {
            assert_eq!(
                crate::shadow::loose_covering(unaligned as u64),
                None,
                "unaligned loose root CBV must not allocate any LOOSE window"
            );
        }
        let avail1 = crate::shadow::expected_root_cbv_scratch_len(unaligned as u64);
        let words1 = READ_WORDS.min((avail1 / 4) as usize);
        let got = run_readback(&list, gpu, words1);
        for (i, &w) in got[..COMMITTED_WORDS].iter().enumerate() {
            assert_eq!(w, expected_word(i), "committed word mismatch at index {i}");
        }
        assert!(
            got[COMMITTED_WORDS..].iter().all(|&w| w == 0),
            "bytes past uncommitted page boundary must be zero-filled"
        );

        // 2. Unaligned loose root CBV near the 4 MiB cell boundary (`cell1 - 4096 + 0x10`):
        //    preserves exact pre-patch scratch length (4080 B under ARDEN_WINDOW_REACH_KB=0,
        //    64 KiB under default 2 MiB reach), allocates no LOOSE window when `!grow()`,
        //    and bounds GPU loads strictly to the available bytes.
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(near_end_unaligned as u64), None);
        }
        let list_near = host.new_list().expect("host list near cell end");
        let (gpu_near, refreshed_near) =
            root_view_len(&list_near, near_end_unaligned as u64, false).expect("near-end unaligned loose root CBV");
        assert_eq!(refreshed_near, None);
        assert_eq!(gpu_near % 256, 0);
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(near_end_unaligned as u64), None);
        }
        let avail_near = crate::shadow::expected_root_cbv_scratch_len(near_end_unaligned as u64);
        let words_near = READ_WORDS.min((avail_near / 4) as usize);
        let got_near = run_readback(&list_near, gpu_near, words_near);
        for (i, &w) in got_near[..COMMITTED_WORDS].iter().enumerate() {
            assert_eq!(w, expected_near_end(i), "near-end committed word mismatch at index {i}");
        }
        assert!(
            got_near[COMMITTED_WORDS..].iter().all(|&w| w == 0),
            "bytes past uncommitted cell boundary must be zero-filled"
        );

        // 3. Small (< 64 KiB) registered title buffer: aligned and unaligned offsets
        //    must both hit BUFFERS (clamped to remaining length) without touching LOOSE.
        let reg_start = (cell0 + 0x1_0000) as u64;
        let reg_len = PAGE as u64;
        crate::shadow::register(0x2024_d001, reg_start, reg_len);

        let list2 = host.new_list().expect("host list 2");
        let (gpu_reg_aligned, len_reg_aligned) =
            root_view_len(&list2, reg_start, false).expect("aligned registered root CBV");
        assert_eq!(gpu_reg_aligned % 256, 0);
        assert_eq!(len_reg_aligned, Some(reg_len));
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(reg_start), None);
        }
        let got_reg = run_readback(&list2, gpu_reg_aligned, (reg_len / 4) as usize);
        assert_eq!(got_reg[0], 0xa300_0000);
        assert_eq!(got_reg[1023], 0xa300_0000 + 1023);

        let list3 = host.new_list().expect("host list 3");
        let (gpu_reg_unaligned, len_reg_unaligned) =
            root_view_len(&list3, reg_start + 0x20, false).expect("unaligned registered root CBV");
        assert_eq!(gpu_reg_unaligned % 256, 0);
        assert_eq!(len_reg_unaligned, None);
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(reg_start + 0x20), None);
        }
        let got_reg_unaligned = run_readback(&list3, gpu_reg_unaligned, ((reg_len - 0x20) / 4) as usize);
        assert_eq!(got_reg_unaligned[0], 0xa300_0000 + 8);
        assert_eq!(got_reg_unaligned[1015], 0xa300_0000 + 1023);
        // The same address read raw (`ARDEN_PORT_CBV`, a root SRV: 4 bytes are enough) is
        // bound in the title buffer's copy, not copied.
        let list3r = host.new_list().expect("host list 3, raw");
        let (gpu_raw, len_raw) =
            root_view_len_at(&list3r, reg_start + 0x20, false, RAW_CBV_ALIGN).expect("unaligned registered raw root CBV");
        assert_eq!(gpu_raw, gpu_reg_aligned + 0x20, "where the title buffer's copy holds it");
        assert_eq!(len_raw, Some(reg_len - 0x20));
        // (Its bytes: those `got_reg` read from that copy, 0x20 on. The readback binds a
        // CBV, which must lie on 256, so it cannot read this address itself.)
        drop(list3r);

        crate::shadow::unregister(0x2024_d001, reg_start);

        // 4. Aligned loose root CBV starting 256 bytes before the 4 MiB cell boundary:
        //    binds directly through the shared `shadow::find(_, 0)` loose window,
        //    and bounds GPU loads strictly to the bytes left in that window
        //    (e.g. 64 dwords = 256 B under `ARDEN_WINDOW_REACH_KB=0`).
        let aligned_loose = (cell1 - 256) as u64;
        let uav_shadow = crate::shadow::find(aligned_loose, 0).expect("shared loose window");
        let expected_aligned_len = uav_shadow.left(aligned_loose).min(crate::shadow::ROOT_CBV_LEN);
        let list4 = host.new_list().expect("host list 4");
        let (gpu_aligned_loose, len_aligned_loose) =
            root_view_len(&list4, aligned_loose, false).expect("aligned loose root CBV");
        assert_eq!(gpu_aligned_loose, uav_shadow.gpu(aligned_loose));
        assert_eq!(gpu_aligned_loose % 256, 0);
        assert_eq!(len_aligned_loose, Some(expected_aligned_len));
        let words_aligned = READ_WORDS.min((expected_aligned_len / 4) as usize);
        let got_aligned_loose = run_readback(&list4, gpu_aligned_loose, words_aligned);
        // `aligned_loose = cell1 - 256` starts at word index `(PAGE - 256 - UNALIGNED_OFF) / 4` of `s1`.
        let word_start = (PAGE - 256 - UNALIGNED_OFF) / 4;
        for i in 0..64 {
            assert_eq!(
                got_aligned_loose[i],
                expected_near_end(word_start + i),
                "aligned boundary CBV mismatch at word {i}"
            );
        }
        assert!(
            got_aligned_loose[64..].iter().all(|&w| w == 0),
            "bytes past uncommitted cell1 boundary must be zero-filled"
        );

        // Clean up the test's own LOOSE window(s) and free virtual memory.
        let (win_start, win_len) = uav_shadow.span();
        drop(uav_shadow);
        crate::shadow::remove_loose_for_test(win_start, win_len);
        if let Some((s, l)) = crate::shadow::loose_covering(unaligned as u64) {
            crate::shadow::remove_loose_for_test(s, l);
        }
        // SAFETY: `base` came from `VirtualAlloc` and all GPU work has completed.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// `ARDEN_ROOTS_TO_END` (on unless 0; with `ARDEN_AB`): a root view read
/// by address whose first `len` bytes run past the end of the window
/// `crate::arena_memory::loose` holds it in is read by address to that end,
/// whole 64 KiB pages: the length is returned, and its pages, not those past
/// the window, must be current. `None`: its address lies in no held window
/// (or the switch is off). The bound view read as far as the window's end
/// too (`State::root_srv_table`: `s.left(a)`).
/// shortcut: a read past the window's end reads what the directory has
/// there, not zeros.
fn held_to_end(list: &HostList, address: u64, len: u64) -> Option<u64> {
    if !crate::toggled!("ARDEN_ROOTS_TO_END") {
        return None;
    }
    held_run(address, len, |l| crate::arena_memory::loose::held(list, address, l))
}

/// [`held_to_end`]'s search, by `held(length from the address)`: `None` if
/// not even the address is held, else the longest length to a page's end
/// (at most `len`) that is.
fn held_run(address: u64, len: u64, mut held: impl FnMut(u64) -> bool) -> Option<u64> {
    const PAGE: u64 = 64 << 10;
    if !held(1) {
        return None;
    }
    // The pages from the address's own up to the most `len` reaches: the
    // longest run of them the window holds (it holds a run from its start).
    let to = |pages: u64| (address / PAGE + pages) * PAGE - address;
    let (mut good, mut bad) = (1u64, len.div_ceil(PAGE) + 1);
    if !held(to(good)) {
        return Some(1);
    }
    while bad - good > 1 {
        let mid = (good + bad) / 2;
        if held(to(mid)) {
            good = mid;
        } else {
            bad = mid;
        }
    }
    Some(to(good).min(len))
}

#[cfg(test)]
mod held_to_end_tests {
    /// A root view read by address in a window held to `end` is read to the
    /// last whole page before `end`, or to its own length if that is less;
    /// one outside every window is not.
    #[test]
    fn a_root_past_its_windows_end_is_read_to_the_end() {
        const PAGE: u64 = 64 << 10;
        let window = |start: u64, end: u64| move |address: u64| move |l: u64| address >= start && address + l <= end;
        let held = window(0x5_0000_0000, 0x5_0003_8000);
        // From the middle of the window's second page: to the end of its
        // third, the last whole one before the end.
        let a = 0x5_0001_2000;
        assert_eq!(super::held_run(a, PAGE, held(a)), Some(0x5_0002_0000 - a));
        assert_eq!(super::held_run(a, 0x3000, held(a)), Some(0x3000), "not past its own length");
        // In the window's last, partial page: a byte.
        let b = 0x5_0003_1000;
        assert_eq!(super::held_run(b, PAGE, held(b)), Some(1));
        // Outside it: none.
        let c = 0x5_0004_0000;
        assert_eq!(super::held_run(c, PAGE, held(c)), None);
    }
}
