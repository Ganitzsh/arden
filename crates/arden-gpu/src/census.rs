//! Where the views a draw binds lie (`ARDEN_LIST_CENSUS=1`, off by
//! default; any build): root views and the light record sets' views, by
//! the memory the card reads them from, on the frame-rate line.
//!
//! Why: the list threads take about 2.5 of the PC's 16 processors on the
//! drive (2026-12-04), and the largest steps of a draw are its root views
//! (`bind.roots`) and its light record sets (`light_records`): each view's
//! memory is looked up (`shadow::find` and its kin), asked to be brought up
//! to date at the list's submission (`Shadow::refresh`) and its GPU address
//! worked out. Memory in renderer port 1's stretch (`crate::port`: the
//! title's 32-bit graphics memory, read by the card where the title wrote
//! it) needs none of that but the address: these counts say how much of the
//! work lies there, before a faster path for it is written.
//!
//! What is counted, per site (root constant buffer, root shader resource,
//! root unordered access, light view by its record's kind) and per place:
//! in port 1's stretch; other title memory in place (`crate::inplace`,
//! `ARDEN_ARENA_DIRECT`); a host copy that is a window of title memory; a
//! host copy of a title buffer (the copy of a committed or placed
//! resource); a section's copy on the card (`crate::arena_memory`); bytes
//! copied for the list (scratch, a snapshot); none found. Light views a list
//! knew already (nothing looked up) and root views as the draw before had
//! them (`ARDEN_ROOT_SAME`) are counted apart, as `known`.
//!
//! Also the calls into the driver and runtime the layer makes while a list
//! is translated (about 0.45 processors of the list threads' 2.33 in a
//! profile of 2026-12-03): views made (`Create*View`), samplers made,
//! descriptors copied (`CopyDescriptors*`) and barriers (calls, and
//! barriers in them), by the step of ours that asked for them (tables'
//! mirrors and twins, root shader resources as tables, root unordered
//! access, light homes, heap textures, textures made readable, the rest),
//! one call in 64 of each thread timed. What a cache of views made once
//! and copied (or a write that is as before skipped) would save is their
//! number times the difference.
//!
//! Each thread counts into its own row (no shared cache line on the paths
//! that run 100,000 times a frame); the line adds the rows.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// `ARDEN_LIST_CENSUS=1`: the counts are taken and logged.
pub(crate) fn on() -> bool {
    crate::asked_for!("ARDEN_LIST_CENSUS")
}

/// What reads a view.
#[derive(Clone, Copy)]
pub(crate) enum Site {
    RootCbv,
    RootSrv,
    /// A root shader resource view the layer shows through a table slot (`State::root_srv_table`).
    RootSrvTable,
    RootUav,
    /// A light record set's view, by its record's kind (`descriptor`'s
    /// words[2] >> 30): an entry of the views' table, a constant buffer, a
    /// placed view.
    LightEntry,
    LightConstant,
    LightPlaced,
}

const SITES: usize = 7;
const SITE_NAMES: [&str; SITES] = ["root CBV", "root SRV", "root SRV as a table", "root UAV", "light, table entry", "light, constant", "light, placed"];

/// Where a view's memory lies.
#[derive(Clone, Copy)]
pub(crate) enum Lies {
    /// A light view as in the stage's last set (`ARDEN_BIND_SAME`): not even its record looked at.
    Same,
    /// Known to the list already, or as the draw before had it: nothing looked up.
    Known,
    Port,
    InPlace,
    Window,
    Buffer,
    Arena,
    Scratch,
    None,
}

const PLACES: usize = 9;
const PLACE_NAMES: [&str; PLACES] = ["same", "known", "port 1", "in place", "window copy", "buffer copy", "arena", "scratch", "none"];

impl Site {
    /// A light view's site by its record's words (`[tag, i, generation]`).
    pub(crate) fn light(words: Option<[u32; 3]>) -> Site {
        match words.map(|w| w[2] >> 30) {
            Some(1) => Site::LightConstant,
            Some(2) => Site::LightPlaced,
            _ => Site::LightEntry,
        }
    }
}

/// Where `address` lies, read through `shadow`.
pub(crate) fn lies(shadow: &crate::shadow::Shadow, address: u64) -> Lies {
    if shadow.in_place() {
        if crate::port::holds(address) { Lies::Port } else { Lies::InPlace }
    } else if shadow.is_window() {
        Lies::Window
    } else {
        Lies::Buffer
    }
}

/// The step of ours a driver call is made for (the outermost one named on
/// the thread's way down: [`making`]).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Maker {
    Other,
    /// A table's slots mirrored and twinned (`HostHeap::mirror_inner`).
    Tables,
    /// A root shader resource view shown through a table slot (`State::root_srv_table`).
    RootSrvTable,
    /// A root unordered access view through a slot (`State::root_uav`).
    RootUav,
    /// A light record's home slot (`State::light_home`).
    LightHome,
    /// The textures of a heap (`State::heap_textures`).
    HeapTextures,
    /// Textures made readable (`draw::made_readable`, `crate::alias_rt`).
    Readable,
}

const MAKERS: usize = 7;
const MAKER_NAMES: [&str; MAKERS] = ["other", "tables", "root SRV tables", "root UAVs", "light homes", "heap textures", "made readable"];

/// A call into the driver or runtime.
#[derive(Clone, Copy)]
pub(crate) enum Call {
    /// `CreateShaderResourceView`, `CreateUnorderedAccessView`, `CreateConstantBufferView`.
    View,
    Sampler,
    /// `CopyDescriptors*` (its items: descriptors).
    Copy,
    /// `ResourceBarrier` or `Barrier` (its items: barriers).
    Barrier,
}

const CALLS: usize = 4;
const CALL_NAMES: [&str; CALLS] = ["views made", "samplers made", "copies", "barrier calls"];

/// Per maker and call: calls, items, calls timed, their nanoseconds.
const DRIVER: usize = MAKERS * CALLS * 4;

/// One call in this many of a thread's is timed.
const TIMED_EVERY: u32 = 64;

type Row = [AtomicU64; SITES * PLACES + DRIVER];

/// Every thread's row, and whether the thread translates lists (`arden-list-N`).
static ROWS: Mutex<Vec<(bool, Arc<Row>)>> = Mutex::new(Vec::new());

thread_local! {
    static ROW: Arc<Row> = {
        let row: Arc<Row> = Arc::new([const { AtomicU64::new(0) }; SITES * PLACES + DRIVER]);
        let list = std::thread::current().name().is_some_and(|n| n.starts_with("arden-list"));
        ROWS.lock().unwrap_or_else(|e| e.into_inner()).push((list, row.clone()));
        row
    };
    static MAKING: std::cell::Cell<Maker> = const { std::cell::Cell::new(Maker::Other) };
    static CALLED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// What [`making`] gives: the step named until it is dropped.
pub(crate) struct Making(Option<Maker>);

impl Drop for Making {
    fn drop(&mut self) {
        if let Some(was) = self.0 {
            let _ = MAKING.try_with(|m| m.set(was));
        }
    }
}

/// The driver calls this thread makes until the guard is dropped are for
/// `maker`, unless an outer step is named already (the outer one is the
/// step that asked: a table mirrored for the heap's textures is theirs).
pub(crate) fn making(maker: Maker) -> Making {
    if !on() {
        return Making(None);
    }
    Making(MAKING.try_with(|m| (m.get() == Maker::Other).then(|| m.replace(maker))).ok().flatten())
}

/// What [`driver`] gives: the call's time is taken until it is dropped,
/// one call in [`TIMED_EVERY`].
pub(crate) struct Driver(Option<(usize, std::time::Instant)>);

impl Drop for Driver {
    fn drop(&mut self) {
        if let Some((at, began)) = self.0.take() {
            let ns = began.elapsed().as_nanos() as u64;
            let _ = ROW.try_with(|row| {
                row[at + 2].fetch_add(1, Ordering::Relaxed);
                row[at + 3].fetch_add(ns, Ordering::Relaxed);
            });
        }
    }
}

/// A driver `call` of `items` (descriptors, barriers) is made now: keep the
/// guard until it returns, then drop it.
pub(crate) fn driver(call: Call, items: u64) -> Driver {
    if !on() {
        return Driver(None);
    }
    let maker = MAKING.try_with(std::cell::Cell::get).unwrap_or(Maker::Other);
    let at = SITES * PLACES + (maker as usize * CALLS + call as usize) * 4;
    let _ = ROW.try_with(|row| {
        row[at].fetch_add(1, Ordering::Relaxed);
        row[at + 1].fetch_add(items, Ordering::Relaxed);
    });
    let n = CALLED.try_with(|c| {
        let n = c.get().wrapping_add(1);
        c.set(n);
        n
    });
    Driver(n.is_ok_and(|n| n % TIMED_EVERY == 0).then(|| (at, std::time::Instant::now())))
}

/// One view of `site` found lying at `place` (when [`on`]).
pub(crate) fn count(site: Site, place: Lies) {
    if !on() {
        return;
    }
    let _ = ROW.try_with(|row| row[site as usize * PLACES + place as usize].fetch_add(1, Ordering::Relaxed));
}

/// The counts since the last line, per frame, for the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    // (Views: all threads. Driver calls: the list threads', and the others' apart.)
    let mut sum = [0u64; SITES * PLACES + DRIVER];
    let mut others = [0u64; SITES * PLACES + DRIVER];
    for (list, row) in ROWS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let into = if *list { &mut sum } else { &mut others };
        for (s, n) in into.iter_mut().zip(row.iter()) {
            *s += n.swap(0, Ordering::Relaxed);
        }
    }
    for (s, o) in sum[..SITES * PLACES].iter_mut().zip(&others[..SITES * PLACES]) {
        *s += o;
    }
    let mut text = String::new();
    for (site, name) in SITE_NAMES.iter().enumerate() {
        let row = &sum[site * PLACES..(site + 1) * PLACES];
        let all: u64 = row.iter().sum();
        if all == 0 {
            continue;
        }
        text.push_str(&format!("; {name} {:.0}:", all as f64 / frames));
        for (n, place) in row.iter().zip(PLACE_NAMES) {
            if *n > 0 {
                text.push_str(&format!(" {place} {:.0}", *n as f64 / frames));
            }
        }
    }
    tracing::info!("views by where they lie, per frame (ARDEN_LIST_CENSUS){text}");
    driver_line("the list threads", &sum, frames);
    driver_line("other threads", &others, frames);
    #[cfg(feature = "diagnostics")]
    c::log(frames);
}

/// Diagnostics, for a sketch of light records the card reads where they lie
/// (arena-shader's step C, asked by arena-core on 2026-12-04, before anything
/// is built): of the light views a set checks, how many the card could read
/// through renderer port 1 by their record's words alone, by how the set came
/// to them (as the stage's last set, known to the list, looked up) and by the
/// stage that reads them; the sets whose every view is such; where the
/// tables holding the views lie; and how many shapes of placed views are
/// known. `ARDEN_LIST_CENSUS=1` in a diagnostics build.
#[cfg(feature = "diagnostics")]
pub(crate) mod c {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    /// A constant buffer (kind 1) whose bytes lie in port 1's stretch.
    pub(crate) const PORT_CBV: usize = 0;
    /// A buffer view of placed memory (kind 2, a buffer's shape) whose bytes lie in port 1's stretch.
    pub(crate) const PORT_PLACED: usize = 1;
    pub(crate) const OTHER: usize = 2;
    const CLASSES: usize = 3;
    const CLASS_NAMES: [&str; CLASSES] = ["port CBV", "port placed", "other"];

    /// As the stage's last set (`ARDEN_BIND_SAME`), known to the list, looked up.
    pub(crate) const SAME: usize = 0;
    pub(crate) const KNOWN: usize = 1;
    pub(crate) const LOOKUP: usize = 2;
    const PATHS: usize = 3;

    const STAGES: usize = 3;
    const STAGE_NAMES: [&str; STAGES] = ["vs/ms", "ps", "cs"];

    /// Where a view's table lies (the title address of its descriptor).
    const TABLE_PORT: usize = 0;
    const TABLE_HOOKED: usize = 1;
    const TABLE_BESIDE: usize = 2;
    const TABLE_ELSEWHERE: usize = 3;
    const TABLE_NONE: usize = 4;
    const TABLES: usize = 5;
    const TABLE_NAMES: [&str; TABLES] = ["in port 1", "in the hooked view heap", "in a section's view", "elsewhere", "no table"];

    /// The views come first, by stage, class and path; then, per stage, sets with no
    /// view changed and with some, each with and without every view in the port.
    const SETS_AT: usize = STAGES * CLASSES * PATHS;
    const TABLES_AT: usize = SETS_AT + STAGES * 2 * 2;
    const N: usize = TABLES_AT + TABLES;

    type Row = [AtomicU64; N];
    static ROWS: Mutex<Vec<Arc<Row>>> = Mutex::new(Vec::new());

    thread_local! {
        static ROW: Arc<Row> = {
            let row: Arc<Row> = Arc::new([const { AtomicU64::new(0) }; N]);
            ROWS.lock().unwrap_or_else(|e| e.into_inner()).push(row.clone());
            row
        };
        /// How [`State::light_record`](crate::draw) came to its record: [`KNOWN`] or [`LOOKUP`].
        static PATH: std::cell::Cell<usize> = const { std::cell::Cell::new(LOOKUP) };
        /// The last 64 KiB page a table was looked for in, and where it lay.
        static PAGE: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((u64::MAX, 0)) };
    }

    fn add(at: usize) {
        let _ = ROW.try_with(|row| row[at].fetch_add(1, Ordering::Relaxed));
    }

    /// The stage index of a set read by `stage` (`compute`: a dispatch's).
    pub(crate) fn stage_of(compute: bool, stage: arden_shader::HwStage) -> usize {
        if compute {
            2
        } else if stage == arden_shader::HwStage::Ps {
            1
        } else {
            0
        }
    }

    /// A light view's class by its record's words: what the card could read
    /// through port 1 with no lookup.
    #[inline(never)]
    pub(crate) fn class(words: Option<[u32; 3]>) -> usize {
        let Some(words) = words else {
            return OTHER;
        };
        let Some((address, bytes)) = crate::descriptor::buffer_range_of(words) else {
            return OTHER;
        };
        let inside = crate::port::holds(address) && (bytes == 0 || crate::port::holds(address + bytes - 1));
        match words[2] >> 30 {
            1 if inside => PORT_CBV,
            2 if inside => PORT_PLACED,
            _ => OTHER,
        }
    }

    /// Where the table holding a view lies (`handle`: the title address of its descriptor).
    #[inline(never)]
    pub(crate) fn table(handle: Option<u64>) {
        let at = match handle {
            None => TABLE_NONE,
            Some(handle) if crate::port::holds(handle) => TABLE_PORT,
            Some(handle) => {
                let (base, len) = crate::heap_hooks::hooked_heap();
                if len != 0 && (base..base + len).contains(&(handle as usize)) {
                    TABLE_HOOKED
                } else {
                    let page = handle & !0xffff;
                    match PAGE.try_with(std::cell::Cell::get) {
                        Ok((last, at)) if last == page => at,
                        _ => {
                            let at = {
                                let _reading = crate::watch::title_memory_reading();
                                if crate::inplace::beside_page(page as usize).is_some() { TABLE_BESIDE } else { TABLE_ELSEWHERE }
                            };
                            let _ = PAGE.try_with(|p| p.set((page, at)));
                            at
                        }
                    }
                }
            }
        };
        add(TABLES_AT + at);
    }

    /// [`State::light_record`](crate::draw) came to its record so (`KNOWN`, `LOOKUP`).
    pub(crate) fn path(path: usize) {
        let _ = PATH.try_with(|p| p.set(path));
    }

    /// How the last record came, and back to `LOOKUP` for the next.
    pub(crate) fn take_path() -> usize {
        PATH.try_with(|p| p.replace(LOOKUP)).unwrap_or(LOOKUP)
    }

    /// One view checked.
    pub(crate) fn view(stage: usize, class: usize, path: usize) {
        add((stage * CLASSES + class) * PATHS + path);
    }

    /// One set bound: whether a view in it changed, whether every view in it is in the port.
    pub(crate) fn set(stage: usize, changed: bool, all_port: bool) {
        add(SETS_AT + (stage * 2 + usize::from(changed)) * 2 + usize::from(all_port));
    }

    pub(super) fn log(frames: f64) {
        let mut sum = [0u64; N];
        for row in ROWS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            for (s, n) in sum.iter_mut().zip(row.iter()) {
                *s += n.swap(0, Ordering::Relaxed);
            }
        }
        let per = |n: u64| n as f64 / frames;
        let mut text = String::new();
        for (stage, stage_name) in STAGE_NAMES.iter().enumerate() {
            text.push_str(&format!("; {stage_name}:"));
            for (class, class_name) in CLASS_NAMES.iter().enumerate() {
                let at = (stage * CLASSES + class) * PATHS;
                let [same, known, lookup] = [sum[at + SAME], sum[at + KNOWN], sum[at + LOOKUP]];
                text.push_str(&format!(" {class_name} {:.0}/{:.0}/{:.0}", per(same), per(known), per(lookup)));
            }
            let at = SETS_AT + stage * 4;
            text.push_str(&format!(
                ", sets unchanged {:.0} ({:.0} all in port), changed {:.0} ({:.0} all in port)",
                per(sum[at] + sum[at + 1]),
                per(sum[at + 1]),
                per(sum[at + 2] + sum[at + 3]),
                per(sum[at + 3])
            ));
        }
        text.push_str("; tables of the views checked:");
        for (at, name) in TABLE_NAMES.iter().enumerate() {
            text.push_str(&format!(" {name} {:.0},", per(sum[TABLES_AT + at])));
        }
        text.push_str(&format!(" placed views' shapes known {}", crate::descriptor::shape_count()));
        tracing::info!("light views for step C, per frame (ARDEN_LIST_CENSUS, diagnostics; each class same/known/lookup){text}");
    }
}

/// The driver calls of [`log`]'s `sum`, one line.
fn driver_line(whose: &str, sum: &[u64], frames: f64) {
    let mut text = String::new();
    for (maker, name) in MAKER_NAMES.iter().enumerate() {
        let mut part = String::new();
        for (call, call_name) in CALL_NAMES.iter().enumerate() {
            let at = SITES * PLACES + (maker * CALLS + call) * 4;
            let [calls, items, timed, ns] = [sum[at], sum[at + 1], sum[at + 2], sum[at + 3]];
            if calls == 0 {
                continue;
            }
            let each = if timed > 0 { ns as f64 / timed as f64 / 1e3 } else { 0.0 };
            part.push_str(&format!(
                " {call_name} {:.0} ({:.0} items) at {each:.2} us = {:.2} ms;",
                calls as f64 / frames,
                items as f64 / frames,
                calls as f64 * each / 1e3 / frames
            ));
        }
        if !part.is_empty() {
            text.push_str(&format!(" | {name}:{part}"));
        }
    }
    tracing::info!("driver calls of the layer per frame on {whose}, by step (ARDEN_LIST_CENSUS; one call in {TIMED_EVERY} timed){text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_light_views_site_is_its_records_kind() {
        assert!(matches!(Site::light(Some([0, 5, 7])), Site::LightEntry));
        assert!(matches!(Site::light(Some([0, 5, 1 << 30])), Site::LightConstant));
        assert!(matches!(Site::light(Some([0, 5, 2 << 30])), Site::LightPlaced));
        assert!(matches!(Site::light(None), Site::LightEntry));
    }
}
