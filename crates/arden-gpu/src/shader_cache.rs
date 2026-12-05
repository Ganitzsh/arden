//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `arden-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] raised.

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use arden_pipeline::{Cache, CacheKey, Converter};
use arden_shader::emit::{HostShader, LightView, PromotedCbv, StaticSampler, UserData};
use arden_shader::resource::RootIndexedView;
use arden_shader::{HwStage, RootType};

/// The form of an entry. This file is not part of the translator's
/// fingerprint (`build.rs`), so a change to `encode` or `decode` that old
/// entries do not read back right must raise it.
pub(crate) const FORMAT: u32 = 1;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
/// `ARDEN_SHADER_CACHE_DAYS=n`: entries not used for `n` days are removed,
/// on a thread of their own (a folder kept every translation each translator
/// change made: 77,082 entries, 2.7 GB).
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let days = std::env::var("ARDEN_SHADER_CACHE_DAYS").ok().and_then(|v| v.parse::<u64>().ok());
            if let Some(days) = days.filter(|&d| d > 0) {
                let cache = cache.clone();
                let max_age = std::time::Duration::from_secs(days * 24 * 60 * 60);
                let _ = std::thread::Builder::new()
                    .name("shader cache prune".into())
                    .spawn(move || {
                        cache.prune(max_age);
                    });
            }
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// What this build translates shaders with: the hash of the translator's
/// sources and the entry form. A cache made under another one holds nothing
/// this build reads (every key differs), so play mode clears it at the start.
pub fn translator_id() -> String {
    format!("{} {FORMAT}", env!("ARDEN_TRANSLATOR"))
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The switches that pick the form of a translation, by name and value in its
/// key. Without them there, a run with `ARDEN_WAVE_WIDE=0` was served the
/// translations an earlier run of the same executable had cached with the
/// switch unset. Runs with `ARDEN_LOOPS_WAVE=0`, `ARDEN_LDS_FIRST_INIT=0`
/// (the water light's tests), `ARDEN_LDS_INIT_HOIST=0`,
/// `ARDEN_HDR_CLAMP=0`, `ARDEN_SAMPLED_MARKS=1` or `ARDEN_DEFRAG=0` still
/// were. The other switches the translator reads are in the key another way or
/// change no translation: the tests check each of them.
const KEYED: [&str; 63] = [
    "ARDEN_EXACT64",
    "ARDEN_WAVE_WIDE",
    "ARDEN_WAVE_WIDE_DIGESTS",
    "ARDEN_WAVE_HALF_MEETS",
    "ARDEN_LDS_WRITE_ONLY_DIGESTS",
    "ARDEN_WAVE_DEEP_SKIPS",
    "ARDEN_WAVE_OWN_BITS",
    "ARDEN_WAVE_LOCAL",
    "ARDEN_LDS_WRITE_ONLY_OK",
    "ARDEN_LDS_LAST_RESORT",
    "ARDEN_WAVE_WIDE_FALLBACK",
    "ARDEN_WAVE_WIDE_FALLBACK_SKIP",
    "ARDEN_F16_NEAREST",
    "ARDEN_FILTER_3D",
    "ARDEN_HELPER_OWN",
    "ARDEN_FIRSTLANE_OWN",
    "ARDEN_FIRST_HALF",
    "ARDEN_STRICT_JOINS",
    "ARDEN_UNIFORM_LOADS",
    "ARDEN_MESH_OUTPUT_STRICT",
    "ARDEN_BVH_FENCES",
    "ARDEN_BVH_BOUNDS",
    "ARDEN_BVH_MISS",
    "ARDEN_SHADOW_RAYS_LIT",
    "ARDEN_NAN_SCRUB",
    "ARDEN_MEMORY_NEAR",
    "ARDEN_MESH_LINK",
    "ARDEN_QUAD_DIVERGENT",
    "ARDEN_THREAD_TICKET",
    "ARDEN_LDS_LOOP_ATOMICS",
    "ARDEN_LDS_BOUNDS",
    "ARDEN_LDS_BOUNDS_EXEMPT",
    "ARDEN_LDS_MESH_FREE",
    "ARDEN_RAW_HIGH",
    "ARDEN_LOOPS_WAVE",
    "ARDEN_WAVE_BRANCHES",
    "ARDEN_LDS_FIRST_INIT",
    "ARDEN_LDS_INIT_HOIST",
    "ARDEN_HDR_CLAMP",
    "ARDEN_SAMPLED_MARKS",
    "ARDEN_DEFRAG",
    "ARDEN_SAFE_SINGLE_WAVE",
    "ARDEN_CODE_TABLE_AFTER",
    "ARDEN_WAVE_FOLDED",
    "ARDEN_WAVE_FOLDED_ONLY",
    "ARDEN_WAVE_FOLDED_SKIP",
    "ARDEN_WAVE_FOLDED_FIRST",
    "ARDEN_WAVE_PAIR",
    "ARDEN_WAVE_PAIR_NOT",
    "ARDEN_MINMAX_NONZERO",
    "ARDEN_MED3_CLAMP",
    "ARDEN_VMEM_ALIGN4",
    "ARDEN_LEGACY_MUL_FORMS",
    "ARDEN_GUARD_LIVENESS",
    "ARDEN_LDS_BATCH",
    "ARDEN_PAIR_FIRST",
    "ARDEN_INTERP_KEPT",
    "ARDEN_BOUNDED_OUTPUTS",
    "ARDEN_LEGACY_CLAMPED",
    "ARDEN_PAIR_FIRST_TEXTS",
    // (title pack lists: the programs given the particle knee and the shadow-ray occlusion)
    "ARDEN_PARTICLE_KNEE_PROGRAMS",
    "ARDEN_SHADOW_RAY_PROGRAMS",
    "ARDEN_LANE_APPEND",
];

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = arden_shader::emit::loop_limit();
        if limit != arden_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "ARDEN_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("ARDEN_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(arden_shader::emit::group_sync());
        // So are the switches that pick the form of a translation ([`KEYED`]).
        for name in KEYED {
            bytes.extend_from_slice(name.as_bytes());
            append_setting_value(&mut bytes, std::env::var_os(name).as_deref());
        }
        // `ARDEN_BVH_MISS` is in that list by its value, but whether rays
        // miss every node is that and the title's builder being off
        // (`arden_shader::emit::bvh_miss`). `arden play` sets the switch
        // always and the menu's RAY TRACING sets the builder: under one key
        // a run with the builder was served the translations of the runs
        // without it, and a run without it those of a run with. Keyed only
        // where the switch is set: the caches of runs without it are what
        // they were. With `ARDEN_HW_RT=1` the fallback misses whatever the
        // switch says (`arden_shader::emit::bvh_miss`): keyed then too, so a
        // run with `ARDEN_BVH_MISS=0` or unset is not served the walks of
        // the builds before (the switch's value alone said "walk").
        if std::env::var_os("ARDEN_BVH_MISS").is_some_and(|v| v == "1") || arden_shader::emit::hw_rt() {
            bytes.extend_from_slice(if arden_shader::emit::bvh_miss() { b"rays miss every node\0".as_slice() } else { b"rays walk: the builder runs\0" });
        }
        // So is whether pixel programs keep the console's early depth test
        // (`ARDEN_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if arden_shader::emit::early_depth() {
            tracing::info!(
                "ARDEN_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"ARDEN_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And table constant buffers through root SRVs (`ARDEN_CBV_ROOT=1`),
        // only while it is on, as above.
        if arden_shader::emit::cbv_root() {
            tracing::info!("ARDEN_CBV_ROOT=1: constant buffers of descriptor tables are read through root SRVs");
            // (v2: reads at offsets known when translated only, `max_end`.)
            bytes.extend_from_slice(b"ARDEN_CBV_ROOT=1v2");
            bytes.push(0);
        }
        // And tables' buffer views through per-draw records
        // (`ARDEN_TABLES_LIGHT=1`), only while it is on, as above.
        if arden_shader::emit::tables_light() {
            tracing::info!("ARDEN_TABLES_LIGHT=1: buffer views and constant buffers of descriptor tables are read through per-draw records");
            bytes.extend_from_slice(b"ARDEN_TABLES_LIGHT=1v1");
            bytes.push(0);
        }
        // And root constant buffers and root SRVs read as title memory by
        // address (`ARDEN_ARENA_ROOTS=1`), only while it is on, as above.
        if arden_shader::emit::arena_roots() {
            tracing::info!("ARDEN_ARENA_ROOTS=1: root constant buffers and root SRVs are read as title memory by address, in every stage");
            bytes.extend_from_slice(b"ARDEN_ARENA_ROOTS=1v1");
            bytes.push(0);
        }
        // And root SRVs read by address by their vector loads too
        // (`ARDEN_ARENA_ROOTS_ALL=1`, with ARDEN_ARENA_ROOTS), only while
        // it is on, as above.
        if arden_shader::emit::arena_roots_all() {
            tracing::info!("ARDEN_ARENA_ROOTS_ALL=1: root SRVs are read by address by their vector loads too, where the draw gives the address");
            bytes.extend_from_slice(b"ARDEN_ARENA_ROOTS_ALL=1v1");
            bytes.push(0);
        }
        // And tables' views read as title memory by address through their
        // records (`ARDEN_ARENA_VIEWS=1`), only while it is on, as above.
        if arden_shader::emit::arena_views() {
            tracing::info!("ARDEN_ARENA_VIEWS=1: with ARDEN_TABLES_LIGHT=1, tables' buffer views and constant buffers are read as title memory by address");
            bytes.extend_from_slice(b"ARDEN_ARENA_VIEWS=1v1");
            bytes.push(0);
        }
        // And root SRVs read at an offset the draw gives (`ARDEN_ROOT_WINDOWS=1`),
        // only while it is on, as above.
        if arden_shader::emit::root_windows() {
            tracing::info!("ARDEN_ROOT_WINDOWS=1: root SRVs are read at an offset the draw gives, through one view of their host copy");
            bytes.extend_from_slice(b"ARDEN_ROOT_WINDOWS=1v1");
            bytes.push(0);
        }
        // And the NaN scrub (`ARDEN_NAN_SCRUB=1`), only while it is on, as above.
        if std::env::var_os("ARDEN_NAN_SCRUB").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(b"ARDEN_NAN_SCRUB=1");
            bytes.push(0);
        }
        // And sampled-slot marks (`ARDEN_SAMPLED_MARKS=1`): shaders translated
        // with root UAV `u251` (`SLOT_SAMPLED`) must never be served when the
        // switch is off, or `draw` leaves the root UAV unbound and the GPU faults.
        if arden_shader::emit::sampled_marks_on() {
            bytes.extend_from_slice(b"ARDEN_SAMPLED_MARKS=1");
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&arden_shader::emit::shader_opt().to_le_bytes());
        // Ray-tracing node tests answering no hit (`ARDEN_BVH_NO_HIT=1`,
        // opt-in; off by default and never active with `ARDEN_BVH_BUILDER=1`).
        // Keyed only when active so default full-traversal caches stay valid.
        if arden_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"ARDEN_BVH_NO_HIT=1\0");
        }
        // Renderer port 5 (`ARDEN_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if arden_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"ARDEN_PORT_CBV=1");
        }
        // Hardware ray tracing (`ARDEN_HW_RT=1`): traversal loops lifted to
        // `RayQuery`. Only when on, as above.
        if arden_shader::emit::hw_rt() {
            bytes.extend_from_slice(b"ARDEN_HW_RT=1\0");
            // `ARDEN_HW_RT_LIFT=0` (diagnostic): no loop lifted. Only when
            // set, so the lifted translations keep their key.
            if !arden_shader::emit::hw_rt_lift() {
                bytes.extend_from_slice(b"ARDEN_HW_RT_LIFT=0\0");
            }
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    if let Some(knee) = arden_shader::emit::particle_knee() {
        hash.update(b"ARDEN_PARTICLE_KNEE");
        hash.update(&knee.to_bits().to_le_bytes());
    }
    for value in arden_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Unset can select a built-in policy while an explicitly empty value opts out.
/// Encode presence separately. Environment values cannot contain a NUL.
fn append_setting_value(bytes: &mut Vec<u8>, value: Option<&std::ffi::OsStr>) {
    bytes.push(b'=');
    bytes.push(u8::from(value.is_some()));
    if let Some(value) = value {
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`arden shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// Translations the pipeline workers run at once, when
/// `ARDEN_TRANSLATE_JOBS` is set: `n`, or `auto` for the host's
/// processors less the title's (an Xbox Series title has 7 cores, 14
/// threads), at least one. Unset, the workers translate as many as they
/// are. The title's own threads never wait here: a draw that asks for a
/// shader first translates it at once.
const TITLE_THREADS: usize = 14;

struct Turns {
    limit: usize,
    busy: Mutex<usize>,
    free: Condvar,
}

struct Turn<'a>(&'a Turns);

impl Turns {
    fn new(limit: usize) -> Self {
        Self { limit: limit.max(1), busy: Mutex::new(0), free: Condvar::new() }
    }

    fn take(&self) -> Turn<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy >= self.limit {
            busy = self.free.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy += 1;
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.0.free.notify_one();
    }
}

/// A turn to translate when this is a pipeline worker (`pipeline::make`)
/// and `ARDEN_TRANSLATE_JOBS` asks for a limit.
fn worker_turn() -> Option<Turn<'static>> {
    static TURNS: OnceLock<Option<Turns>> = OnceLock::new();
    if !std::thread::current().name().is_some_and(|n| n.starts_with("arden-pipelines-")) {
        return None;
    }
    let turns = TURNS.get_or_init(|| {
        let asked = std::env::var("ARDEN_TRANSLATE_JOBS").ok()?;
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let limit = match asked.trim() {
            "auto" => processors.saturating_sub(TITLE_THREADS),
            n => n.parse().ok()?,
        };
        tracing::info!(limit = limit.max(1), "translations at once on the pipeline workers");
        Some(Turns::new(limit))
    });
    turns.as_ref().map(Turns::take)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    shader_variant(container, None)
}

pub(crate) enum MeshLink<'a> {
    Pixel { masked: bool },
    Mesh(Option<&'a [u8]>),
}

pub(crate) fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`arden_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    shader_variant_as(container, None, true)
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    shader_variant_as(container, link, false)
}

fn variant_masked(link: Option<&MeshLink<'_>>, masked: bool) -> bool {
    masked || matches!(link, Some(MeshLink::Pixel { masked: true }))
}

fn variant_key(
    base: [u8; 32],
    link: Option<&MeshLink<'_>>,
    masked: bool,
) -> [u8; 32] {
    let masked = variant_masked(link, masked);
    let mut key = base;
    if let Some(link) = link {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        match link {
            MeshLink::Pixel { .. } => {
                hasher.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                hasher.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    hasher.update(pixel);
                }
            }
        }
        key = *hasher.finalize().as_bytes();
    }
    if masked {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(b"pixel-mask");
        key = *hasher.finalize().as_bytes();
    }
    key
}

fn shader_variant_as(container: &[u8], link: Option<MeshLink<'_>>, masked: bool) -> Result<HostShader, String> {
    let masked = variant_masked(link.as_ref(), masked);
    use arden_shader::emit;
    // (The container's name as run logs give it, for the settings that name programs.)
    let translate = |c: &[u8]| {
        let _turn = worker_turn();
        let hash = blake3::hash(c).to_hex();
        let run = || match &link {
            None => emit::translate(c),
            Some(MeshLink::Pixel { .. }) => emit::link_pixel(c),
            Some(MeshLink::Mesh(pixel)) => emit::link_mesh(c, *pixel),
        };
        emit::with_program(&hash[..16], || {
            let out = if masked { emit::with_pixel_mask(run) } else { run() };
            // (The programs still held to their header's LDS size, to find the face ones
            // missing from the exempt list.)
            #[cfg(feature = "diagnostics")]
            if emit::lds_clamped() > 0 {
                tracing::info!(
                    shader = %&hash[..16],
                    accesses = emit::lds_clamped(),
                    mesh = emit::lds_clamped_mesh(),
                    "LDS bounds kept"
                );
            }
            out
        })
        .map_err(|e| e.to_string())
    };
    let key = variant_key(build(), link.as_ref(), masked);
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate),
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out, retaining the shader for the caller.
struct Translate<F> {
    translate: F,
    produced: Mutex<Option<HostShader>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        let encoded = encode(&shader);
        *self.produced.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        Ok(encoded)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let mut converter = Translate {
        translate,
        produced: Mutex::new(None),
    };
    let key = CacheKey::new(&converter, &input);
    let path = cache.path_for(&key);
    if let Some(shader) = std::fs::read(&path).ok().and_then(|bytes| decode(&bytes)) {
        if !arden_shader::emit::sampled_marks_on() && shader.root_uavs.contains(&arden_shader::emit::SLOT_SAMPLED) {
            tracing::debug!(
                entry = %entry_name(&path),
                "shader cache entry carries SLOT_SAMPLED while ARDEN_SAMPLED_MARKS=0; translating again"
            );
            let _ = std::fs::remove_file(&path);
        } else {
            HITS.fetch_add(1, Ordering::Relaxed);
            Cache::mark_used(&path);
            tracing::debug!(entry = %entry_name(&path), "shader from the cache");
            return Ok(shader);
        }
    }

    let published = cache.convert_and_store(&key, &converter, &input);
    if let Some(shader) = converter.produced.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
        MISSES.fetch_add(1, Ordering::Relaxed);
        match published {
            Ok(()) => tracing::debug!(entry = %entry_name(&path), "shader translated and cached"),
            Err(error) => tracing::debug!(entry = %entry_name(&path), %error, "shader translated, cache write failed"),
        }
        return Ok(shader);
    }
    Err(format!("{:#}", published.expect_err("successful conversion retains its shader")))
}

/// An entry's name without the folders above it (they are the user's).
fn entry_name(path: &std::path::Path) -> String {
    let parent = path.parent().and_then(|p| p.file_name()).unwrap_or_default();
    format!("<path>/{}/{}", parent.to_string_lossy(), path.file_name().unwrap_or_default().to_string_lossy())
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Exact VSH1 serialized size: ten fixed words, byte payloads and records.
fn encoded_len(s: &HostShader) -> usize {
    40 + s.dxil.len()
        + 16 * s.user_data.len()
        + 16 * s.samplers.len()
        + 40 * s.static_samplers.len()
        + s.root_cbvs.len()
        + s.root_srvs.len()
        + s.root_uavs.len()
        + 20 * s.root_indexed_views.len()
        + ray_queries_len(s)
        + promoted_cbvs_len(s)
}

/// With `ARDEN_HW_RT=1`: the ray queries' record after the rest, none for
/// a program without any (so the entries of every other one are as before).
/// A program with promoted constant buffers has the record whatever it holds:
/// theirs comes after it ([`promoted_cbvs_len`]).
fn ray_queries_len(s: &HostShader) -> usize {
    let q = &s.ray_queries;
    if *q == arden_shader::emit::RayQueries::default() && s.promoted_cbvs.is_empty() && s.light_views.is_empty() {
        return 0;
    }
    16 + 12 * q.tlas_srvs.len() + q.why.as_ref().map_or(0, String::len)
}

/// With `ARDEN_CBV_ROOT=1`: the promoted constant buffers' record, the last
/// of an entry, behind the ray queries' one; none for a program without any
/// (so the entries of every other one are as before). With
/// `ARDEN_TABLES_LIGHT=1`, for a program that has light views: [`LIGHT_MARK`],
/// how many light views and how many promoted constant buffers follow, then
/// those, then these (both counts first, so that an entry cut short between
/// the two is none).
fn promoted_cbvs_len(s: &HostShader) -> usize {
    if !s.light_views.is_empty() {
        return 12 + LIGHT_VIEW_WORDS * 4 * s.light_views.len() + PROMOTED_CBV_WORDS * 4 * s.promoted_cbvs.len();
    }
    if s.promoted_cbvs.is_empty() {
        return 0;
    }
    4 + PROMOTED_CBV_WORDS * 4 * s.promoted_cbvs.len()
}

/// The words of one promoted constant buffer in an entry.
const PROMOTED_CBV_WORDS: usize = 5;

/// The words of one light view in an entry.
const LIGHT_VIEW_WORDS: usize = 2;

/// In front of an entry's light views ([`promoted_cbvs_len`]): no count of
/// promoted constant buffers, which there are four of at most.
const LIGHT_MARK: u32 = u32::from_le_bytes(*b"LVW1");

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    // Allocate once; avoid growing and copying a potentially large DXIL
    // payload when its metadata is appended.
    let mut out = Vec::with_capacity(encoded_len(s));
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    let q = &s.ray_queries;
    if ray_queries_len(s) > 0 {
        word(&mut out, q.tlas_srvs.len() as u32);
        for &(tlas, table, dword) in &q.tlas_srvs {
            word(&mut out, u32::from(tlas));
            word(&mut out, u32::from(table));
            word(&mut out, dword);
        }
        word(&mut out, u32::from(q.found[0]) | u32::from(q.found[1]) << 16);
        word(&mut out, u32::from(q.lifted[0]) | u32::from(q.lifted[1]) << 16);
        let why = q.why.as_deref().unwrap_or("");
        word(&mut out, why.len() as u32);
        out.extend(why.as_bytes());
    }
    // (Only when there are some: entries made before keep their bytes. The
    // ray queries' record is written in front of them then, empty or not.)
    if !s.light_views.is_empty() {
        word(&mut out, LIGHT_MARK);
        word(&mut out, s.light_views.len() as u32);
        word(&mut out, s.promoted_cbvs.len() as u32);
        for v in &s.light_views {
            word(&mut out, u32::from(v.table_slot));
            word(&mut out, v.table_offset_dwords);
        }
    } else if !s.promoted_cbvs.is_empty() {
        word(&mut out, s.promoted_cbvs.len() as u32);
    }
    for p in &s.promoted_cbvs {
        let words: [u32; PROMOTED_CBV_WORDS] =
            [u32::from(p.root_slot), u32::from(p.table_slot), p.table_offset_dwords, u32::from(p.exclusive), p.max_end];
        for value in words {
            word(&mut out, value);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        // Reject impossible record counts before allocation or iteration.
        // Division avoids overflow even when a corrupt count is u32::MAX.
        fn count(&mut self, stride: usize) -> Option<usize> {
            let n = self.word()? as usize;
            (n <= self.0.len() / stride).then_some(n)
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.count(16)?;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.count(16)?;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.count(40)?;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.count(20)?;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mut ray_queries = arden_shader::emit::RayQueries::default();
    let rays = !r.0.is_empty();
    if rays {
        let n = r.count(12)?;
        for _ in 0..n {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        let (found, lifted) = (r.word()?, r.word()?);
        ray_queries.found = [found as u16, (found >> 16) as u16];
        ray_queries.lifted = [lifted as u16, (lifted >> 16) as u16];
        let why = r.list()?;
        if !why.is_empty() {
            ray_queries.why = Some(String::from_utf8(why).ok()?);
        }
    }
    // Behind the ray queries' record, and only with it in front. (A record
    // of no ray queries with nothing behind it is never written: such an
    // entry is one of promoted constant buffers cut short, not a whole one.)
    if rays && r.0.is_empty() && ray_queries == arden_shader::emit::RayQueries::default() {
        return None;
    }
    let mut promoted_cbvs = Vec::new();
    let mut light_views = Vec::new();
    // (A record of none is never written: no entry.)
    let promoted = if r.0.starts_with(&LIGHT_MARK.to_le_bytes()) {
        r.word()?;
        let n = r.count(LIGHT_VIEW_WORDS * 4)?;
        let promoted = r.word()? as usize;
        if n == 0 || n > arden_shader::emit::LIGHT_VIEWS {
            return None;
        }
        for _ in 0..n {
            light_views.push(LightView {
                table_slot: u8::try_from(r.word()?).ok()?,
                table_offset_dwords: r.word()?,
            });
        }
        (promoted <= r.0.len() / (PROMOTED_CBV_WORDS * 4)).then_some(promoted)?
    } else if !r.0.is_empty() {
        let n = r.count(PROMOTED_CBV_WORDS * 4)?;
        if n == 0 {
            return None;
        }
        n
    } else {
        0
    };
    for _ in 0..promoted {
        promoted_cbvs.push(PromotedCbv {
            root_slot: u8::try_from(r.word()?).ok()?,
            table_slot: u8::try_from(r.word()?).ok()?,
            table_offset_dwords: r.word()?,
            exclusive: r.word()? != 0,
            max_end: r.word()?,
        });
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        ray_queries,
        promoted_cbvs,
        light_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            promoted_cbvs: Vec::new(),
            light_views: Vec::new(),
        }
    }

    #[test]
    fn a_program_with_ray_queries_comes_back_with_them_and_one_without_as_before() {
        let plain = shader();
        assert_eq!(encode(&plain).len(), encoded_len(&plain));
        let mut lifted = shader();
        lifted.ray_queries = arden_shader::emit::RayQueries {
            tlas_srvs: vec![(arden_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32: orphan inner/unpaired bvh32".to_owned()),
        };
        let bytes = encode(&lifted);
        assert_eq!(bytes.len(), encoded_len(&lifted));
        let back = decode(&bytes).expect("decoded");
        assert_eq!(back.ray_queries, lifted.ray_queries);
        assert_eq!(decode(&encode(&plain)).expect("decoded").ray_queries, Default::default());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "a cut record is no entry");
    }

    #[test]
    fn unset_and_empty_settings_do_not_reuse_a_cached_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let mut outputs = Vec::new();
        for setting in [Some(""), None, Some("skip-one"), None, Some("")] {
            let mut input = b"setting".to_vec();
            append_setting_value(&mut input, setting.map(std::ffi::OsStr::new));
            let build = blake3::hash(&input);
            let result = cached(&cache, build.as_bytes(), b"synthetic", |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                let mut value = shader();
                value.dxil.push(match setting { None => 0, Some("") => 1, _ => 2 });
                Ok(value)
            }).unwrap();
            outputs.push(*result.dxil.last().unwrap());
        }
        assert_eq!(outputs, [1, 0, 2, 0, 1]);
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn nv06_linked_pixel_mask_cache_identity() {
        let base = [7u8; 32];

        let linked = MeshLink::Pixel { masked: false };
        let linked_masked = MeshLink::Pixel { masked: true };
        let depth_only = MeshLink::Mesh(None);
        let paired_a = MeshLink::Mesh(Some(b"synthetic pixel A"));
        let paired_b = MeshLink::Mesh(Some(b"synthetic pixel B"));

        assert!(!variant_masked(None, false));
        assert!(variant_masked(None, true));
        assert!(!variant_masked(Some(&linked), false));
        assert!(variant_masked(Some(&linked_masked), false));
        assert!(!variant_masked(Some(&depth_only), false));

        let keys = [
            variant_key(base, None, false),
            variant_key(base, None, true),
            variant_key(base, Some(&linked), false),
            variant_key(base, Some(&linked_masked), false),
            variant_key(base, Some(&depth_only), false),
            variant_key(base, Some(&paired_a), false),
            variant_key(base, Some(&paired_b), false),
        ];

        let distinct: std::collections::HashSet<_> =
            keys.iter().collect();

        assert_eq!(distinct.len(), keys.len());
        assert_eq!(keys[0], base);

        // Existing linked-pixel cache keys remain unchanged.
        let mut hash = blake3::Hasher::new();
        hash.update(&base);
        hash.update(b"linked pixel");
        assert_eq!(keys[2], *hash.finalize().as_bytes());

        // The linked and masked modes compose into a distinct key.
        let mut hash = blake3::Hasher::new();
        hash.update(&keys[2]);
        hash.update(b"pixel-mask");
        assert_eq!(keys[3], *hash.finalize().as_bytes());

        assert_eq!(
            keys[3],
            variant_key(base, Some(&linked_masked), true)
        );
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    /// No more than the limit translate at once, and every one gets a turn.
    #[test]
    fn turns_hold_the_limit() {
        use std::sync::atomic::AtomicU32;
        let turns = &Turns::new(3);
        let (now, most) = (&AtomicU32::new(0), &AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(move || {
                    for _ in 0..20 {
                        let _turn = turns.take();
                        most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!((1..=3).contains(&most.load(Ordering::SeqCst)));
        assert_eq!(*turns.busy.lock().unwrap(), 0);
        assert_eq!(Turns::new(0).limit, 1);
    }

    #[test]
    fn unreplaceable_cache_entry_still_yields_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7; 32];
        let container = b"synthetic shader";
        assert_eq!(cached(&cache, &build, container, |_| Ok(shader())), Ok(shader()));
        // Entries are in folders below the root; the root also holds the
        // cache's own marker (`TOUCHED_SINCE`, for pruning).
        let entries = || walk(dir.path()).into_iter().filter(|p| p.parent() != Some(dir.path())).collect::<Vec<_>>();
        let path = entries().pop().expect("published cache entry");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let runs = AtomicU64::new(0);
        assert_eq!(cached(&cache, &build, container, |_| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        }), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(path.is_dir());
        assert!(entries().is_empty());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn encoded_size_matches_large_and_empty_records() {
        let mut large = shader();
        large.dxil = vec![0x5a; 1 << 20];
        large.user_data = (0..513).map(|_| shader().user_data.remove(0)).collect();
        large.samplers = vec![[1, 2, 3, 4]; 257];
        large.root_indexed_views = (0..513).map(|_| shader().root_indexed_views.remove(0)).collect();
        let encoded = encode(&large);
        assert_eq!(encoded.len(), encoded_len(&large));
        assert_eq!(decode(&encoded), Some(large));

        let mut empty = shader();
        empty.dxil.clear();
        empty.user_data.clear();
        empty.samplers.clear();
        empty.static_samplers.clear();
        empty.root_cbvs.clear();
        empty.root_srvs.clear();
        empty.root_uavs.clear();
        empty.root_indexed_views.clear();
        assert_eq!(encoded_len(&empty), 40);
        assert_eq!(decode(&encode(&empty)), Some(empty));
    }

    #[test]
    fn impossible_record_counts_and_all_truncated_prefixes_are_rejected() {
        let s = shader();
        let bytes = encode(&s);
        let user = 12 + s.dxil.len();
        let samplers = user + 4 + 16 * s.user_data.len();
        let static_samplers = samplers + 4 + 16 * s.samplers.len();
        let indexed = static_samplers + 4 + 40 * s.static_samplers.len()
            + 12 + s.root_cbvs.len() + s.root_srvs.len() + s.root_uavs.len();
        for offset in [user, samplers, static_samplers, indexed] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(decode(&corrupt), None, "count at {offset}");
        }
        for end in 0..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        assert_eq!(decode(&bytes), Some(s));
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// Promoted constant buffers (`ARDEN_CBV_ROOT`) come back as they went,
    /// and an entry without them has the bytes entries had before them.
    #[test]
    fn promoted_constant_buffers_round_trip() {
        let mut s = shader();
        let before = encode(&s);
        s.promoted_cbvs = vec![
            PromotedCbv { root_slot: 242, table_slot: 3, table_offset_dwords: 16, exclusive: true, max_end: 256 },
            PromotedCbv { root_slot: 243, table_slot: 5, table_offset_dwords: 0, exclusive: false, max_end: 64 },
        ];
        let bytes = encode(&s);
        assert_eq!(bytes.len(), encoded_len(&s));
        assert_eq!(&bytes[..before.len()], before.as_slice());
        assert_eq!(decode(&bytes), Some(s.clone()));
        for end in before.len() + 1..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        // Beside ray queries (`ARDEN_HW_RT`), whose record lies in front.
        s.ray_queries = arden_shader::emit::RayQueries {
            tlas_srvs: vec![(arden_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32".to_owned()),
        };
        let both = encode(&s);
        assert_eq!(both.len(), encoded_len(&s));
        assert_eq!(decode(&both), Some(s.clone()));
        // And a program with ray queries alone has the bytes it had.
        s.promoted_cbvs.clear();
        let rays = encode(&s);
        assert_eq!(rays.len(), encoded_len(&s));
        assert_eq!(&both[..rays.len()], rays.as_slice());
        assert_eq!(decode(&rays), Some(s));
    }

    /// Light views (`ARDEN_TABLES_LIGHT`) come back as they went, alone,
    /// beside promoted constant buffers and beside ray queries; an entry
    /// without them has the bytes it had, and one cut short anywhere in
    /// their record or behind it is none.
    #[test]
    fn light_views_round_trip() {
        let mut s = shader();
        let before = encode(&s);
        s.light_views = vec![
            LightView { table_slot: 1, table_offset_dwords: 8 },
            LightView { table_slot: 1, table_offset_dwords: 48 },
            LightView { table_slot: 4, table_offset_dwords: 0 },
        ];
        let bytes = encode(&s);
        assert_eq!(bytes.len(), encoded_len(&s));
        assert_eq!(&bytes[..before.len()], before.as_slice());
        assert_eq!(decode(&bytes), Some(s.clone()));
        for end in before.len() + 1..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        s.promoted_cbvs = vec![PromotedCbv { root_slot: 242, table_slot: 3, table_offset_dwords: 16, exclusive: true, max_end: 256 }];
        let both = encode(&s);
        assert_eq!(both.len(), encoded_len(&s));
        assert_eq!(decode(&both), Some(s.clone()));
        for end in before.len() + 1..both.len() {
            assert_eq!(decode(&both[..end]), None, "truncation at {end} beside a promoted constant buffer");
        }
        s.ray_queries = arden_shader::emit::RayQueries {
            tlas_srvs: vec![(arden_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32".to_owned()),
        };
        let all = encode(&s);
        assert_eq!(all.len(), encoded_len(&s));
        assert_eq!(decode(&all), Some(s.clone()));
        // A count of light views past the most a program has is no entry.
        s.light_views = vec![LightView { table_slot: 1, table_offset_dwords: 0 }; arden_shader::emit::LIGHT_VIEWS + 1];
        assert_eq!(decode(&encode(&s)), None);
    }

    /// Toggling `ARDEN_BVH_NO_HIT` or `ARDEN_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "ARDEN_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |no_hit: Option<&str>, builder: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("ARDEN_BVH_NO_HIT")
            .env_remove("ARDEN_BVH_BUILDER");
            if let Some(v) = no_hit {
                cmd.env("ARDEN_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("ARDEN_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        assert_eq!(default_key, disabled, "default is off and matches ARDEN_BVH_NO_HIT=0");
        assert_eq!(default_key, builder_on, "default shares key with ARDEN_BVH_BUILDER=1");
        assert_eq!(
            default_key, builder_overrides_no_hit,
            "ARDEN_BVH_BUILDER=1 disables ARDEN_BVH_NO_HIT=1"
        );
        assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
        assert_ne!(default_key, opt_in_on, "ARDEN_BVH_NO_HIT=1 must use a distinct key");
    }

    /// Every switch the translator reads (`arden_shader::emit::SWITCHES`,
    /// gathered from its sources at build time) is in the key by name
    /// ([`KEYED`]), in it another way, or changes no translation. A new one
    /// that is none of these fails here instead of being served translations
    /// made without it.
    #[test]
    fn every_switch_of_the_translator_is_in_the_key() {
        // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit` (which reads
        // `ARDEN_BVH_BUILDER` too), and `host_settings` (`host_rdna`).
        const ELSEWHERE: &[&str] = &[
            "ARDEN_SHADER_LOOP_LIMIT",
            "ARDEN_GROUP_SYNC",
            "ARDEN_EARLY_DEPTH",
            "ARDEN_SHADER_OPT",
            "ARDEN_BVH_NO_HIT",
            "ARDEN_BVH_BUILDER",
            "ARDEN_RDNA_FLOAT",
            // Keyed only when on, beside ARDEN_BVH_NO_HIT.
            "ARDEN_PORT_CBV",
            // Keyed only when set, beside the fixed part (`particle_knee`).
            "ARDEN_PARTICLE_KNEE",
            // Hardware ray tracing: keyed only when on, as ARDEN_PORT_CBV.
            "ARDEN_HW_RT",
            // Keyed only when 0 and hardware ray tracing is on (no loop lifted).
            "ARDEN_HW_RT_LIFT",
            // From origin: keyed only when on, beside ARDEN_EARLY_DEPTH (`cbv_root`).
            "ARDEN_CBV_ROOT",
            // Keyed only when on, behind ARDEN_CBV_ROOT (`tables_light`).
            "ARDEN_TABLES_LIGHT",
            // Keyed only when on, behind ARDEN_TABLES_LIGHT (`arena_roots`).
            "ARDEN_ARENA_ROOTS",
            // Keyed only when on, behind ARDEN_ARENA_ROOTS (`arena_views`).
            "ARDEN_ARENA_VIEWS",
            // Keyed only when on, behind ARDEN_ARENA_VIEWS (`root_windows`).
            "ARDEN_ROOT_WINDOWS",
            // Keyed only when on and ARDEN_ARENA_ROOTS too (`arena_roots_all`).
            "ARDEN_ARENA_ROOTS_ALL",
        ];
        // What it says or writes out beside a translation, the host it is told
        // of (`host_settings` holds what it learns of it), where its tools are,
        // and its tests'.
        const NOT_TRANSLATION: &[&str] = &[
            "ARDEN_WAVE_WHY",
            "ARDEN_HW_RT_WHY",
            "ARDEN_KNOWN_SHADERS",
            "ARDEN_FOLD_DUMP",
            "ARDEN_DESC_WHY",
            "ARDEN_EMIT_DUMP",
            "ARDEN_SHADER_CENSUS",
            "ARDEN_ADAPTER",
            "ARDEN_WARP",
            "ARDEN_D3D12_DEBUG",
            "ARDEN_DXIL",
            "ARDEN_PC_DXC",
            "ARDEN_CONSOLE_DXC",
            "ARDEN_DIFF_ONLY",
            "ARDEN_PROBE",
            "ARDEN_REF_VS",
            "ARDEN_REF_PS",
            "ARDEN_SHADER_SOURCE_HASH",
            "ARDEN_SHADER_SWITCHES",
            "ARDEN_REQUIRE_HW_GPU",
            // (the lane-exact model's tests: where the console programs are)
            "ARDEN_EXACT64_SHADERS",
            "ARDEN_EXACT64_HASHES",
        ];
        let read: Vec<&str> = arden_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
        assert!(read.contains(&"ARDEN_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
        let unkeyed: Vec<&str> = read
            .iter()
            .copied()
            .filter(|s| !KEYED.contains(s) && !ELSEWHERE.contains(s) && !NOT_TRANSLATION.contains(s))
            .collect();
        assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
        // And no name above is one the translator no longer reads.
        for name in KEYED.iter().chain(ELSEWHERE).chain(NOT_TRANSLATION) {
            assert!(read.contains(name), "{name} is not read by the translator any more");
        }
    }

    /// The key of a run with `vars` set (and the other names of `clear`
    /// unset), from a process of its own: the key is made once a process.
    fn key_with(test: &str, clear: &[&str], vars: &[(&str, &str)]) -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([test, "--nocapture", "--test-threads=1"]).env(KEY_CHILD, "1");
        for name in clear {
            cmd.env_remove(name);
        }
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("cache-key-of-child=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    }

    const KEY_CHILD: &str = "ARDEN_CACHE_KEY_CHILD";

    /// `arden play` sets `ARDEN_BVH_MISS=1` in every run, and the menu's
    /// RAY TRACING sets `ARDEN_BVH_BUILDER=1` beside it, which turns the
    /// misses off in the translator. The two runs had one key: each was
    /// served the other's translations.
    #[test]
    fn the_builder_beside_bvh_miss_changes_the_shader_cache_key() {
        const ME: &str = "the_builder_beside_bvh_miss_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_BVH_MISS", "ARDEN_BVH_BUILDER", "ARDEN_BVH_NO_HIT"];
        let miss = key_with(ME, &clear, &[("ARDEN_BVH_MISS", "1")]);
        let miss_and_builder = key_with(ME, &clear, &[("ARDEN_BVH_MISS", "1"), ("ARDEN_BVH_BUILDER", "1")]);
        let miss_builder_off = key_with(ME, &clear, &[("ARDEN_BVH_MISS", "1"), ("ARDEN_BVH_BUILDER", "0")]);
        let neither = key_with(ME, &clear, &[]);
        let builder_alone = key_with(ME, &clear, &[("ARDEN_BVH_BUILDER", "1")]);
        assert_ne!(miss, miss_and_builder, "rays that miss every node and rays that walk are two translations");
        assert_eq!(miss, miss_builder_off, "a builder that is off changes nothing");
        assert_ne!(miss, neither);
        assert_eq!(neither, builder_alone, "without the switch the builder changes no translation");
    }

    /// Translations that read table constant buffers through root SRVs
    /// (`ARDEN_CBV_ROOT=1`) have a key of their own, and a run without the
    /// switch, or with it at 0, the key it had.
    #[test]
    fn cbv_root_changes_the_shader_cache_key() {
        const ME: &str = "cbv_root_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_CBV_ROOT"];
        let unset = key_with(ME, &clear, &[]);
        let off = key_with(ME, &clear, &[("ARDEN_CBV_ROOT", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_CBV_ROOT", "1")]);
        assert_eq!(unset, off, "0 is unset");
        assert_ne!(unset, on, "promoted constant buffers are another translation");
    }

    /// Translations that read root constant buffers and root SRVs as title
    /// memory by address (`ARDEN_ARENA_ROOTS=1`) have a key of their own,
    /// and a run without the switch, or with it at 0, the key it had.
    #[test]
    fn arena_roots_changes_the_shader_cache_key() {
        const ME: &str = "arena_roots_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("
cache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_ARENA_ROOTS"];
        let unset = key_with(ME, &clear, &[]);
        let off = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "1")]);
        assert_eq!(unset, off, "0 is unset");
        assert_ne!(unset, on, "root views read by address are another translation");
    }

    /// Translations that read tables' views by address (`ARDEN_ARENA_VIEWS=1`)
    /// have a key of their own, and a run without the switch, or with it at 0,
    /// the key it had.
    #[test]
    fn arena_views_changes_the_shader_cache_key() {
        const ME: &str = "arena_views_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("
cache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_ARENA_VIEWS", "ARDEN_ARENA_ROOTS"];
        let unset = key_with(ME, &clear, &[]);
        let off = key_with(ME, &clear, &[("ARDEN_ARENA_VIEWS", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_ARENA_VIEWS", "1")]);
        let roots = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "1")]);
        assert_eq!(unset, off, "0 is unset");
        assert_ne!(unset, on, "views read by address are another translation");
        assert_ne!(on, roots, "and not the one of root views read by address");
    }

    /// Translations that read root SRVs by address by their vector loads too
    /// (`ARDEN_ARENA_ROOTS_ALL=1`, with `ARDEN_ARENA_ROOTS=1`) have a key
    /// of their own; alone, or at 0, the switch changes nothing.
    #[test]
    fn arena_roots_all_changes_the_shader_cache_key() {
        const ME: &str = "arena_roots_all_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("
cache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_ARENA_ROOTS_ALL", "ARDEN_ARENA_ROOTS"];
        let unset = key_with(ME, &clear, &[]);
        let alone = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS_ALL", "1")]);
        let roots = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "1")]);
        let off = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "1"), ("ARDEN_ARENA_ROOTS_ALL", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_ARENA_ROOTS", "1"), ("ARDEN_ARENA_ROOTS_ALL", "1")]);
        assert_eq!(unset, alone, "without ARDEN_ARENA_ROOTS it is nothing");
        assert_eq!(roots, off, "0 is unset");
        assert_ne!(roots, on, "vector loads by address are another translation");
    }

    /// Translations that read root SRVs at an offset the draw gives
    /// (`ARDEN_ROOT_WINDOWS=1`) have a key of their own, and a run without
    /// the switch, or with it at 0, the key it had.
    #[test]
    fn root_windows_changes_the_shader_cache_key() {
        const ME: &str = "root_windows_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("
cache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_ROOT_WINDOWS"];
        let unset = key_with(ME, &clear, &[]);
        let off = key_with(ME, &clear, &[("ARDEN_ROOT_WINDOWS", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_ROOT_WINDOWS", "1")]);
        assert_eq!(unset, off, "0 is unset");
        assert_ne!(unset, on, "root SRVs read at the draw's offset are another translation");
    }

    /// Translations that read tables' buffer views through per-draw records
    /// (`ARDEN_TABLES_LIGHT=1`) have a key of their own, and a run without
    /// the switch, or with it at 0, the key it had.
    #[test]
    fn tables_light_changes_the_shader_cache_key() {
        const ME: &str = "tables_light_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["ARDEN_TABLES_LIGHT", "ARDEN_CBV_ROOT"];
        let unset = key_with(ME, &clear, &[]);
        let off = key_with(ME, &clear, &[("ARDEN_TABLES_LIGHT", "0")]);
        let on = key_with(ME, &clear, &[("ARDEN_TABLES_LIGHT", "1")]);
        let both = key_with(ME, &clear, &[("ARDEN_TABLES_LIGHT", "1"), ("ARDEN_CBV_ROOT", "1")]);
        assert_eq!(unset, off, "0 is unset");
        assert_ne!(unset, on, "views read through records are another translation");
        assert_ne!(on, both, "and with promoted constant buffers beside them another one");
    }
}
