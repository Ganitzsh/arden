//! Title packs: everything the layer knows of one build of one title, in a
//! file outside the repository (the parent fork's `TITLEPACK.md` is the design).
//!
//! The layer ran one title for weeks, and what it learned of it went into
//! the tree: the build's hash and archives, patches of its code keyed by
//! image offsets and window hashes, shader hashes and names, switch values
//! tuned on it. A pack holds that for one build, so the layer itself names
//! no title: with no pack it runs a build as it ran any unknown build
//! before, and another title needs a pack, not a fork.
//!
//! A pack is TOML (`<arden home>\packs\*.toml`, or the file
//! `ARDEN_PACK` names; `ARDEN_PACK=0` takes none). It is taken only for
//! the builds its `builds` list names (the executable's full BLAKE3, which
//! `arden run` computes anyway), so everything in it is checked against
//! the build once before anything else; every window a change is made in is
//! checked again by its own hash before anything of its kind is written.
//!
//! What a pack may hold: places (image offsets), window lengths and hashes,
//! shader hashes and names, switch values, file names and sizes of the
//! package, and bytes of our own code. Never the title's bytes: where the
//! tree kept a few bytes of the title as a signature, a pack keeps the
//! window's hash (docs/asset-policy.md).
//!
//! What stays in the layer is its behaviours (hooking the view heap's
//! stores, holding a watchdog's flag, the frame-rate reads): code of ours
//! that asks the active pack for the places it works on, by name, and does
//! nothing when there are none.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

pub mod heap;
pub mod package;
#[cfg(windows)]
pub mod plugin;
pub mod prepare;

/// The format this layer reads (`[pack] format`).
pub const FORMAT: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum PackError {
    #[error("reading {path}: {source}")]
    Read { path: PathBuf, source: std::io::Error },
    #[error("{path}: {source}")]
    Parse { path: PathBuf, source: Box<toml::de::Error> },
    #[error("{path}: {why}")]
    Invalid { path: PathBuf, why: String },
    #[error("two packs are for build {hash}: {first} and {second}")]
    Two { hash: String, first: PathBuf, second: PathBuf },
    #[error("{path} (ARDEN_PACK) is not for build {hash}")]
    NotForBuild { path: PathBuf, hash: String },
}

/// What a window's bytes hash to: BLAKE3-64 (the low eight bytes of the
/// BLAKE3-256 digest, little-endian, written as the 16 hex digits of that
/// number, as the loader's site tables have always written it) or the whole
/// BLAKE3-256 (64 hex digits).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Digest {
    Short(u64),
    Full([u8; 32]),
}

impl Digest {
    /// BLAKE3-64 of `bytes`.
    pub fn short_of(bytes: &[u8]) -> u64 {
        let digest = blake3::hash(bytes);
        u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap_or_default())
    }

    /// Whether `bytes` hash to this.
    pub fn matches(&self, bytes: &[u8]) -> bool {
        match self {
            Digest::Short(d) => Self::short_of(bytes) == *d,
            Digest::Full(d) => blake3::hash(bytes).as_bytes() == d,
        }
    }

    pub fn parse(text: &str) -> Option<Digest> {
        let text = text.trim().trim_start_matches("0x");
        match text.len() {
            16 => u64::from_str_radix(text, 16).ok().map(Digest::Short),
            64 => {
                let bytes = parse_hex(text)?;
                Some(Digest::Full(bytes.try_into().ok()?))
            }
            _ => None,
        }
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Digest::Short(d) => write!(f, "{d:016x}"),
            Digest::Full(d) => f.write_str(&hex(d)),
        }
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        Digest::parse(&text).ok_or_else(|| serde::de::Error::custom(format!("not a digest of 16 or 64 hex digits: {text}")))
    }
}

/// Bytes written as hex digits (our own code, in `[[patch]] write`).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Hex(pub Vec<u8>);

impl<'de> Deserialize<'de> for Hex {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        parse_hex(&compact).map(Hex).ok_or_else(|| serde::de::Error::custom(format!("not hex bytes: {text}")))
    }
}

/// Bytes from hex digits (an even number of them).
pub fn parse_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.is_ascii() {
        return None;
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok()).collect()
}

/// Lowercase hex digits of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A run of the image's bytes and what they hash to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub rva: u32,
    pub len: u32,
    pub digest: Digest,
}

impl Window {
    /// Whether `bytes` (the image's, at the window) are the ones the pack was made from.
    pub fn matches(&self, bytes: &[u8]) -> bool {
        bytes.len() == self.len as usize && self.digest.matches(bytes)
    }

    /// The window in a mapped image (`base`, `size` bytes), if it lies inside it.
    pub fn in_image(&self, size: usize) -> Option<std::ops::Range<usize>> {
        let start = self.rva as usize;
        let end = start.checked_add(self.len as usize)?;
        (end <= size).then_some(start..end)
    }
}

/// A named place: an image offset, with a window to check when it is code
/// (or data whose first bytes are known). Data places without a window are
/// trusted because the pack is for this build.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Place {
    pub rva: u32,
    #[serde(default)]
    pub len: Option<u32>,
    #[serde(default)]
    pub digest: Option<Digest>,
}

impl Place {
    pub fn window(&self) -> Option<Window> {
        Some(Window { rva: self.rva, len: self.len?, digest: self.digest? })
    }
}

/// One place or a list of them under a name.
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(untagged)]
pub enum Places {
    One(Place),
    Many(Vec<Place>),
}

impl Places {
    pub fn all(&self) -> &[Place] {
        match self {
            Places::One(p) => std::slice::from_ref(p),
            Places::Many(v) => v,
        }
    }
}

/// A change of title code, made in the image before it is mapped: `write`
/// (our code) at `at` bytes into the window, once the window is checked.
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub name: String,
    pub rva: u32,
    pub len: u32,
    pub digest: Digest,
    pub write: Hex,
    #[serde(default)]
    pub at: u32,
    /// Every condition holds ([`condition`]).
    #[serde(default)]
    pub when: Vec<String>,
    /// No condition holds.
    #[serde(default)]
    pub unless: Vec<String>,
}

impl Patch {
    pub fn window(&self) -> Window {
        Window { rva: self.rva, len: self.len, digest: self.digest }
    }

    /// Whether this start asks for it.
    pub fn wanted(&self, fact: &dyn Fn(&str) -> bool) -> bool {
        self.when.iter().all(|c| condition(c, fact)) && !self.unless.iter().any(|c| condition(c, fact))
    }
}

/// A shader rule: shaders it matches get its tags.
#[derive(Clone, PartialEq, Eq, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShaderRule {
    /// 16-hex ids (the container's BLAKE3, as `ARDEN_LEAVE_OUT` takes them).
    #[serde(default)]
    pub hashes: Vec<String>,
    /// Names the container holds (bytes searched for): any of them.
    #[serde(default)]
    pub names: Vec<String>,
    /// Names the container must hold as well (all of them) ...
    #[serde(default)]
    pub with: Vec<String>,
    /// ... and must not hold (none of them).
    #[serde(default)]
    pub without: Vec<String>,
    /// Stages the rule is for (`compute`, `pixel`, ...); empty: all.
    #[serde(default)]
    pub stages: Vec<String>,
    pub tags: Vec<String>,
    #[serde(default)]
    pub note: String,
    /// A shader of the community's in place of the translation, beside the pack.
    #[serde(default)]
    pub replace: Option<String>,
}

impl ShaderRule {
    pub fn matches(&self, stage: &str, hash: &str, container: &[u8]) -> bool {
        if !self.stages.is_empty() && !self.stages.iter().any(|s| s == stage) {
            return false;
        }
        // A `#` in a name stands for any hexadecimal digit (a variant's hash in a program's name).
        let holds = |n: &String| {
            let n = n.as_bytes();
            !n.is_empty()
                && container.windows(n.len()).any(|w| w.iter().zip(n).all(|(&c, &p)| if p == b'#' { c.is_ascii_hexdigit() } else { c == p }))
        };
        (self.hashes.iter().any(|h| h.eq_ignore_ascii_case(hash)) || self.names.iter().any(holds))
            && self.with.iter().all(holds)
            && !self.without.iter().any(holds)
    }
}

/// A file of the package the build cannot start without.
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequiredFile {
    /// Relative to the executable's folder, `/`-separated.
    pub path: String,
    pub size: u64,
    /// What the title does without it, as told to the player.
    pub without: String,
}

#[derive(Clone, PartialEq, Eq, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    /// The archive the title opens first, beside the executable.
    #[serde(default)]
    pub startup_archive: Option<String>,
    /// The archives beside the executable, by name.
    #[serde(default)]
    pub archives: Vec<String>,
    #[serde(default)]
    pub required: Vec<RequiredFile>,
    /// The title's service configuration id, the folder of its saves (`<user>\<scid>`).
    #[serde(default)]
    pub save_scid: Option<String>,
    /// The save container the title keeps its own settings in (`<name>~<id>`), kept out of
    /// shared saves.
    #[serde(default)]
    pub settings_container: Option<String>,
    /// The file name extension of the title's archives (without the dot), the bytes each
    /// starts with, and the folders under the executable's that hold more of them: an archive
    /// that does not start so is damaged (`arden run` names it before the title starts).
    #[serde(default)]
    pub archive_extension: Option<String>,
    #[serde(default)]
    pub archive_magic: Option<String>,
    #[serde(default)]
    pub archive_folders: Vec<String>,
}

#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Info {
    pub format: u32,
    pub label: String,
    pub builds: Vec<String>,
    /// The executable's file name, for a launcher looking for the title in a folder.
    #[serde(default)]
    pub executable: Option<String>,
}

#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plugin {
    /// The DLL's file name, beside the pack.
    pub dll: String,
}

/// A pack as read.
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pack {
    pub pack: Info,
    #[serde(default)]
    pub package: Package,
    #[serde(default)]
    pub switches: BTreeMap<String, String>,
    /// Switches a launcher's cheapest preset (F1's ULTRA PERFORMANCE) sets for this title over
    /// its own, such as the memory budgets that keep the title playable on a small card.
    #[serde(default)]
    pub ultra_switches: BTreeMap<String, String>,
    #[serde(default)]
    pub places: BTreeMap<String, Places>,
    /// Named numbers a behaviour needs of the title that are not places in the image: offsets
    /// in its structures, strides, type codes, hashes of its names, sizes.
    #[serde(default)]
    pub values: BTreeMap<String, u64>,
    #[serde(default, rename = "patch")]
    pub patches: Vec<Patch>,
    #[serde(default, rename = "shader")]
    pub shaders: Vec<ShaderRule>,
    #[serde(default)]
    pub heap_hooks: Option<heap::HeapHooks>,
    #[serde(default)]
    pub plugin: Option<Plugin>,
    /// The file it was read from (empty for a pack made in memory).
    #[serde(skip)]
    pub path: PathBuf,
}

impl Pack {
    /// Reads a pack from its text and checks it whole.
    pub fn parse(text: &str, path: &Path) -> Result<Pack, PackError> {
        let mut pack: Pack =
            toml::from_str(text).map_err(|e| PackError::Parse { path: path.to_owned(), source: Box::new(e) })?;
        pack.path = path.to_owned();
        pack.check().map_err(|why| PackError::Invalid { path: path.to_owned(), why })?;
        for rule in &mut pack.shaders {
            for h in &mut rule.hashes {
                *h = h.to_ascii_lowercase();
            }
        }
        for b in &mut pack.pack.builds {
            *b = b.to_ascii_lowercase();
        }
        Ok(pack)
    }

    pub fn read(path: &Path) -> Result<Pack, PackError> {
        let text = std::fs::read_to_string(path).map_err(|source| PackError::Read { path: path.to_owned(), source })?;
        Pack::parse(&text, path)
    }

    fn check(&self) -> Result<(), String> {
        if self.pack.format != FORMAT {
            return Err(format!("format {} (this layer reads {FORMAT})", self.pack.format));
        }
        if self.pack.builds.is_empty() {
            return Err("no builds".into());
        }
        for b in &self.pack.builds {
            if b.len() != 64 || !b.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err(format!("build {b} is not a BLAKE3 of 64 hex digits"));
            }
        }
        for p in &self.patches {
            let end = p.at as usize + p.write.0.len();
            if p.write.0.is_empty() || end > p.len as usize {
                return Err(format!("patch {}: {} bytes at {} do not fit its window of {}", p.name, p.write.0.len(), p.at, p.len));
            }
        }
        for (name, places) in &self.places {
            for p in places.all() {
                if p.len.is_some() != p.digest.is_some() {
                    return Err(format!("place {name}: a window needs both len and digest"));
                }
            }
        }
        for (i, rule) in self.shaders.iter().enumerate() {
            if rule.tags.is_empty() || rule.hashes.is_empty() && rule.names.is_empty() {
                return Err(format!("shader rule {} matches nothing or tags nothing", i + 1));
            }
            for h in &rule.hashes {
                if h.len() != 16 || !h.bytes().all(|c| c.is_ascii_hexdigit()) {
                    return Err(format!("shader rule {}: {h} is not a 16-hex shader id", i + 1));
                }
            }
        }
        for name in self.switches.keys().chain(self.ultra_switches.keys()) {
            if name.is_empty() || !name.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_') {
                return Err(format!("switch {name} is not a variable name"));
            }
        }
        if let Some(heap) = &self.heap_hooks {
            heap.check()?;
        }
        Ok(())
    }

    /// Whether the pack is for the build of this hash (hex, any case).
    pub fn for_build(&self, hash: &str) -> bool {
        self.pack.builds.iter().any(|b| b.eq_ignore_ascii_case(hash))
    }

    /// The folder the pack lies in (where its plugin and shaders are).
    pub fn dir(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new("."))
    }

    /// The first place of a name.
    pub fn place(&self, name: &str) -> Option<&Place> {
        self.places.get(name).and_then(|p| p.all().first())
    }

    /// A named number (`[values]`).
    pub fn value(&self, name: &str) -> Option<u64> {
        self.values.get(name).copied()
    }

    /// Every place of a name.
    pub fn places(&self, name: &str) -> &[Place] {
        self.places.get(name).map_or(&[], Places::all)
    }

    /// The tags of the rules a shader matches.
    pub fn shader_tags(&self, stage: &str, hash: &str, container: &[u8]) -> Vec<&str> {
        self.shaders
            .iter()
            .filter(|r| r.matches(stage, hash, container))
            .flat_map(|r| r.tags.iter().map(String::as_str))
            .collect()
    }

    /// Whether a shader has a tag.
    pub fn shader_tagged(&self, stage: &str, hash: &str, container: &[u8], tag: &str) -> bool {
        self.shader_tags(stage, hash, container).contains(&tag)
    }

    /// The hashes the rules with a tag name (names left out).
    pub fn hashes_tagged<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.shaders
            .iter()
            .filter(move |r| r.tags.iter().any(|t| t == tag))
            .flat_map(|r| r.hashes.iter().map(String::as_str))
    }

    /// Whether any rule has the tag.
    pub fn has_tag(&self, tag: &str) -> bool {
        self.shaders.iter().any(|r| r.tags.iter().any(|t| t == tag))
    }

    /// Puts the pack's switches into the environment where they are unset:
    /// (name, value, put in). A variable already set (by the user or a
    /// launcher) is kept and said so.
    ///
    /// # Safety
    /// No other thread reads or writes the environment meanwhile (the
    /// layer's start, before any of its threads).
    pub unsafe fn put_switches(&self) -> Vec<(String, String, bool)> {
        self.switches
            .iter()
            .map(|(k, v)| {
                // A pack outlives a rename of the switches' prefix: its names and values are
                // read as the layer spells them now (`arden_core::legacy`).
                let (k, v) = (arden_core::legacy::key(k).into_owned(), arden_core::legacy::value(v).into_owned());
                let unset = std::env::var_os(&k).is_none();
                if unset {
                    // SAFETY: the caller's.
                    unsafe { std::env::set_var(&k, &v) };
                }
                (k, v, unset)
            })
            .collect()
    }
}

/// Whether a condition of `when`/`unless` holds: `ARDEN_X` (set, not
/// empty and not `0`), `ARDEN_X=a|b` (its value, trimmed, is one of
/// them), `!<condition>`, or a fact the layer knows (`fact`).
pub fn condition(text: &str, fact: &dyn Fn(&str) -> bool) -> bool {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix('!') {
        return !condition(rest, fact);
    }
    let (name, values) = match text.split_once('=') {
        Some((n, v)) => (n.trim(), Some(v)),
        None => (text, None),
    };
    let is_variable = name.contains('_') && name.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_');
    if !is_variable {
        return fact(name);
    }
    // As the layer spells the switch now (`arden_core::legacy`: a pack outlives a rename).
    let value = std::env::var(arden_core::legacy::key(name).as_ref()).ok();
    match values {
        None => value.is_some_and(|v| !v.trim().is_empty() && v.trim() != "0"),
        Some(values) => value.is_some_and(|v| values.split('|').any(|w| arden_core::legacy::value(w.trim()) == v.trim())),
    }
}

/// Where packs are looked for: `<arden home>\packs`.
pub fn packs_dir() -> Option<PathBuf> {
    if let Some(home) = arden_core::config::home_override() {
        return Some(home.join("packs"));
    }
    std::env::var_os("LOCALAPPDATA").map(|b| PathBuf::from(b).join(arden_core::legacy::NAME).join("packs"))
}

/// Says in the log, in plain words, that the run has no pack: a title that has one
/// otherwise runs without it unnoticed (the launcher's own lines go to the console only).
/// Here and not in the launcher, which logs nothing itself: one dependency less there.
pub fn log_none(folder: &str) {
    tracing::warn!(
        folder,
        "no title pack for this build: the title runs with the layer's defaults only (no pack's fixes, patches or settings); put its pack in the folder or name its file with ARDEN_PACK"
    );
}

/// What a search for a build's pack found.
#[derive(Debug, Default)]
pub struct Search {
    pub pack: Option<Pack>,
    /// `ARDEN_PACK=0`: no pack looked for.
    pub off: bool,
    /// Files of the folder that are not packs this layer reads, and why.
    pub skipped: Vec<String>,
}

/// Finds the pack for the build `hash`: the file `ARDEN_PACK` names (an
/// error when it is not for this build), none with `ARDEN_PACK=0`, else
/// the one pack of [`packs_dir`] for it (an error when two are).
pub fn find(hash: &str) -> Result<Search, PackError> {
    find_named(std::env::var("ARDEN_PACK").ok().as_deref(), hash)
}

/// [`find`] with `named` in place of `ARDEN_PACK`: for a launcher given the pack its child
/// will take (`arden play --set ARDEN_PACK=...`), which is not in its own environment.
pub fn find_named(named: Option<&str>, hash: &str) -> Result<Search, PackError> {
    match named.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty()) {
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "none") => Ok(Search { off: true, ..Search::default() }),
        Some(v) => {
            let path = PathBuf::from(v);
            let pack = Pack::read(&path)?;
            if !pack.for_build(hash) {
                return Err(PackError::NotForBuild { path, hash: hash.to_owned() });
            }
            Ok(Search { pack: Some(pack), ..Search::default() })
        }
        None => match packs_dir() {
            Some(dir) => find_in(&dir, hash),
            None => Ok(Search::default()),
        },
    }
}

/// [`find`] in a folder.
pub fn find_in(dir: &Path, hash: &str) -> Result<Search, PackError> {
    let mut search = Search::default();
    let Ok(listed) = std::fs::read_dir(dir) else {
        return Ok(search);
    };
    let mut files: Vec<PathBuf> = listed
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("toml")))
        .collect();
    files.sort();
    for path in files {
        match Pack::read(&path) {
            Ok(pack) if pack.for_build(hash) => {
                if let Some(first) = &search.pack {
                    return Err(PackError::Two { hash: hash.to_owned(), first: first.path.clone(), second: path });
                }
                search.pack = Some(pack);
            }
            Ok(_) => {}
            Err(e) => search.skipped.push(e.to_string()),
        }
    }
    Ok(search)
}

/// The executables' file names the packs in [`packs_dir`] name (`[pack] executable`), for
/// finding a title in a folder; packs that cannot be read are passed over.
pub fn executables() -> Vec<String> {
    let Some(dir) = packs_dir() else {
        return Vec::new();
    };
    let Ok(listed) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = listed
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("toml")))
        .filter_map(|p| Pack::read(&p).ok()?.pack.executable)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The builds (BLAKE3, hex) the packs of [`packs_dir`] are for.
pub fn known_builds() -> Vec<String> {
    let Some(dir) = packs_dir() else {
        return Vec::new();
    };
    let Ok(listed) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut builds: Vec<String> = listed
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("toml")))
        .filter_map(|p| Pack::read(&p).ok())
        .flat_map(|p| p.pack.builds)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    builds.sort();
    builds.dedup();
    builds
}

static ACTIVE: OnceLock<Option<Pack>> = OnceLock::new();

/// Makes `pack` the run's pack (once; later calls change nothing) and
/// gives back the one in force.
pub fn install(pack: Option<Pack>) -> Option<&'static Pack> {
    ACTIVE.get_or_init(|| pack).as_ref()
}

/// The run's pack, if one was installed.
pub fn active() -> Option<&'static Pack> {
    ACTIVE.get().and_then(Option::as_ref)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUILD: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

    fn pack(extra: &str) -> Result<Pack, PackError> {
        Pack::parse(&format!("[pack]\nformat = 1\nlabel = \"test\"\nbuilds = [\"{BUILD}\"]\n{extra}"), Path::new("t.toml"))
    }

    #[test]
    fn digests_read_both_lengths_and_match() {
        let bytes = b"our own bytes";
        let short = Digest::short_of(bytes);
        let d = Digest::parse(&format!("{short:016x}")).unwrap();
        assert!(d.matches(bytes) && !d.matches(b"other"));
        let full = Digest::parse(blake3::hash(bytes).to_hex().as_str()).unwrap();
        assert!(full.matches(bytes) && !full.matches(b"other"));
        assert_eq!(full.to_string(), blake3::hash(bytes).to_hex().as_str());
        assert!(Digest::parse("123").is_none());
    }

    #[test]
    fn a_minimal_pack_is_for_its_build_only() {
        let p = pack("").unwrap();
        assert!(p.for_build(&BUILD.to_uppercase()));
        assert!(!p.for_build(&"0".repeat(64)));
        assert!(p.place("x").is_none() && p.places("x").is_empty());
    }

    #[test]
    fn bad_packs_are_refused_with_a_reason() {
        let bad = |t: &str| pack(t).unwrap_err().to_string();
        assert!(bad("[[patch]]\nname = \"n\"\nrva = 1\nlen = 2\ndigest = \"0000000000000000\"\nwrite = \"909090\"").contains("do not fit"));
        assert!(bad("[[shader]]\nhashes = [\"12\"]\ntags = [\"leave_out\"]").contains("16-hex"));
        assert!(bad("[[shader]]\nhashes = [\"0123456789abcdef\"]\ntags = []").contains("tags nothing"));
        assert!(bad("[switches]\nlower = \"1\"").contains("not a variable"));
        assert!(bad("[ultra_switches]\nlower = \"1\"").contains("not a variable"));
        assert!(bad("[places]\nx = { rva = 1, len = 2 }").contains("both len and digest"));
        assert!(bad("[unknown]\n").contains("unknown"));
        assert!(Pack::parse("[pack]\nformat = 2\nlabel = \"\"\nbuilds = []", Path::new("t")).unwrap_err().to_string().contains("format 2"));
    }

    #[test]
    fn places_one_or_many() {
        let p = pack("[places]\na = { rva = 0x10 }\nb = [{ rva = 1 }, { rva = 2, len = 3, digest = \"00000000000000ff\" }]").unwrap();
        assert_eq!(p.place("a").unwrap().rva, 0x10);
        assert_eq!(p.places("b").len(), 2);
        assert_eq!(p.places("b")[1].window().unwrap().digest, Digest::Short(0xff));
        assert!(p.places("b")[0].window().is_none());
    }

    #[test]
    fn shader_rules_by_hash_name_and_stage() {
        let p = pack(
            "[[shader]]\nhashes = [\"0123456789ABCDEF\"]\ntags = [\"leave_out\"]\n\
             [[shader]]\nnames = [\"CS_ExampleThing\"]\nstages = [\"compute\"]\ntags = [\"long_compute\", \"x\"]\n\
             [[shader]]\nnames = [\"Trace\"]\nwith = [\"_BVH\"]\nwithout = [\"Voxels\"]\ntags = [\"probe\"]\n\
             [[shader]]\nnames = [\"ExampleOne_####_\"]\ntags = [\"variant\"]",
        )
        .unwrap();
        assert!(p.shader_tagged("compute", "", b"..ExampleOne_a0F9_..", "variant"));
        assert!(!p.shader_tagged("compute", "", b"..ExampleOne_Wxyz_..", "variant"));
        assert!(p.shader_tagged("pixel", "0123456789abcdef", b"", "leave_out"));
        assert!(!p.shader_tagged("pixel", "0123456789abcdee", b"", "leave_out"));
        assert!(p.shader_tagged("compute", "ffffffffffffffff", b"..CS_ExampleThing..", "long_compute"));
        assert!(!p.shader_tagged("pixel", "ffffffffffffffff", b"..CS_ExampleThing..", "long_compute"));
        assert_eq!(p.hashes_tagged("leave_out").collect::<Vec<_>>(), ["0123456789abcdef"]);
        assert!(p.has_tag("x") && !p.has_tag("y"));
        assert!(p.shader_tagged("compute", "", b"Trace_BVH", "probe"));
        assert!(!p.shader_tagged("compute", "", b"Trace", "probe"));
        assert!(!p.shader_tagged("compute", "", b"Trace_BVH_Voxels", "probe"));
    }

    #[test]
    fn conditions_read_switches_and_facts() {
        // A name of this test's own: nothing else sets it.
        // SAFETY: only this test touches this variable.
        unsafe { std::env::set_var("ARDEN_PACK_TEST_COND", "all") };
        let fact = |f: &str| f == "series_x";
        assert!(condition("ARDEN_PACK_TEST_COND", &fact));
        assert!(condition("ARDEN_PACK_TEST_COND=1|all", &fact));
        assert!(!condition("ARDEN_PACK_TEST_COND=1", &fact));
        assert!(!condition("ARDEN_PACK_TEST_UNSET", &fact));
        assert!(condition("!ARDEN_PACK_TEST_UNSET", &fact));
        assert!(condition("series_x", &fact) && !condition("series_s", &fact));
        let p = pack(
            "[[patch]]\nname = \"n\"\nrva = 1\nlen = 2\ndigest = \"0000000000000000\"\nwrite = \"90\"\n\
             when = [\"ARDEN_PACK_TEST_COND\"]\nunless = [\"series_x\"]",
        )
        .unwrap();
        assert!(!p.patches[0].wanted(&fact));
        assert!(p.patches[0].wanted(&|_| false));
    }

    #[test]
    fn switches_keep_what_is_set() {
        // SAFETY: only this test touches these variables.
        unsafe { std::env::set_var("ARDEN_PACK_TEST_KEPT", "mine") };
        let p = pack("[switches]\nARDEN_PACK_TEST_KEPT = \"pack\"\nARDEN_PACK_TEST_PUT = \"pack\"").unwrap();
        // SAFETY: as above.
        let put = unsafe { p.put_switches() };
        assert_eq!(std::env::var("ARDEN_PACK_TEST_KEPT").unwrap(), "mine");
        assert_eq!(std::env::var("ARDEN_PACK_TEST_PUT").unwrap(), "pack");
        assert_eq!(put.iter().filter(|(_, _, p)| *p).count(), 1);
    }

    /// What the cheapest preset sets is its own list, not put in at a start.
    #[test]
    fn ultra_switches_are_read_apart() {
        let p = pack("[ultra_switches]\nARDEN_PACK_TEST_ULTRA = \"6144\"").unwrap();
        assert_eq!(p.ultra_switches.get("ARDEN_PACK_TEST_ULTRA").map(String::as_str), Some("6144"));
        assert!(p.switches.is_empty());
    }

    #[test]
    fn a_folder_gives_the_one_pack_for_the_build() {
        let dir = std::env::temp_dir().join(format!("arden-pack-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let text = |b: &str| format!("[pack]\nformat = 1\nlabel = \"t\"\nbuilds = [\"{b}\"]\n");
        std::fs::write(dir.join("a.toml"), text(BUILD)).unwrap();
        std::fs::write(dir.join("b.toml"), text(&"1".repeat(64))).unwrap();
        std::fs::write(dir.join("broken.toml"), "not a pack").unwrap();
        std::fs::write(dir.join("notes.txt"), "ignored").unwrap();
        let found = find_in(&dir, BUILD).unwrap();
        assert_eq!(found.pack.unwrap().path, dir.join("a.toml"));
        assert_eq!(found.skipped.len(), 1);
        assert!(find_in(&dir, &"2".repeat(64)).unwrap().pack.is_none());
        std::fs::write(dir.join("c.toml"), text(BUILD)).unwrap();
        assert!(matches!(find_in(&dir, BUILD), Err(PackError::Two { .. })));
        assert!(find_in(&dir.join("none"), BUILD).unwrap().pack.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
