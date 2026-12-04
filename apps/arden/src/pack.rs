//! `arden pack`: title packs (`arden-pack`, the parent fork's `TITLEPACK.md`)
//! without running the title.
//!
//! * `check <exe>`: finds the executable's pack as `arden run` does and
//!   checks every window it names against the executable's bytes (its
//!   patches, its places with windows, its heap hooks' sites): a pack that
//!   passes here has nothing refused at load for not matching.
//! * `window <exe> <rva> <len>`: the hashes of a window of an executable, as
//!   a pack writes them, for whoever makes one. Only hashes are printed,
//!   never the title's bytes.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;

#[derive(Subcommand)]
pub enum What {
    /// Check the pack for an executable against it.
    Check { exe: PathBuf },
    /// The BLAKE3-64 and BLAKE3-256 of `len` bytes at `rva` (hex) of an executable.
    Window { exe: PathBuf, rva: String, len: u32 },
}

pub fn run(what: What) -> Result<()> {
    match what {
        What::Check { exe } => check(&exe),
        What::Window { exe, rva, len } => {
            let rva = u32::from_str_radix(rva.trim().trim_start_matches("0x"), 16).context("the rva is hexadecimal")?;
            let (prepared, _) = read(&exe)?;
            let bytes = prepared.at(rva, len as usize).context("the window is not in the file")?;
            println!(
                "+{rva:#x} {len} bytes: digest = \"{:016x}\" (BLAKE3-64), \"{}\" (BLAKE3-256)",
                arden_pack::Digest::short_of(bytes),
                blake3::hash(bytes).to_hex()
            );
            Ok(())
        }
    }
}

fn read(exe: &Path) -> Result<(arden_loader::PreparedImage, String)> {
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = arden_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex().to_string();
    Ok((prepared, hash))
}

fn check(exe: &Path) -> Result<()> {
    let (prepared, hash) = read(exe)?;
    let search = arden_pack::find(&hash)?;
    for skipped in &search.skipped {
        println!("not read: {skipped}");
    }
    let Some(pack) = search.pack else {
        println!("build {hash}: no title pack");
        return Ok(());
    };
    println!("build {hash}: {} ({})", pack.pack.label, pack.path.display());
    let mut bad = Vec::new();
    let mut checked = 0;
    let mut window = |what: String, w: arden_pack::Window| {
        checked += 1;
        if !prepared.at(w.rva, w.len as usize).is_some_and(|b| w.matches(b)) {
            bad.push(format!("{what} (+{:#x}, {} bytes)", w.rva, w.len));
        }
    };
    for p in &pack.patches {
        window(format!("patch {}", p.name), p.window());
    }
    for (name, places) in &pack.places {
        for p in places.all() {
            if let Some(w) = p.window() {
                window(format!("place {name}"), w);
            }
        }
    }
    if let Some(heap) = &pack.heap_hooks {
        let short = |s: &str| arden_pack::heap::short(s).map(arden_pack::Digest::Short);
        // A heap site's window may hold a TLS-array load the loader turns into a call; in
        // the file it is still the title's load, so the file's bytes hash as recorded.
        let rows = heap
            .sites
            .iter()
            .chain(heap.pool.iter().flat_map(|p| p.links.iter().chain(&p.special).chain(p.cases.iter().map(|c| &c.site))));
        for s in rows {
            if let Some(digest) = short(&s.digest) {
                window(format!("heap site {}", s.name), arden_pack::Window { rva: s.at, len: u32::from(s.len), digest });
            }
        }
        if let Some(p) = &heap.pool {
            for (what, at, len, digest) in [("pool copy", p.copy_at, p.copy_len, &p.copy_digest), ("pool table", p.table_at, p.table_len, &p.table_digest)] {
                if let Some(digest) = short(digest) {
                    window(what.to_owned(), arden_pack::Window { rva: at, len: u32::from(len), digest });
                }
            }
        }
    }
    println!(
        "{checked} windows checked, {} differ; {} switches, {} shader rules{}",
        bad.len(),
        pack.switches.len(),
        pack.shaders.len(),
        pack.plugin.as_ref().map_or(String::new(), |p| format!(", plugin {}", p.dll))
    );
    for b in &bad {
        println!("differs: {b}");
    }
    anyhow::ensure!(bad.is_empty(), "the pack does not match this executable at {} windows", bad.len());
    Ok(())
}
