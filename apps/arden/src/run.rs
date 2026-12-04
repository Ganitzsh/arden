use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[path = "output_size.rs"]
mod output_size;


/// The image folder `images` with `suffix` added to its name, made if it is
/// missing: an image patched further goes beside the others.
fn image_folder_with(images: &Path, suffix: &str) -> Result<std::path::PathBuf> {
    let name = images.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let dir = images.with_file_name(format!("{name}-{suffix}"));
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "ARDEN_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// The title's archives as its pack describes them (`[package] archive_extension`,
/// `archive_magic`, `archive_folders`).
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Archives<'a> {
    extension: &'a str,
    magic: &'a [u8],
    folders: &'a [String],
}

#[cfg(windows)]
impl<'a> Archives<'a> {
    fn of(package: &'a arden_pack::Package) -> Option<Archives<'a>> {
        let extension = package.archive_extension.as_deref()?.trim_start_matches('.');
        let magic = package.archive_magic.as_deref().filter(|m| !m.is_empty())?.as_bytes();
        Some(Archives { extension, magic, folders: &package.archive_folders })
    }

    fn is_one(&self, p: &Path) -> bool {
        p.extension().is_some_and(|e| e.eq_ignore_ascii_case(self.extension))
    }

    fn starts_right(&self, p: &Path) -> bool {
        use std::io::Read;
        let mut start = vec![0; self.magic.len()];
        std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut start)).is_ok_and(|()| start == self.magic)
    }
}

/// Pre-flight check of a known build's startup archive (the pack's `startup_archive`):
/// there, readable, and starting as the pack's archives do, else an error that names the file.
/// Ported from upstream a3acc87 (Peter Bonanni).
#[cfg(windows)]
fn check_startup_archive(path: &Path, archives: Option<Archives>) -> Result<()> {
    use std::io::Read;
    let mut magic = vec![0; archives.map_or(1, |a| a.magic.len())];
    std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut magic)).with_context(|| {
        format!(
            "cannot read the startup archive {}: the title stops at its start without it. \
             Check that this file from your package is there and readable",
            path.display()
        )
    })?;
    if let Some(archives) = archives {
        anyhow::ensure!(
            magic == archives.magic,
            "{} is not one of the title's archives (it starts with {magic:02X?}): the title stops at its start with it. \
             Restore it from your package",
            path.display()
        );
    }
    Ok(())
}

/// `ARDEN_ARCHIVE_CHECK=0`: [`check_archives`] is not done.
#[cfg(windows)]
const ARCHIVE_CHECK_ENV: &str = "ARDEN_ARCHIVE_CHECK";

/// The package's archives that do not start as the pack says they all do: every one beside
/// the executable and under the pack's folders. On the title this was made for all of them
/// do (counted by superboynick, upstream), so one that does not is damaged. In a report
/// upstream a resumed download had left a file of the right size with its first
/// 16 MiB zeroed, and the title trapped one to four minutes into the start, at an address
/// that names nothing. Blocks zeroed further in are not seen here.
#[cfg(windows)]
fn damaged_archives(title_dir: &Path, archives: Archives) -> Vec<std::path::PathBuf> {
    let beside = std::fs::read_dir(title_dir).into_iter().flatten().flatten().map(|e| e.path());
    let under = archives
        .folders
        .iter()
        .flat_map(|f| walkdir::WalkDir::new(title_dir.join(f)).into_iter().flatten().map(|e| e.into_path()));
    let mut damaged: Vec<std::path::PathBuf> = beside
        .chain(under)
        .filter(|p| archives.is_one(p) && p.is_file())
        .filter(|p| !archives.starts_right(p))
        .collect();
    damaged.sort();
    damaged
}

/// The archives of `names` not beside the executable, each with the files there whose name
/// begins as its own and ends as its own does: a second copy of a download is saved as
/// `<name> (1).<extension>`, which the title never opens (a report: its stop was the one a
/// missing archive gives, until the files were renamed).
#[cfg(windows)]
fn missing_archives(title_dir: &Path, names: &[&str]) -> Vec<(String, Vec<String>)> {
    let present: Vec<String> = std::fs::read_dir(title_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names
        .iter()
        .filter(|name| !title_dir.join(name).is_file())
        .map(|name| {
            let (stem, extension) = match name.rsplit_once('.') {
                Some((stem, extension)) => (stem.to_ascii_lowercase(), format!(".{}", extension.to_ascii_lowercase())),
                None => (name.to_ascii_lowercase(), String::new()),
            };
            let mut alike: Vec<String> = present
                .iter()
                .filter(|p| {
                    let p = p.to_ascii_lowercase();
                    p.starts_with(&stem) && p.ends_with(&extension)
                })
                .cloned()
                .collect();
            alike.sort();
            ((*name).to_owned(), alike)
        })
        .collect()
}

/// Before a known build runs: its archives are beside the executable by their names
/// ([`missing_archives`]) and start as the pack says ([`damaged_archives`]), else an error
/// that names them, unless `ARDEN_ARCHIVE_CHECK=0`.
#[cfg(windows)]
fn check_archives(title_dir: &Path, names: &[&str], archives: Option<Archives>) -> Result<()> {
    if std::env::var(ARCHIVE_CHECK_ENV).is_ok_and(|v| v.trim() == "0") {
        return Ok(());
    }
    let missing: Vec<String> = missing_archives(title_dir, names)
        .into_iter()
        .map(|(name, alike)| match alike.as_slice() {
            [] => name,
            _ => format!("{name} (there is {}: rename it if it is that archive)", alike.join(", ")),
        })
        .collect();
    anyhow::ensure!(
        missing.is_empty(),
        "{} of the game's archives are not beside {}: {}. The title stops without them. Put the \
         package's archives in the folder of the title's executable (`--set {ARCHIVE_CHECK_ENV}=0` \
         starts anyway)",
        missing.len(),
        title_dir.display(),
        missing.join("; ")
    );
    let damaged = archives.map(|a| damaged_archives(title_dir, a)).unwrap_or_default();
    let names: Vec<String> =
        damaged.iter().map(|p| p.strip_prefix(title_dir).unwrap_or(p).display().to_string()).collect();
    anyhow::ensure!(
        names.is_empty(),
        "{} of the game's archives do not start as its archives do, so they are damaged (often blocks \
         zeroed by an interrupted or resumed download): {}. The title stops on them later, at an \
         address that names nothing. Restore them from your package (`--set {ARCHIVE_CHECK_ENV}=0` \
         starts anyway)",
        names.len(),
        names.join(", ")
    );
    Ok(())
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

/// The title pack for the build of `hash` (`arden_pack::find`: the file
/// `ARDEN_PACK` names, none with `ARDEN_PACK=0`, else the one of
/// `<arden home>\packs` for this build), made the run's pack, with its
/// switches put in where they are unset. None: the build runs as any
/// unknown build does.
#[cfg(windows)]
fn title_pack(hash: &str) -> Result<Option<&'static arden_pack::Pack>> {
    let search = arden_pack::find(hash)?;
    for skipped in &search.skipped {
        println!("title pack     not read: {skipped}");
    }
    let pack = arden_pack::install(search.pack);
    match pack {
        Some(pack) => {
            println!("title pack     {} ({})", pack.pack.label, pack.path.display());
            // `arden play` starts with settings of its own (`ARDEN_PACK_SWITCHES=0`).
            if std::env::var("ARDEN_PACK_SWITCHES").is_ok_and(|v| v.trim() == "0") {
                if !pack.switches.is_empty() {
                    println!("title pack     its {} switches left to the launcher (ARDEN_PACK_SWITCHES=0)", pack.switches.len());
                }
                return Ok(Some(pack));
            }
            // SAFETY: the start, before any thread of the layer's or the title's.
            for (name, value, put) in unsafe { pack.put_switches() } {
                if put {
                    println!("title pack     {name}={value}");
                } else {
                    println!("title pack     {name} kept as set (the pack says {value})");
                }
            }
        }
        None if search.off => println!("title pack     none (ARDEN_PACK=0)"),
        None => {
            // Said in plain words, on the console and in the log: a title that has a pack runs
            // without it otherwise, and nothing else at the start tells (an ARDEN_PACK set in the
            // surroundings of `arden play`, cleared by it, was found that way on 2026-12-04).
            let dir = arden_pack::packs_dir().map_or("<no folder>".into(), |d| d.display().to_string());
            println!("title pack     none for this build in {dir}");
            println!(
                "               The title runs with the layer's defaults only: no title pack's fixes, patches or settings."
            );
            println!("               If this build has a pack, put it in that folder or name its file with ARDEN_PACK.");
            arden_pack::log_none(&dir);
        }
    }
    Ok(pack)
}

#[cfg(any(windows, test))]
const SKIP_FILE_CHECK_ENV: &str = "ARDEN_SKIP_FILE_CHECK";

/// The title pack's required files (`[[package.required]]`) in the
/// package folder `dir`. One that is not there stops the run before the
/// title does, naming it, unless `skip` is `1` or nothing is executed. The
/// title would stop later, with nothing saying why. One of another size is
/// only told: there may be packagings that run with it.
#[cfg(any(windows, test))]
fn check_package_files(
    build: &arden_pack::Pack,
    dir: &Path,
    execute: bool,
    skip: Option<&str>,
) -> Result<()> {
    let check = arden_pack::package::check_package(build, dir);
    let shown = |path: &str| {
        path.split('/')
            .fold(dir.to_path_buf(), |p, part| p.join(part))
            .display()
            .to_string()
    };
    for (file, size) in &check.other_size {
        println!(
            "package files  {} is {size} bytes, not {} as in a copy that runs: if the title stops while loading, check this file",
            shown(&file.path),
            file.size
        );
    }
    if check.missing.is_empty() {
        return Ok(());
    }
    let list: Vec<String> = check
        .missing
        .iter()
        .map(|f| format!("{} is not there: without it {}", shown(&f.path), f.without))
        .collect();
    let message = format!(
        "the game's files are incomplete, or from another packaging than this executable: {}. \
         Verify the game's files, or copy them again",
        list.join("; ")
    );
    println!("missing files  {message}");
    if execute && skip != Some("1") {
        anyhow::bail!("{message} ({SKIP_FILE_CHECK_ENV}=1 runs it anyway)");
    }
    Ok(())
}

/// The executable a run was pointed at: the file itself, or, given a folder, the one
/// executable in it (of several, the one whose name begins with `game`).
/// What to tell when the executable is not a build a title pack knows, so
/// that no pack can make the output size asked: often it is such a build,
/// changed in place by another tool (an FPS unlock changed 6 bytes and kept
/// the stock file as `.exe.bak`, in a report to the public repository). A file
/// beside it whose name begins as the executable's, of the same size, that
/// hashes to a build a pack knows is named.
fn changed_copy(exe: &Path) -> String {
    let known = arden_pack::known_builds();
    let len = std::fs::metadata(exe).map_or(0, |m| m.len());
    let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase();
    let stock = exe
        .parent()
        .and_then(|dir| std::fs::read_dir(dir).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| {
            p.as_path() != exe
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().starts_with(&stem))
                && std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == len)
        })
        .find(|p| std::fs::read(p).is_ok_and(|bytes| known.iter().any(|b| b.as_str() == blake3::hash(&bytes).to_hex().as_str())));
    match stock {
        Some(stock) => format!(
            "{} is not a build a title pack knows: it was changed in place (for example by an FPS patch). The unchanged one is {}: copy it back over the changed one. {WITHOUT_THE_1440P_PATCH} (For more than 30 fps, F1's FRAME RATE CAP needs no patch.)",
            exe.display(),
            stock.display()
        ),
        None => format!(
            "{} is not a build a title pack knows (another build, or changed in place, for example by an FPS patch): restore it. {WITHOUT_THE_1440P_PATCH}",
            exe.display()
        ),
    }
}

/// What starts with an executable no title pack knows ([`changed_copy`]): its pack is what the
/// Series X picture of its own size (`1440`, `1080to1440`) needs, with DLSS on or off, so "DLSS
/// off", as this said before, did not help.
const WITHOUT_THE_1440P_PATCH: &str = "The picture of its own size needs that file, with DLSS on or off. Without it, \
     set SERIES X PICTURE to 3840X2160 (`ARDEN_MENU_RES=4k` in arden-settings.txt) or CONSOLE to SERIES S: \
     those start with this file, though DLSS may then leave the game's own upscaling in place.";

/// A size in MB the player asked for in `name` (1 to 24,576); the pack's
/// plugin refuses one that is not bigger than the title's own.
fn mb_asked(name: &str) -> Option<u64> {
    let mb: u64 = std::env::var(name).ok()?.trim().parse().ok()?;
    (1..=24 * 1024).contains(&mb).then_some(mb)
}

/// Asks the title pack's plugin for `ask` on the image before it is mapped
/// (`arden_pack::prepare`).
fn ask_pack(
    pack: Option<&'static arden_pack::Pack>,
    prepared: &mut arden_loader::PreparedImage,
    ask: &arden_pack::prepare::Ask,
) -> Result<arden_pack::prepare::Answer> {
    let pack = pack.context("no title pack knows this build")?;
    let build = *prepared.original_hash.as_bytes();
    let mut lent = output_size::Lent(prepared);
    // SAFETY: the image is not mapped yet; nothing runs its code.
    match unsafe { arden_pack::prepare::prepare(pack, &mut lent, build, ask) } {
        None => anyhow::bail!("the title pack does not offer it"),
        Some(answer) => answer.map_err(|why| anyhow::anyhow!(why)),
    }
}

fn title_executable(given: &Path) -> Result<std::path::PathBuf> {
    if !given.is_dir() {
        anyhow::ensure!(given.exists(), "{} does not exist: give the title's executable, or the folder it is in", given.display());
        return Ok(given.to_path_buf());
    }
    let mut exes: Vec<std::path::PathBuf> = std::fs::read_dir(given)
        .with_context(|| format!("listing {}", given.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")))
        .collect();
    exes.sort();
    // Among several, the one a title pack names (`[pack] executable`).
    let named = arden_pack::executables();
    let game = |p: &std::path::PathBuf| {
        p.file_name().is_some_and(|n| named.iter().any(|e| n.to_string_lossy().eq_ignore_ascii_case(e)))
    };
    if exes.len() > 1 && exes.iter().filter(|p| game(p)).count() == 1 {
        exes.retain(game);
    }
    match exes.as_slice() {
        [one] => Ok(one.clone()),
        [] => anyhow::bail!(
            "{} is a folder with no executable in it: give the title's executable, or the folder it is in",
            given.display()
        ),
        _ => anyhow::bail!("{} is a folder with {} executables in it: give the title's own", given.display(), exes.len()),
    }
}

/// The scene scale to patch the title's FidelityFX path in at
/// (the title pack's `Op::Upscaler`), if at all, and what to say of a
/// change to what was asked.
///
/// `wanted`: something needs that path (DLSS, either frame generation, or
/// `ARDEN_FSR_PATH=1`). With DLSS taking the upscalings
/// (`dlss_available`) any scale goes. Without it the title's own FidelityFX
/// upscales, and its shipping FSR4 carries the Series S tables only (1280x720
/// or 1920x1080 in, 1920x1080 out): at another size its context is not made
/// and the title, which does not look, divides by zero at its first upscaling
/// (0xc0000094). So without DLSS the path is left out on Series X (a 1440p or
/// 4K output), and on Series S (a 1920x1080 output) the scene is at 1280x720
/// unless it is the output's own size.
#[cfg(windows)]
fn upscaler_mode(
    wanted: bool,
    dlss_available: bool,
    series_s: bool,
    asked: arden_hle::streamline::Mode,
) -> (Option<arden_hle::streamline::Mode>, Option<&'static str>) {
    use arden_hle::streamline::Mode;
    match (wanted, dlss_available, series_s) {
        (false, _, _) => (None, None),
        (true, true, _) => (Some(asked), None),
        (true, false, false) => (
            None,
            Some(
                "the title's FidelityFX path is left out: without DLSS the title's own FidelityFX upscales, which takes the Series S sizes only (1920x1080 out), and at this output the title stops at its first upscaling; frame generation and ARDEN_FSR_PATH need DLSS on Series X",
            ),
        ),
        (true, false, true) if matches!(asked, Mode::Dlaa | Mode::Quality) => (Some(asked), None),
        (true, false, true) => (
            Some(Mode::Quality),
            Some(
                "scene at 1280x720 (quality): without DLSS the title's own FidelityFX upscales, which takes 1280x720 or 1920x1080 in only",
            ),
        ),
    }
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use arden_hle::{HleResolver, HostPolicy};
    use arden_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
        // RAY TRACING on the card's cores where it has them, for both launchers.
        crate::play::prefer_hardware_rt_env();
    }
    // A title that relaunched itself: the old process must be gone first.
    arden_hle::modules::lifecycle::wait_for_previous();
    // A folder in place of the executable: the title's executable in it (reading a folder
    // as a file fails with "Access is denied", which says nothing of the mistake).
    let found = title_executable(exe)?;
    let exe = found.as_path();
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    // The title pack for this build (`arden-pack`), chosen before anything reads a
    // switch: its switches are defaults the rest of the start reads.
    let pack = title_pack(&blake3::hash(&original).to_hex())?;
    let cfg = arden_core::Config::load()?;
    if let Some(dir) = cfg.prepare_page_files()? {
        arden_hle::modules::xmem::use_page_files(dir);
    }
    if std::env::var("ARDEN_CARD_CPU_FILE").as_deref() == Ok("1") {
        // cache_subdir enforces the asset policy; the absolute path survives
        // a title changing its process working directory after startup.
        let folder = cfg.cache_subdir("cpu-mirrors")?.canonicalize()?;
        arden_hle::cpu_mirror_files(folder)?;
    }
    // DLSS and frame generation (`ARDEN_DLSS`, `ARDEN_FRAMEGEN`): Streamline
    // is loaded before anything of the title or the host GPU, and fails soft;
    // only if it offers one of them does the title render through its
    // FidelityFX path, which DLSS takes over (the title pack's `Op::Upscaler`).
    let mut asked = arden_hle::streamline::Asked::from_env().map_err(anyhow::Error::msg)?;
    asked.series_s = matches!(console, Console::SeriesS);
    // No DLAA on Series S (`Mode::on_console`): the scene stays the title's own 1280x720,
    // also when frame generation alone would keep it at the picture's size.
    if asked.fit_console() {
        println!("upscaling      no DLAA on Series S: its 1920x1080 scene stops the game at the start; the game's 1280x720 (quality) instead");
    }
    // A full-size scene fits only where it is no larger than the title's own:
    // Series X with the 1440p output (below), not its 2160p one nor Series S.
    let output_1440p = ["ARDEN_RENDER_1080P", "ARDEN_NATIVE_1440P"].iter().any(|v| std::env::var(v).as_deref() == Ok("1"));
    let full_size_fits = matches!(console, Console::SeriesX) && output_1440p;
    let mode = asked.mode.for_scene(full_size_fits);
    if mode != asked.mode {
        println!(
            "upscaling      {} needs a scene the size of the output, which the title has no room for here (only Series X with the 1440p output): {} instead",
            asked.mode.name(),
            mode.name()
        );
        asked.mode = mode;
    }
    let available = arden_hle::streamline::init(&asked);
    let pc_fsr = execute
        && !available.dlss
        && std::env::var("ARDEN_PC_FSR").as_deref() == Ok("1")
        && arden_hle::modules::fidelityfx::init_pc(&asked.fidelityfx_dir);
    let pc_fg4 = pc_fsr && asked.fsr_framegen
        && arden_hle::streamline::enable_host_fsr4(&asked.fidelityfx_dir);
    // `ARDEN_FSR_PATH=1`: the title's FidelityFX path at ARDEN_DLSS_MODE's
    // scale with its own FidelityFX upscaling (no Streamline): DLSS's
    // comparison (Series S only: see `upscaler_mode`).
    let fsr_path = std::env::var_os("ARDEN_FSR_PATH").is_some_and(|v| v == "1");
    // (FSR 3 frame generation reads the upscaling's inputs as DLSS Frame
    // Generation does: the title renders through its FidelityFX path too.)
    // Series S keeps its established title dimensions. Series X uses the
    // existing startup scale patch only when the host upscaler passed preflight.
    let pc_mode = pc_fsr && matches!(console, Console::SeriesX);
    let (upscaler, changed) = upscaler_mode(
        available.dlss || available.framegen || available.fsr_framegen || pc_mode || fsr_path,
        // The PC upscaler takes the title's upscalings as DLSS does, so the
        // Series X "no DLSS" refusal is not for it. Passing `available.dlss`
        // alone, as the combine did, left the title's FidelityFX path out
        // and no PC upscaler was ever made (ARDEN_PC_FSR=1 run, 2026-11-29:
        // "upscaler available", then no context created). As AwkGrep256's c2717306 had it.
        available.dlss || pc_mode,
        asked.series_s,
        asked.mode,
    );
    if pc_fsr {
        println!("upscaling      PC FidelityFX; experimental FSR 4 frame generation {}", if pc_fg4 { "requested" } else { "off" });
    }
    if let Some(why) = changed {
        println!("upscaling      {why}");
    }
    // What this card does for frame generation (also on the picture for the first seconds).
    for (i, line) in arden_hle::streamline::notice_at_start().iter().enumerate() {
        println!("{}{line}", if i == 0 { "frame gen      " } else { "               " });
    }
    // Without a playback device the title freezes at the story's loading screen.
    if arden_hle::modules::audio::output::has_playback_device() == Some(false) {
        use arden_hle::modules::audio::output::NO_OUTPUT_NOTICE;
        for (i, line) in NO_OUTPUT_NOTICE.iter().enumerate() {
            println!("{}{line}", if i == 0 { "audio          " } else { "               " });
        }
        arden_hle::start_notice::add(&NO_OUTPUT_NOTICE);
    }
    if let Some(mode) = upscaler.filter(|_| fsr_path && !asked.any()) {
        println!("upscaling      the title's own FidelityFX at the {} scale (ARDEN_FSR_PATH=1)", mode.name());
    }
    if asked.any() {
        println!(
            "upscaling      DLSS {}, frame generation {}{}",
            if available.dlss { "on" } else if asked.dlss { "asked, not available" } else { "off" },
            if available.framegen { "on" } else if asked.framegen { "asked, not available" } else { "off" },
            upscaler.map(|m| format!(", scene at the {} scale ({})", m.name(), m.scale())).unwrap_or_default()
        );
    }
    let mut prepared = arden_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = pack;
    match build {
        Some(build) => {
            println!("build          {} ({hash})", build.pack.label);
            // The archive the title opens first: without it, or with another file in its
            // place, the title stops in its package mounts at a breakpoint of its own
            // before any window, which names nothing (two reports upstream).
            if execute {
                let title_dir = exe.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
                // Every archive of the package first, by name (a look-alike named) and by its
                // start (`missing_archives`, `damaged_archives`), then upstream's check.
                let archives: Vec<&str> = build.package.archives.iter().map(String::as_str).collect();
                let format = Archives::of(&build.package);
                check_archives(title_dir, &archives, format)?;
                if let Some(startup) = &build.package.startup_archive {
                    check_startup_archive(&title_dir.join(startup), format)?;
                }
            }
        }
        None => println!("build          unknown ({hash})"),
    }
    if let Some(build) = build {
        let skip = std::env::var(SKIP_FILE_CHECK_ENV).ok();
        check_package_files(build, exe.parent().unwrap_or(Path::new(".")), execute, skip.as_deref())?;
    }
    // (Not with the title's FidelityFX path asked for: DLSS, frame
    // generation and `ARDEN_FSR_PATH` take the title's FidelityFX
    // upscaler, which the known build's patches turn off.)
    apply_title_patches(&mut prepared, build, upscaler.is_none(), console)?;

    // What the player asked of the title that its pack's plugin makes, by
    // writing into the image before it is mapped (`arden_pack::prepare`):
    // each patched image goes to a folder of its own, beside the stock one.
    use arden_pack::prepare::{Ask, Op};
    let upscaler_ask = |mode: arden_hle::streamline::Mode| Ask {
        op: Op::Upscaler as u32,
        upscaler_mode: u32::from(mode.ffx_mode()),
        upscaler_quality: u32::from(mode == arden_hle::streamline::Mode::Quality),
        scale: mode.scale(),
        ..Ask::default()
    };
    // An output of its own size instead of the console's (`output_size`).
    let render_1080p = std::env::var("ARDEN_RENDER_1080P").as_deref() == Ok("1");
    let native_1440p = render_1080p || std::env::var("ARDEN_NATIVE_1440P").as_deref() == Ok("1");
    let (ow, oh) = (output_size::width(), output_size::height());
    let images = if native_1440p {
        anyhow::ensure!(matches!(console, Console::SeriesX), "an output of its own size needs the Series X profile");
        if upscaler.is_some() && render_1080p {
            println!("display        ARDEN_RENDER_1080P is left out: ARDEN_DLSS_MODE sets the scene's size");
        }
        let output = Ask { op: Op::Output as u32, width: ow, height: oh, render_1080p: u32::from(render_1080p && upscaler.is_none()), ..Ask::default() };
        let scene = ask_pack(build, &mut prepared, &output).map_err(|e| if build.is_some() { e } else { e.context(changed_copy(exe)) })?;
        let (w, h) = (scene.width, scene.height);
        // The display mode reported to the title stays the console's
        // (`dxgi::display_size`): the output's size is the title's own
        // settings', as the pack's plugin wrote them.
        // SAFETY: nothing else runs yet; the title reads this later.
        unsafe {
            std::env::set_var("ARDEN_NATIVE_1440P", "1");
        }
        match upscaler.map(|mode| (mode, ask_pack(build, &mut prepared, &upscaler_ask(mode)))) {
            Some((mode, Ok(_))) => {
                let [rw, rh] = mode.render_size([ow, oh]);
                println!("display        {ow}x{oh} SDR, scene {rw}x{rh} through the title's FidelityFX path ({})", mode.name());
                cfg.cache_subdir(&format!("images/native-{ow}x{oh}-upscaler-{}-sdr", mode.name()))?
            }
            other => {
                if let Some((_, Err(e))) = other {
                    println!("upscaling      the title's FidelityFX path was not patched in: {e:#}");
                }
                println!("display        {ow}x{oh} SDR, scene {w}x{h}");
                cfg.cache_subdir(&format!("images/{}-{ow}x{oh}-sdr", if render_1080p { "1080p-to" } else { "native" }))?
            }
        }
    } else if let Some(mode) = upscaler {
        match ask_pack(build, &mut prepared, &upscaler_ask(mode)) {
            Ok(_) => {
                println!("display        the title's output, scene at {} of it through its FidelityFX path ({})", mode.scale(), mode.name());
                cfg.cache_subdir(&format!("images/upscaler-{}", mode.name()))?
            }
            Err(e) => {
                println!("upscaling      the title's FidelityFX path was not patched in: {e:#}");
                cfg.cache_subdir("images")?
            }
        }
    } else if std::env::var("ARDEN_RENDERER_TEMPORAL").as_deref() == Ok("1") {
        match ask_pack(build, &mut prepared, &Ask { op: Op::Temporal as u32, ..Ask::default() }) {
            Ok(_) => {
                println!("display        the title's own temporal pass, not its FidelityFX path (ARDEN_RENDERER_TEMPORAL=1)");
                cfg.cache_subdir("images/renderer-temporal")?
            }
            Err(e) => {
                println!("display        the renderer was not patched: {e:#}");
                cfg.cache_subdir("images")?
            }
        }
    } else if std::env::var("ARDEN_NATIVE_4K").as_deref() == Ok("1") && matches!(console, Console::SeriesX) {
        // The scene at the output's size with no upscaler at all: the stock
        // path, its temporal pass at scale 1. With DLSS on,
        // `ARDEN_DLSS_MODE=dlaa` above is the full-size scene.
        match ask_pack(build, &mut prepared, &Ask { op: Op::NativeScene as u32, ..Ask::default() }) {
            Ok(_) => {
                println!("display        the title's output, scene at its full size through the title's own temporal pass (no upscaler)");
                cfg.cache_subdir("images/native-scene")?
            }
            Err(e) => {
                println!("display        the full-size scene was not patched in: {e:#}");
                cfg.cache_subdir("images")?
            }
        }
    } else {
        cfg.cache_subdir("images")?
    };
    // Room for a full-size scene on Series X: the title's render-target heap
    // and its scene pool made bigger, each in a folder of its own beside the
    // others.
    let series_x = matches!(console, Console::SeriesX);
    let images = match mb_asked("ARDEN_RT_HEAP_MB").filter(|_| series_x) {
        Some(mb) => match ask_pack(build, &mut prepared, &Ask { op: Op::RtHeap as u32, amount: mb << 20, ..Ask::default() }) {
            Ok(a) => {
                println!("memory         render-target heap {mb} MB (stock {} MB)", a.stock_mb);
                image_folder_with(&images, &format!("rtheap{mb}"))?
            }
            Err(e) => {
                println!("memory         the render-target heap was not made bigger: {e:#}");
                images
            }
        },
        None => images,
    };
    let images = match mb_asked("ARDEN_SCENE_POOL_MB").filter(|_| series_x) {
        Some(mb) => match ask_pack(build, &mut prepared, &Ask { op: Op::ScenePool as u32, amount: mb * 16, ..Ask::default() }) {
            Ok(a) => {
                println!("memory         scene pool {mb} MB (stock {} MB), its array of units in a new section at +{:#x}", a.stock_mb, a.value);
                image_folder_with(&images, &format!("scenepool{mb}"))?
            }
            Err(e) => {
                println!("memory         the scene pool was not made bigger: {e:#}");
                images
            }
        },
        None => images,
    };
    arden_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = arden_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    let prepared_hash = prepared.original_hash;
    drop(prepared);
    drop(original);
    arden_hle::runtime::set_main_image(image.base());
    arden_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = arden_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    arden_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    arden_hle::modules::files::mount_at('T', &temp);
    // The F1 menu's save sharing, and an import it staged put in place before the title runs.
    if let Some(data) = storage.parent()
        && let Some(line) = arden_hle::save_share::start(data, title_dir)
    {
        println!("saves          {line}");
    }
    arden_hle::runtime::set_title(arden_hle::runtime::Title { storage, ..title });
    arden_hle::console::set(match console {
        Console::SeriesX => arden_hle::console::Console::SeriesX,
        Console::SeriesS => arden_hle::console::Console::SeriesS,
    });
    println!("console        {}", arden_hle::console::current().name());
    let dlls = arden_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        arden_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor Arden provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (during its system init) with nothing saying
        // why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper when
    // ARDEN_SKIP_BINK asks for it (bound as before otherwise); beneath
    // the FidelityFX interposer, which only looks at its own DLL.
    let with_dlls = arden_hle::modules::bink::SkipMovies { inner: &with_dlls };
    // The builder's two methods get wrappers when compacted sizes are
    // answered; every other import binds as before.
    #[cfg(windows)]
    let with_dlls = BuilderWatch(&with_dlls);
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    // The title's FidelityFX calls go through ours when DLSS or frame
    // generation is on (bound as before otherwise).
    let interposed = arden_hle::modules::fidelityfx::Interpose { inner: &with_dlls };
    show(&exe_name, image.bind_imports(&interposed, policy)?);
    // A title's prompts are its pack plugin's to redraw (keyboard keys in place of the
    // gamepad's pictures): it asks the layer's input whether to
    // (`title_input::Input::stock_key_prompts`) and which key each control is.
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { arden_loader::write_sites::apply_asked(&image_name, image.base(), size) };
    }
    // Descriptor heap hooks (ARDEN_HEAP_HOOKS=1): every store of the title's
    // into its view heap goes through our view of its pages and notes its
    // slots, so a round of the heaps' records reads those slots and no others
    // (`arden-gpu`'s `heap_hooks`). All of them or none: a site whose bytes
    // differ leaves the title as it is, and says which.
    #[cfg(windows)]
    if execute && arden_hle::heap_hooks::on() {
        use arden_loader::heap_sites::{apply, sites};
        let size = image.info().size_of_image as usize;
        let sites = sites(build);
        // SAFETY: the image stays mapped, nothing of it has run yet, and the
        // cells and the call are statics of `arden-gpu`.
        if sites.is_empty() {
            let why = "no title pack sites for this executable";
            println!("heap hooks: off: {why}");
            arden_hle::heap_hooks::refused(why);
        } else {
        match unsafe { apply(image.base(), size, arden_hle::heap_hooks::cells_address(), arden_hle::heap_hooks::resolve_address(), &sites) } {
            Ok((hooked, mirror)) => {
                println!("heap hooks: {} places of the title's stores into its view heap hooked", hooked.len());
                arden_hle::heap_hooks::hooked(image.base(), size, hooked.iter().map(|h| (h.span, h.stub, h.len)).collect(), mirror);
                // The trace of the writers no hook took, beside the crash log.
                arden_hle::heap_hooks::trace_to(temp.with_file_name("heap-writers.tsv"));
            }
            Err(why) => {
                println!("heap hooks: off for this executable: {why}");
                arden_hle::heap_hooks::refused(&why);
            }
        }
        }
    }
    // The frame rate. ARDEN_FRAME_INTERVAL_MS, or else
    // ARDEN_FRAME_INTERVAL_US (the launcher's no-cap default of 1000):
    // our frame clock ticks at that interval (arden-gpu), and the title
    // is given the matching rate in place of its setting's 30
    // (ARDEN_TITLE_FPS overrides it; `off` leaves the title alone).
    // The US switch used to move only our clock. The title then kept its
    // 30, and a frame that ran past 33.3 ms waited for the next tick of
    // that clock: the present locked at 66.7 ms while the frame was ~30 ms
    // of work.
    #[cfg(windows)]
    if execute {
        use arden_loader::frame_rate::{
            Patched, apply, asked_interval_ms, asked_interval_us, sites, title_interval_us, title_rate,
        };
        let coupled = asked_interval_ms();
        let clock = coupled
            .map(|ms| (ms, "ARDEN_FRAME_INTERVAL_MS"))
            .or_else(|| asked_interval_us().map(|us| (us as f64 / 1000.0, "ARDEN_FRAME_INTERVAL_US")));
        if let Some((ms, from)) = clock {
            let asked = std::env::var("ARDEN_TITLE_FPS").ok();
            if let Some(rate) = title_rate(ms, asked.as_deref()) {
                let size = image.info().size_of_image as usize;
                // SAFETY: the image stays mapped and nothing of it has run yet.
                let sites = sites(build);
                let done = unsafe { apply(image.base(), size, rate, &sites) };
                if sites.is_empty() {
                    println!("frame rate: our clock {ms} ms ({from}); the title's own rate left as it is (no title pack places for it)");
                } else if done.iter().all(|&status| status == Patched::Done) {
                    println!("frame rate: our clock {ms} ms ({from}); the title's rate {rate} ({} reads patched; it asks for {} us at 60 Hz)", done.len(), title_interval_us(rate, false));
                } else {
                    if coupled.is_some() {
                        arden_hle::decline_coupled_interval();
                    }
                    eprintln!("frame rate: could not patch all title-rate sites for {from}={ms} ms");
                }
            } else if asked.as_deref().is_some_and(|spec| spec.trim() == "off") {
                println!("frame rate: our clock {ms} ms ({from}); the title's own rate left as it is");
            } else {
                if coupled.is_some() {
                    arden_hle::decline_coupled_interval();
                }
                eprintln!("frame rate: invalid ARDEN_TITLE_FPS with {from}={ms} ms");
            }
        }
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    arden_loader::report_crashes();
    arden_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    arden_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    #[cfg(all(windows, feature = "sampler"))]
    sampler(&cfg);
    // In every build, so a release run can be timed on the game clock.
    timers(image.base(), image.info().size_of_image as usize, build);
    // The capture is diagnostics only: a run set up for it on a plain build
    // would otherwise save no picture and say nothing.
    #[cfg(not(feature = "diagnostics"))]
    if std::env::var_os("ARDEN_CAPTURE").is_some() {
        eprintln!("Arden: ARDEN_CAPTURE is set, but this build has no diagnostics feature: nothing is captured");
    }
    quiet_title_watchdog(image.base(), image.info().size_of_image as usize, build);
    // The title pack's plugin, last before the title runs (`arden_pack::plugin`).
    if let Some(pack) = build {
        let size = image.info().size_of_image as usize;
        pack_hooks::at(image.base(), size, pack);
        let mut title_input = arden_hle::title_input::TitleInput {
            size: size_of::<arden_hle::title_input::TitleInput>() as u32,
            ..Default::default()
        };
        let input = &arden_hle::title_input::INPUT as *const _ as *const std::ffi::c_void;
        let filled = &mut title_input as *mut _ as *mut std::ffi::c_void;
        // SAFETY: the image is mapped and bound, the layer's own changes are in, and no
        // title thread runs yet; this is the one call. `INPUT` is static; `title_input`
        // outlives the call.
        let ran = unsafe {
            arden_pack::plugin::run(pack, image.base(), size, *prepared_hash.as_bytes(), &pack_hooks::HOOKS, input, filled)
        };
        match ran {
            None => {}
            Some(Ok(0)) => println!("title pack     plugin {} ready", pack.plugin.as_ref().map_or("", |p| p.dll.as_str())),
            Some(Ok(code)) => println!("title pack     plugin answered {code}: the run goes on without what it would do"),
            Some(Err(why)) => println!("title pack     plugin not run: {why}"),
        }
        arden_hle::title_input::set(title_input);
    }
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    arden_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // The screen stays on while the title runs: the pad's input reaches the
    // title through GameInput's synthetic pad, which the system's own activity
    // timer never counts, so the power plan's display timeout would turn the
    // picture off with the pad still in hand (`ARDEN_KEEP_AWAKE=0`: leave it
    // to the power plan). Held until the title's main thread ends.
    let _awake = if arden_hle::awake::asked() {
        match arden_hle::awake::hold() {
            Some(held) => {
                println!("display        the screen stays on while the title runs");
                Some(held)
            }
            None => {
                println!("display        the screen could not be held on: the power plan's timeouts apply");
                None
            }
        }
    } else {
        println!("display        the power plan's own screen timeout (ARDEN_KEEP_AWAKE=0)");
        None
    };
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    #[cfg(windows)]
    arden_hle::heap_hooks::write_trace();
    Ok(())
}

/// `ARDEN_PROFILE=1`: the sampling profiler, its files beside the log
/// (`arden play` names one), else in `<cache>/logs`. In diagnostics builds,
/// and alone in a release build with the `sampler` feature, so that what is
/// profiled is the build that is played (a diagnostics build's own work
/// lengthens the very stages it would measure).
#[cfg(all(windows, feature = "sampler"))]
fn sampler(cfg: &arden_core::Config) {
    arden_loader::sample_on_request(|| {
        let beside_log = std::env::var_os("ARDEN_LOG_FILE")
            .filter(|p| !p.is_empty())
            .and_then(|p| Some(std::path::PathBuf::from(p).parent()?.to_path_buf()))
            .filter(|dir| !dir.as_os_str().is_empty());
        beside_log.or_else(|| cfg.cache_subdir("logs").ok())
    });
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &arden_loader::LoadedImage, cfg: &arden_core::Config) {
    arden_loader::dump_stacks_on_schedule();
    arden_loader::profile_on_schedule(arden_hle::frame_phase);
    arden_loader::watch_stalls(arden_hle::frames_begun, arden_hle::stall_note);
    arden_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `ARDEN_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("ARDEN_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    arden_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `ARDEN_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("ARDEN_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva.checked_add(4).is_some_and(|end| end <= size))
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("Arden: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `ARDEN_TIMER_LOG=1` logs the title's timers once a
/// second (`arden_loader::frame_rate`; the title pack's places
/// `frame_rate.timers`, `frame_rate.frame_us`, `frame_rate.limiter_on`): its frame time and limiter flag,
/// and each timer's two times, step in seconds and in milliseconds. Whether
/// game time keeps to the wall clock at any frame rate is read from these.
#[cfg(windows)]
fn timers(base: usize, size: usize, pack: Option<&arden_pack::Pack>) {
    if std::env::var("ARDEN_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    let Some(pack) = pack else { return };
    let rva = |name: &str| pack.place(name).map(|p| p.rva as usize);
    let (Some(frame_us), Some(limiter_on)) = (rva("frame_rate.frame_us"), rva("frame_rate.limiter_on")) else {
        return;
    };
    let timers: Vec<usize> = pack.places("frame_rate.timers").iter().map(|p| p.rva as usize).collect();
    if timers.iter().chain([&frame_us, &limiter_on]).any(|&rva| rva + 0x14 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), title data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = timers
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!("{} {} {step:.4} {}", u32_at(t), u32_at(t + 4), u32_at(t + 0x10))
                })
                .collect();
            eprintln!(
                "Arden: the title's timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(frame_us),
                u32_at(limiter_on) & 0xff,
                arden_hle::frames_begun(),
                timers.join(" | ")
            );
        }
    });
}

/// The title's watchdog thread ends the process when the title's heartbeat has not changed for 30
/// one-second ticks: it writes `0x4D8BD421` to address 0 (an access violation that reads as a
/// crash). Here a stall that recovers (a long shader build or stream-in on a slow PC) is not a
/// hang, and every run on an RTX 5060 Laptop that ended at that trap had stood 30 s with its
/// frames stopped first. A bit of a byte of the title's is the watchdog's quit flag: set, its
/// thread leaves before it counts (found in the parent fork). The title
/// pack's places say where: `watchdog.trap` (a window, checked by its hash: the flag is set only
/// for the image the pack was made from, so that the trap is where it was found) and
/// `watchdog.quit` (the flag's byte). Set again every half second, as the title may clear it
/// while it starts. `ARDEN_TITLE_WATCHDOG=1`: the title's watchdog is left alone.
#[cfg(windows)]
fn quiet_title_watchdog(base: usize, size: usize, pack: Option<&arden_pack::Pack>) {
    if std::env::var_os("ARDEN_TITLE_WATCHDOG").is_some_and(|v| v == "1") {
        return;
    }
    let Some(pack) = pack else { return };
    let (Some(trap), Some(quit)) = (pack.place("watchdog.trap").and_then(|p| p.window()), pack.place("watchdog.quit")) else {
        return;
    };
    let quit = quit.rva as usize;
    let Some(range) = trap.in_image(size).filter(|_| quit < size) else {
        return;
    };
    // SAFETY: inside the mapped image (checked above); code is readable.
    let found = unsafe { std::slice::from_raw_parts((base + range.start) as *const u8, range.len()) };
    if !trap.matches(found) {
        eprintln!("Arden: the title's watchdog was not found where it is in the image this was made for: left alone");
        return;
    }
    eprintln!(
        "Arden: the title's 30 s watchdog is told to quit, so a long stall is not ended as a crash at +{:#x} \
         (ARDEN_TITLE_WATCHDOG=1: left alone)",
        trap.rva
    );
    let flag = base + quit;
    let started = std::thread::Builder::new().name("arden-watchdog-off".to_owned()).spawn(move || {
        loop {
            // SAFETY: a byte of the image's writable data (the flag the watchdog reads), checked above.
            let byte = unsafe { &*(flag as *const std::sync::atomic::AtomicU8) };
            byte.fetch_or(1, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
    if let Err(error) = started {
        eprintln!("Arden: the title's watchdog could not be told to quit: {error}");
    }
}

#[cfg(not(windows))]
fn quiet_title_watchdog(_: usize, _: usize, _: Option<&arden_pack::Pack>) {}

/// Debugging aid: `ARDEN_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (the game: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("ARDEN_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &arden_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !arden_hle::registry().iter().any(|m| m.serves(dll))
}

/// Binds imports of the title's acceleration-structure builder to the
/// wrappers that answer its compacted-size queries, when they are on.
#[cfg(windows)]
struct BuilderWatch<'a>(&'a dyn arden_loader::ImportResolver);

#[cfg(windows)]
impl arden_loader::ImportResolver for BuilderWatch<'_> {
    fn resolve(&self, dll: &str, symbol: &arden_pe::ImportSymbol) -> arden_loader::Resolution {
        use arden_loader::{Provenance, Resolution};
        let found = self.0.resolve(dll, symbol);
        if let Resolution::Found {
            address,
            provenance: Provenance::Title,
        } = found
            && dll.eq_ignore_ascii_case("XboxBvhBuilder.dll")
            && let arden_pe::ImportSymbol::Name { name, .. } = symbol
            && let Some(wrapper) = arden_hle::dxr::hook(name, address)
        {
            return Resolution::Found {
                address: wrapper,
                provenance: Provenance::Title,
            };
        }
        found
    }
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: arden_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: arden_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, arden_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, arden_loader::BindReport),
    ) -> Result<Option<usize>> {
        self.load_with(
            file,
            |wanted| arden_loader::load_title_dll(file, &self.title_dir, &self.cache_dir, wanted),
            |name, dll, resolver| {
                println!(
                    "title dll      {name} at {:#x} (loaded by the title)",
                    dll.base()
                );
                show(name, dll.bind_imports(resolver, self.policy)?);
                Ok(())
            },
            |_, dll| {
                // SAFETY: bound above, dependencies attached first.
                unsafe { dll.attach() }
            },
        )
    }

    fn load_with(
        &self,
        file: &str,
        map: impl FnOnce(&dyn Fn(&str) -> bool) -> Result<Vec<(String, arden_loader::LoadedImage)>>,
        mut bind: impl FnMut(
            &str,
            &arden_loader::LoadedImage,
            &dyn arden_loader::ImportResolver,
        ) -> Result<()>,
        mut attach: impl FnMut(&str, &arden_loader::LoadedImage) -> Result<()>,
    ) -> Result<Option<usize>> {
        use arden_hle::runtime::{forget_image, image_named, publish_images, stage_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = map(&wanted)?;
                let hle = arden_hle::HleResolver::new(self.host.clone());
                let old = arden_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = arden_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too
                // (ARDEN_SKIP_BINK; bound as before otherwise).
                let resolver = arden_hle::modules::bink::SkipMovies { inner: &resolver };
                let bound = (|| -> Result<()> {
                    for (name, dll) in &new {
                        bind(name, dll, &resolver)?;
                    }
                    Ok(())
                })();
                if let Err(error) = bound {
                    for (_, dll) in new.into_iter().rev() {
                        // SAFETY: never attached or published, so no title code holds it.
                        unsafe { dll.unload() };
                    }
                    return Err(error);
                }
                for (name, dll) in &new {
                    stage_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible to this thread before their `DllMain`s run (which
                // may load more), and hidden from other threads until every
                // `DllMain` in this batch succeeds.
                mapped.extend(new.iter().cloned());
                new
            };
            if new.is_empty() {
                return Ok(None);
            }
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                attach(name, dll)
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            let Some((i, error)) = failed else {
                publish_images(&bases);
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new.into_iter().rev() {
                forget_image(dll.base());
                // SAFETY: detached, and never published to any other thread.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod package_tests {
    use super::check_package_files;

    #[test]
    fn a_missing_required_file_stops_the_run_unless_skipped() {
        // A pack of our own with one required file.
        let text = format!(
            "[pack]\nformat = 1\nlabel = \"t\"\nbuilds = [\"{}\"]\n[[package.required]]\n\
             path = \"data/needed.bin\"\nsize = 8\nwithout = \"it stops\"\n",
            "0".repeat(64)
        );
        let build = &arden_pack::Pack::parse(&text, std::path::Path::new("t.toml")).unwrap();
        let dir = std::env::temp_dir().join(format!("arden-package-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let err = check_package_files(build, &dir, true, None).unwrap_err().to_string();
        assert!(err.contains("needed.bin") && err.contains("ARDEN_SKIP_FILE_CHECK=1"), "{err}");
        assert!(check_package_files(build, &dir, true, Some("1")).is_ok());
        assert!(check_package_files(build, &dir, false, None).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (a report: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("arden-late-dll-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Writes a real PE DLL (a copy of Windows' `version.dll` with a unique
    /// trailing overlay tag so each test DLL gets its own prepared cache file
    /// and its own distinct Windows `HMODULE` / base address).
    fn write_unique_dll(dir: &Path, name: &str, tag: &[u8]) {
        let mut bytes = std::fs::read(
            PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join(r"System32\version.dll"),
        )
        .unwrap();
        bytes.extend_from_slice(tag);
        std::fs::write(dir.join(name), bytes).unwrap();
    }

    fn load_prepared(
        title_dir: &Path,
        cache_dir: &Path,
        name: &str,
    ) -> arden_loader::LoadedImage {
        let original = std::fs::read(title_dir.join(name)).unwrap();
        let prepared = arden_loader::prepare(&original).unwrap();
        arden_loader::load(&prepared, cache_dir).unwrap()
    }

    fn is_module_mapped(base: usize) -> bool {
        const FROM_ADDRESS: u32 = 0x4;
        const UNCHANGED_REFCOUNT: u32 = 0x2;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleExW(
                flags: u32,
                module_name: *const u16,
                module: *mut *mut c_void,
            ) -> i32;
        }
        let mut handle = std::ptr::null_mut();
        // SAFETY: `FROM_ADDRESS | UNCHANGED_REFCOUNT` queries whether `base`
        // currently falls inside a mapped module without mutating refcounts.
        unsafe {
            GetModuleHandleExW(
                FROM_ADDRESS | UNCHANGED_REFCOUNT,
                base as *const u16,
                &mut handle,
            ) != 0
        }
    }

    fn wide_nul(text: &str) -> Vec<u16> {
        std::ffi::OsStr::new(text)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn late_dlls(title_dir: &Path, cache_dir: &Path) -> Arc<super::LateDlls> {
        let mut host = arden_hle::HostPolicy::default();
        // `System32\version.dll` imports `msvcrt.dll`, which is outside the
        // console's default UCRT allowlist.
        host.allow.push("msvcrt.dll".to_owned());
        Arc::new(super::LateDlls {
            host,
            title_dir: title_dir.to_owned(),
            cache_dir: cache_dir.to_owned(),
            policy: arden_loader::UnimplementedPolicy::ReturnZero,
            mapped: Mutex::new(Vec::new()),
            lock: super::LoaderLock::default(),
        })
    }

    fn cleanup_loaded(late: &super::LateDlls, bases: &[usize]) {
        let mut removed = Vec::new();
        {
            let mut mapped = late.mapped.lock().unwrap();
            let mut i = 0;
            while i < mapped.len() {
                if bases.contains(&mapped[i].1.base()) {
                    removed.push(mapped.remove(i).1);
                } else {
                    i += 1;
                }
            }
        }
        for dll in removed.into_iter().rev() {
            arden_hle::runtime::forget_image(dll.base());
            // SAFETY: test teardown after all observer threads joined.
            unsafe {
                dll.detach();
                dll.unload();
            }
        }
    }

    /// Serialises tests that inspect freed `HMODULE` addresses so a sibling
    /// test cannot remap a freshly-unloaded address before the assertion runs.
    static MODULE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn late_dll_stays_hidden_from_other_threads_during_attach_and_rolls_back_on_failure() {
        let _serial = MODULE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use arden_hle::modules::kernel::{GetModuleFileNameW, GetModuleHandleW};
        use arden_hle::runtime::{image_named, image_path};

        let title = TempDir::new("fail-title");
        let cache = TempDir::new("fail-cache");
        let dep_name = "late_fail_dep.dll";
        let top_name = "late_fail_top.dll";
        write_unique_dll(title.path(), dep_name, b"late-fail-dep-1");
        write_unique_dll(title.path(), top_name, b"late-fail-top-1");
        let late = late_dlls(title.path(), cache.path());

        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));
        let bases = Arc::new(Mutex::new((0usize, 0usize)));

        let observer_entered = entered.clone();
        let observer_checked = checked.clone();
        let observer_bases = bases.clone();
        let observer = std::thread::spawn(move || {
            observer_entered.wait();
            let (dep_base, top_base) = *observer_bases.lock().unwrap();
            let seen = (
                image_named(dep_name),
                image_named(top_name),
                GetModuleHandleW(wide_nul(dep_name).as_ptr()) as usize,
                GetModuleHandleW(wide_nul(top_name).as_ptr()) as usize,
                image_path(dep_base),
                image_path(top_base),
            );
            observer_checked.wait();
            seen
        });

        let title_dir = title.path().to_owned();
        let cache_dir = cache.path().to_owned();
        let outcome = late.load_with(
            top_name,
            |_| {
                let dep = load_prepared(&title_dir, &cache_dir, dep_name);
                let top = load_prepared(&title_dir, &cache_dir, top_name);
                *bases.lock().unwrap() = (dep.base(), top.base());
                Ok(vec![(dep_name.to_owned(), dep), (top_name.to_owned(), top)])
            },
            |_, dll, resolver| {
                dll.bind_imports(resolver, late.policy)?;
                Ok(())
            },
            |name, dll| {
                // SAFETY: bound above; real `version.dll` attach so rollback detach is valid.
                unsafe { dll.attach() }?;
                if name == top_name {
                    // The loading thread itself must still see both DLLs inside `DllMain`.
                    let (dep_base, top_base) = *bases.lock().unwrap();
                    assert_eq!(image_named(dep_name), Some(dep_base));
                    assert_eq!(image_named(top_name), Some(top_base));
                    let mut buf = [0u16; 512];
                    let len = GetModuleFileNameW(
                        dll.base() as *mut c_void,
                        buf.as_mut_ptr(),
                        buf.len() as u32,
                    ) as usize;
                    let reported = String::from_utf16_lossy(&buf[..len]);
                    assert!(
                        reported.to_ascii_lowercase().ends_with(top_name),
                        "loading thread should see title path during DllMain, got {reported}"
                    );
                    entered.wait();
                    checked.wait();
                    anyhow::bail!("DllMain returned FALSE");
                }
                Ok(())
            },
        );

        let (other_dep, other_top, other_dep_h, other_top_h, other_dep_path, other_top_path) =
            observer.join().unwrap();
        assert!(outcome.is_err(), "failed attach must propagate error");

        assert_eq!(
            other_dep, None,
            "other thread observed dep before attach finished"
        );
        assert_eq!(
            other_top, None,
            "other thread observed top before attach finished"
        );
        assert_eq!(other_dep_h, 0, "GetModuleHandleW exposed unattached dep");
        assert_eq!(other_top_h, 0, "GetModuleHandleW exposed unattached top");
        assert_eq!(
            other_dep_path, None,
            "image_path exposed unattached dep to other thread"
        );
        assert_eq!(
            other_top_path, None,
            "image_path exposed unattached top to other thread"
        );

        let (dep_base, top_base) = *bases.lock().unwrap();
        assert_eq!(image_named(dep_name), None);
        assert_eq!(image_named(top_name), None);
        assert_eq!(image_path(dep_base), None);
        assert_eq!(image_path(top_base), None);
        assert!(late.mapped.lock().unwrap().is_empty());
        assert_eq!(arden_loader::disable_thread_calls(dep_base), None);
        assert_eq!(arden_loader::disable_thread_calls(top_base), None);
        assert!(
            !is_module_mapped(dep_base),
            "dep must be unmapped after rollback"
        );
        assert!(
            !is_module_mapped(top_base),
            "top must be unmapped after rollback"
        );
    }

    #[test]
    fn late_dll_publishes_to_other_threads_only_after_attach_succeeds() {
        let _serial = MODULE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use arden_hle::modules::kernel::GetModuleHandleW;
        use arden_hle::runtime::image_named;

        let title = TempDir::new("ok-title");
        let cache = TempDir::new("ok-cache");
        let dll_name = "late_ok_pub.dll";
        write_unique_dll(title.path(), dll_name, b"late-ok-pub-1");
        let late = late_dlls(title.path(), cache.path());

        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));
        let published = Arc::new(Barrier::new(2));

        let o_entered = entered.clone();
        let o_checked = checked.clone();
        let o_published = published.clone();
        let o_late = late.clone();
        let observer = std::thread::spawn(move || {
            o_entered.wait();
            let during_named = image_named(dll_name);
            let during_handle = GetModuleHandleW(wide_nul(dll_name).as_ptr()) as usize;
            o_checked.wait();
            o_published.wait();
            let after_named = image_named(dll_name);
            let after_handle = GetModuleHandleW(wide_nul(dll_name).as_ptr()) as usize;
            let after_load = o_late.load(dll_name, |_, _| {}).unwrap();
            (
                during_named,
                during_handle,
                after_named,
                after_handle,
                after_load,
            )
        });

        let title_dir = title.path().to_owned();
        let cache_dir = cache.path().to_owned();
        let loaded_base = late
            .load_with(
                dll_name,
                |wanted| arden_loader::load_title_dll(dll_name, &title_dir, &cache_dir, wanted),
                |_, dll, resolver| {
                    dll.bind_imports(resolver, late.policy)?;
                    Ok(())
                },
                |_, dll| {
                    // SAFETY: bound above.
                    unsafe { dll.attach() }?;
                    entered.wait();
                    checked.wait();
                    Ok(())
                },
            )
            .unwrap()
            .expect("title DLL loaded");
        published.wait();

        let (during_named, during_handle, after_named, after_handle, after_load) =
            observer.join().unwrap();
        let mapped_count = late.mapped.lock().unwrap().len();
        cleanup_loaded(&late, &[loaded_base]);

        assert_eq!(
            during_named, None,
            "other thread saw DLL before attach finished"
        );
        assert_eq!(
            during_handle, 0,
            "GetModuleHandleW saw DLL before attach finished"
        );
        assert_eq!(after_named, Some(loaded_base));
        assert_eq!(after_handle, loaded_base);
        assert_eq!(after_load, Some(loaded_base));
        assert_eq!(
            mapped_count, 1,
            "re-loading published DLL must not map a duplicate"
        );
        assert!(late.mapped.lock().unwrap().is_empty());
        assert!(!is_module_mapped(loaded_base));
    }

    #[test]
    fn late_dll_bind_failure_unloads_all_mapped_dlls_and_leaves_no_stale_paths() {
        let _serial = MODULE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use arden_hle::runtime::{image_named, image_path};

        let title = TempDir::new("bind-title");
        let cache = TempDir::new("bind-cache");
        let dep_name = "late_bind_dep.dll";
        let top_name = "late_bind_top.dll";
        write_unique_dll(title.path(), dep_name, b"late-bind-dep-1");
        write_unique_dll(title.path(), top_name, b"late-bind-top-1");
        let late = late_dlls(title.path(), cache.path());

        let title_dir = title.path().to_owned();
        let cache_dir = cache.path().to_owned();
        let mut bases = (0usize, 0usize);
        let outcome = late.load_with(
            top_name,
            |_| {
                let dep = load_prepared(&title_dir, &cache_dir, dep_name);
                let top = load_prepared(&title_dir, &cache_dir, top_name);
                bases = (dep.base(), top.base());
                Ok(vec![(dep_name.to_owned(), dep), (top_name.to_owned(), top)])
            },
            |name, dll, resolver| {
                if name == top_name {
                    anyhow::bail!("simulated bind failure on {name}");
                }
                dll.bind_imports(resolver, late.policy)?;
                Ok(())
            },
            |_, _| panic!("attach must never run after bind failure"),
        );

        assert!(outcome.is_err(), "bind failure must return Err");
        let (dep_base, top_base) = bases;
        assert_eq!(
            image_named(dep_name),
            None,
            "dep path leaked into IMAGE_PATHS after bind failure"
        );
        assert_eq!(image_named(top_name), None);
        assert_eq!(image_path(dep_base), None);
        assert_eq!(image_path(top_base), None);
        assert!(late.mapped.lock().unwrap().is_empty());
        assert_eq!(
            arden_loader::disable_thread_calls(dep_base),
            None,
            "dep stayed in threads::IMAGES"
        );
        assert_eq!(
            arden_loader::disable_thread_calls(top_base),
            None,
            "top stayed in threads::IMAGES"
        );
        assert!(
            !is_module_mapped(dep_base),
            "dep remained mapped after bind failure"
        );
        assert!(
            !is_module_mapped(top_base),
            "top remained mapped after bind failure"
        );
    }

    #[test]
    fn late_dll_reentrant_load_keeps_outer_hidden_and_inner_published_independently() {
        let _serial = MODULE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use arden_hle::runtime::image_named;

        let title = TempDir::new("reent-title");
        let cache = TempDir::new("reent-cache");
        let outer_name = "late_reent_outer.dll";
        let inner_name = "late_reent_inner.dll";
        write_unique_dll(title.path(), outer_name, b"late-reent-outer-1");
        write_unique_dll(title.path(), inner_name, b"late-reent-inner-1");
        let late = late_dlls(title.path(), cache.path());

        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));

        let o_entered = entered.clone();
        let o_checked = checked.clone();
        let observer = std::thread::spawn(move || {
            o_entered.wait();
            let during = (image_named(outer_name), image_named(inner_name));
            o_checked.wait();
            during
        });

        let title_dir = title.path().to_owned();
        let cache_dir = cache.path().to_owned();
        let mut outer_base = 0usize;
        let mut inner_base = 0usize;
        let outcome = late.load_with(
            outer_name,
            |wanted| arden_loader::load_title_dll(outer_name, &title_dir, &cache_dir, wanted),
            |_, dll, resolver| {
                dll.bind_imports(resolver, late.policy)?;
                Ok(())
            },
            |_, dll| {
                // SAFETY: bound above.
                unsafe { dll.attach() }?;
                outer_base = dll.base();
                // Re-entrant load of the attaching DLL itself returns the staged base.
                assert_eq!(late.load(outer_name, |_, _| {}).unwrap(), Some(outer_base));
                // Re-entrant load of an independent DLL attaches and publishes it.
                inner_base = late
                    .load(inner_name, |_, _| {})
                    .unwrap()
                    .expect("inner loaded");
                assert_ne!(inner_base, outer_base);
                entered.wait();
                checked.wait();
                anyhow::bail!("outer DllMain returned FALSE");
            },
        );

        let (other_outer, other_inner) = observer.join().unwrap();
        assert!(outcome.is_err());

        let inner_still_visible = image_named(inner_name);
        let outer_after = image_named(outer_name);
        let mapped_bases: Vec<usize> = late
            .mapped
            .lock()
            .unwrap()
            .iter()
            .map(|(_, d)| d.base())
            .collect();
        let outer_still_mapped = is_module_mapped(outer_base);
        let inner_still_mapped = is_module_mapped(inner_base);
        cleanup_loaded(&late, &[inner_base]);

        assert_eq!(
            other_outer, None,
            "other thread saw outer while outer DllMain ran"
        );
        assert_eq!(
            other_inner,
            Some(inner_base),
            "completed inner DLL should be published"
        );
        assert_eq!(outer_after, None, "failed outer DLL must be forgotten");
        assert_eq!(
            inner_still_visible,
            Some(inner_base),
            "inner DLL must stay published after outer rollback"
        );
        assert_eq!(mapped_bases, [inner_base]);
        assert!(
            !outer_still_mapped,
            "outer DLL must be unmapped after rollback"
        );
        assert!(inner_still_mapped, "inner DLL must remain mapped");
    }

    /// An executable the 1440p patch does not know is told what starts without it, the 4K
    /// picture or the Series S profile, and not "DLSS off", which does not help.
    #[test]
    fn a_changed_executable_is_told_what_starts_without_the_patch() {
        let dir = std::env::temp_dir().join(format!("arden-changed-exe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("title.exe");
        std::fs::write(&exe, b"not a known build").unwrap();
        let told = super::changed_copy(&exe);
        assert!(told.contains(&exe.display().to_string()) && told.contains("restore it"), "{told}");
        assert!(told.contains("ARDEN_MENU_RES=4k") && told.contains("SERIES S"), "{told}");
        assert!(!told.contains("DLSS off") && !told.contains("1080p class"), "{told}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    /// Without DLSS the title's own FidelityFX upscales: never at a Series X
    /// output, and on Series S only from 1280x720 or 1920x1080.
    #[test]
    fn the_titles_own_upscaler_gets_only_sizes_it_takes() {
        use super::upscaler_mode;
        use arden_hle::streamline::Mode;
        let all = [Mode::Dlaa, Mode::Quality, Mode::Balanced, Mode::Performance, Mode::UltraPerformance];
        for mode in all {
            // Nothing needs the path: it is not patched in.
            for (dlss, series_s) in [(false, false), (true, false), (false, true), (true, true)] {
                assert_eq!(upscaler_mode(false, dlss, series_s, mode), (None, None));
            }
            // DLSS takes the upscalings: the scale asked, on both consoles.
            assert_eq!(upscaler_mode(true, true, false, mode), (Some(mode), None));
            assert_eq!(upscaler_mode(true, true, true, mode), (Some(mode), None));
            // Series X without DLSS: left out, and said why.
            let (x, why) = upscaler_mode(true, false, false, mode);
            assert_eq!(x, None);
            assert!(why.is_some_and(|w| w.contains("Series X")), "{why:?}");
            // Series S without DLSS: a scene its tables take.
            let (s, why) = upscaler_mode(true, false, true, mode);
            let s = s.expect("patched in on Series S");
            assert!(matches!(s, Mode::Dlaa | Mode::Quality), "{mode:?} -> {s:?}");
            assert!([[1920, 1080], [1280, 720]].contains(&s.render_size([1920, 1080])), "{s:?}");
            assert_eq!(why.is_some(), s != mode, "{mode:?}");
        }
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

/// The hooks a title pack's plugin puts into the title's code
/// (`arden_pack::plugin::Hooks`), over `arden_loader::callhook`, at the pack's places: a
/// hooked routine's first bytes are its place's window, read here and checked by its digest.
#[cfg(windows)]
mod pack_hooks {
    use std::sync::OnceLock;

    use arden_loader::callhook;
    use arden_pack::plugin::{After, Before, Hooks, Regs};
    use arden_pack::{Pack, Window};

    // The plugin's registers are the hook thunk's, field for field.
    const _: () = assert!(size_of::<Regs>() == size_of::<callhook::Regs>());

    struct Image {
        base: usize,
        size: usize,
        pack: &'static Pack,
    }

    static IMAGE: OnceLock<Image> = OnceLock::new();

    /// The image the hooks go into, and the pack whose places they name.
    pub(super) fn at(base: usize, size: usize, pack: &'static Pack) {
        let _ = IMAGE.set(Image { base, size, pack });
    }

    /// The image, and the place of the UTF-8 name at `name`.
    fn place(name: *const u8, len: usize) -> Option<(&'static Image, &'static arden_pack::Place, String)> {
        let image = IMAGE.get()?;
        if name.is_null() {
            return None;
        }
        // SAFETY: the plugin gives `len` bytes at `name`.
        let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, len) }).into_owned();
        Some((image, image.pack.place(&name)?, name))
    }

    /// The bytes of `window` in the image, if they lie in it.
    fn code(image: &Image, window: &Window) -> Option<&'static [u8]> {
        let range = window.in_image(image.size)?;
        // SAFETY: inside the mapped image.
        Some(unsafe { std::slice::from_raw_parts((image.base + range.start) as *const u8, range.len()) })
    }

    fn before(f: Before) -> callhook::Before {
        // SAFETY: the same ABI: one pointer to registers laid out alike (asserted above).
        unsafe { std::mem::transmute::<Before, callhook::Before>(f) }
    }

    unsafe extern "C" fn hook_entry(name: *const u8, len: usize, f: Before) -> i32 {
        let Some((image, place, name)) = place(name, len) else { return 2 };
        let Some(window) = place.window() else { return 2 };
        let Some(prologue) = code(image, &window) else { return 2 };
        if !window.matches(prologue) {
            return 1;
        }
        let prologue = prologue.to_vec();
        // SAFETY: the plugin runs before the title's first thread (`plugin::run`), and the
        // bytes are the ones its pack recorded.
        match unsafe { callhook::hook_entry(image.base + window.rva as usize, &prologue, before(f)) } {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("title pack     hook at {name} not put in: {e:#}");
                3
            }
        }
    }

    unsafe extern "C" fn redirect_call(site: *const u8, site_len: usize, target: *const u8, target_len: usize, f: Before) -> i32 {
        let (Some((image, site, name)), Some((_, target, _))) = (place(site, site_len), place(target, target_len)) else {
            return 2;
        };
        let (s, t) = (site.rva as usize, target.rva as usize);
        if s.checked_add(5).is_none_or(|end| end > image.size) || t >= image.size {
            return 2;
        }
        // SAFETY: as `hook_entry`; the call is checked to be that one.
        match unsafe { callhook::redirect_call(image.base + s, image.base + t, before(f)) } {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("title pack     call hook at {name} not put in: {e:#}");
                1
            }
        }
    }

    unsafe extern "C" fn after_stub(f: After) -> usize {
        // The same type on both sides: a value and a pointer to the return slot.
        callhook::after_stub(f).unwrap_or_else(|e| {
            eprintln!("title pack     return stub not made: {e:#}");
            0
        })
    }

    unsafe extern "C" fn matches(name: *const u8, len: usize) -> i32 {
        let Some((image, place, _)) = place(name, len) else { return 2 };
        let Some(window) = place.window() else { return 2 };
        match code(image, &window) {
            Some(bytes) if window.matches(bytes) => 0,
            Some(_) => 1,
            None => 2,
        }
    }

    pub(super) static HOOKS: Hooks = Hooks { size: size_of::<Hooks>() as u32, hook_entry, redirect_call, after_stub, matches };
}

#[cfg(all(test, windows))]
mod startup_archive_tests {
    /// A made-up archive format, as a pack describes one.
    fn arc() -> super::Archives<'static> {
        static FOLDERS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        super::Archives { extension: "arc", magic: b"ARC1", folders: FOLDERS.get_or_init(|| vec!["pack".to_owned()]) }
    }

    /// The startup archive a title pack names is checked before the title runs: one that starts
    /// as the pack says passes; another file, one too short and none at all are named.
    #[test]
    fn the_startup_archive_is_checked_before_the_title_runs() {
        let dir = std::env::temp_dir().join(format!("arden-startup-archive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        assert!(super::check_startup_archive(&file("good.arc", b"ARC1\0\0\0\0"), Some(arc())).is_ok());
        let cases = [
            (file("other.arc", b"ARC0\0\0\0\0"), "is not one of the title's archives"),
            (file("short.arc", b"9F"), "cannot read the startup archive"),
            (dir.join("missing.arc"), "cannot read the startup archive"),
        ];
        for (path, says) in cases {
            let error = format!("{:#}", super::check_startup_archive(&path, Some(arc())).unwrap_err());
            assert!(error.contains(says) && error.contains(&path.display().to_string()), "{error}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every archive beside the executable and under the pack's folders must start as the pack says: a zeroed one
    /// (as in a report upstream), a short one and a foreign one are named, in order and
    /// relative to the folder; other files and folders are not looked at.
    #[test]
    fn damaged_archives_of_the_package_are_named() {
        let dir = std::env::temp_dir().join(format!("arden-archives-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for sub in ["pack/world", "pack/part/data", "backup"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let file = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
        file("start0.arc", b"ARC1\0\0\0\0");
        file("levels.ARC", b"ARC1\0\0\0\0");
        file("audio.arc", &[0; 64]);
        file("pack/part/data/maps.arc", b"ARC1\0\0\0\0");
        file("pack/world/world.arc", &[0; 64]);
        file("pack/part/data/short.arc", b"9F");
        file("pack/part/data/maps.idx", &[0; 64]);
        file("backup/start0.arc", &[0; 64]);
        file("notes.txt", b"not an archive");
        let damaged: Vec<String> = super::damaged_archives(&dir, arc())
            .iter()
            .map(|p| p.strip_prefix(&dir).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();
        assert_eq!(
            damaged,
            ["audio.arc", "pack/part/data/short.arc", "pack/world/world.arc"]
        );
        let error = format!("{:#}", super::check_archives(&dir, &[], Some(arc())).unwrap_err());
        assert!(error.starts_with("3 of the game's archives") && error.contains("audio.arc"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
        // a whole package passes
        let whole = std::env::temp_dir().join(format!("arden-archives-whole-{}", std::process::id()));
        std::fs::create_dir_all(whole.join("pack/a")).unwrap();
        std::fs::write(whole.join("common.arc"), b"ARC1\0\0\0\0").unwrap();
        std::fs::write(whole.join("pack/a/b.arc"), b"ARC1\0\0\0\0").unwrap();
        assert!(super::check_archives(&whole, &["common.arc"], Some(arc())).is_ok());
        let _ = std::fs::remove_dir_all(&whole);
    }

    /// An archive of the known build missing beside the executable is named, with a download's
    /// second copy beside it (`start0 (1).arc`, as in a report) offered as what it may be; the
    /// title pack's list (here one of our own naming) names them.
    #[test]
    fn missing_archives_are_named_with_their_look_alikes() {
        let archives = ["data.arc", "levels.arc", "one.arc", "start.arc", "two.arc"];
        let dir = std::env::temp_dir().join(format!("arden-archives-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in archives.iter().filter(|n| !["start.arc", "levels.arc", "data.arc"].contains(n)) {
            std::fs::write(dir.join(name), b"ARC1\0\0\0\0").unwrap();
        }
        std::fs::write(dir.join("start (1).arc"), b"ARC1\0\0\0\0").unwrap();
        std::fs::write(dir.join("levels(2).arc"), b"ARC1\0\0\0\0").unwrap();
        std::fs::write(dir.join("notes.txt"), b"x").unwrap();
        let missing = super::missing_archives(&dir, &archives);
        assert_eq!(
            missing,
            [
                ("data.arc".to_owned(), vec![]),
                ("levels.arc".to_owned(), vec!["levels(2).arc".to_owned()]),
                ("start.arc".to_owned(), vec!["start (1).arc".to_owned()]),
            ]
        );
        let error = format!("{:#}", super::check_archives(&dir, &archives, Some(arc())).unwrap_err());
        assert!(error.starts_with("3 of the game's archives are not beside"), "{error}");
        assert!(error.contains("start.arc (there is start (1).arc: rename it"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}

/// Bytes as lower-case hex.
#[cfg(windows)]
fn hex_str(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The title pack's code patches that this start asks for (`when`/`unless`:
/// a switch, or a fact: `fidelityfx_path` is DLSS, frame generation or
/// `ARDEN_FSR_PATH` taking the title's FidelityFX path, which a patch that
/// keeps the title's own upscaler must leave alone; `series_s`, `series_x`),
/// each checked by its window's hash; then
/// any from `ARDEN_TITLE_PATCH=<rva>:<old hex>:<new hex>,...`. The old
/// bytes must be there (another build of the title is refused), and the
/// patched copy has a file name of its own.
#[cfg(windows)]
fn apply_title_patches(
    prepared: &mut arden_loader::PreparedImage,
    build: Option<&arden_pack::Pack>,
    own_upscaler: bool,
    console: Console,
) -> Result<()> {
    let mut patches = Vec::new();
    let mut names = Vec::new();
    // The facts a pack's patch may ask about (`when`/`unless`).
    let fact = |fidelityfx: bool| {
        move |f: &str| match f {
            "fidelityfx_path" => fidelityfx,
            "series_s" => matches!(console, Console::SeriesS),
            "series_x" => matches!(console, Console::SeriesX),
            _ => false,
        }
    };
    let (now, plain) = (fact(!own_upscaler), fact(false));
    let all = build.map_or(&[][..], |b| b.patches.as_slice());
    if all.iter().any(|p| !p.wanted(&now) && p.wanted(&plain)) {
        println!("title patch    none: the title's FidelityFX path is asked for, its choice of upscaler is left to it");
    }
    // `ARDEN_TITLE_PATCHES=0`: none of the pack's patches that are on by themselves (those
    // a switch asks for with `when` are still made).
    let defaults_off = std::env::var("ARDEN_TITLE_PATCHES").as_deref() == Ok("0");
    for p in all.iter().filter(|p| p.wanted(&now) && !(defaults_off && p.when.is_empty())) {
        // Checked by the window's hash: the bytes the patch replaces are read from the
        // image only once they are the ones the pack was made from.
        let window = prepared
            .at(p.rva, p.len as usize)
            .filter(|bytes| p.window().matches(bytes))
            .with_context(|| {
                format!(
                    "the title pack's patch {} (+{:#x}, {} bytes) does not match this image: the pack {} is wrong for it",
                    p.name,
                    p.rva,
                    p.len,
                    build.map_or(String::new(), |b| b.path.display().to_string())
                )
            })?;
        let at = p.at as usize;
        let old = window[at..at + p.write.0.len()].to_vec();
        patches.push((p.rva + p.at, old, p.write.0.clone()));
        names.push(p.name.clone());
    }
    let spec = std::env::var("ARDEN_TITLE_PATCH").unwrap_or_default();
    for one in spec.split(',').filter(|p| !p.trim().is_empty()) {
        let parts: Vec<&str> = one.split(':').collect();
        anyhow::ensure!(
            parts.len() == 3,
            "ARDEN_TITLE_PATCH entry is not <rva>:<old>:<new>: {one}"
        );
        let rva = u32::from_str_radix(parts[0].trim().trim_start_matches("0x"), 16)?;
        patches.push((rva, from_hex(parts[1])?, from_hex(parts[2])?));
        names.push("ARDEN_TITLE_PATCH".to_owned());
    }
    if patches.is_empty() {
        return Ok(());
    }
    prepared.patch(&patches)?;
    for ((rva, old, new), name) in patches.iter().zip(names) {
        println!(
            "title patch    +{rva:#x} {name}: {} -> {}",
            hex_str(old),
            hex_str(new)
        );
    }
    Ok(())
}

/// Bytes from hex digits.
#[cfg(windows)]
fn from_hex(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    anyhow::ensure!(s.len().is_multiple_of(2), "odd hex length: {s}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(anyhow::Error::from))
        .collect()
}
