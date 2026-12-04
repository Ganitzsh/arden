//! The title's frame rate (`ARDEN_FRAME_INTERVAL_MS`, off without it): the
//! rate the game asks for is a setting of its own. Three
//! sites that read that rate are changed together at load.
//!
//! A title keeps the rate as a setting and turns it into a frame time,
//! the interval it hands `SetFrameIntervalX`, a limiter of its own and the
//! shortest step of its simulation; reporting a faster display alone may
//! change none of them. The pack names the loads of that setting (each a
//! `mov eax, [reg+disp32]`), and each becomes `mov eax, rate ; nop`, so
//! every reader follows the rate asked for (1000 for no limit); the setting
//! itself is left as it is. Each site's bytes, from the load to the store of
//! the frame time, are compared before anything is written, by their length
//! and BLAKE3 hash (no bytes of the title are kept here). If one site
//! differs, none are changed. (What was found of the title this was made
//! for is in its pack's notes.)
//!
//! The places are the title pack's ([`sites`]). Without a pack that has
//! them, the title's rate is left alone and only our clock follows the
//! switch.

/// The switch: the interval in milliseconds our frame clock ticks at
/// (`arden-gpu`'s `frame`), 0 for no wait at all. `None` if unset or
/// malformed (said why).
pub fn asked_interval_ms() -> Option<f64> {
    let spec = std::env::var("ARDEN_FRAME_INTERVAL_MS").ok()?;
    let ms = parse_interval_ms(&spec);
    if ms.is_none() {
        eprintln!("Arden: ARDEN_FRAME_INTERVAL_MS={spec}: expected milliseconds from 0 (no wait) to 1000");
    }
    ms
}

/// `ARDEN_FRAME_INTERVAL_US`, the same range the frame clock accepts
/// (1,000..=1,000,000). The launcher sets 1000 for no cap. `None` if unset
/// or outside that range (said why).
pub fn asked_interval_us() -> Option<u64> {
    let spec = std::env::var("ARDEN_FRAME_INTERVAL_US").ok()?;
    let us = parse_interval_us(&spec);
    if us.is_none() {
        eprintln!("Arden: ARDEN_FRAME_INTERVAL_US={spec}: expected microseconds from 1000 to 1000000");
    }
    us
}

/// `1000` → 1000; outside 1,000..=1,000,000 → `None`.
pub fn parse_interval_us(spec: &str) -> Option<u64> {
    let us = spec.trim().parse::<u64>().ok()?;
    (1_000..=1_000_000).contains(&us).then_some(us)
}

/// `16.667` â†’ 16.667; 0 is allowed (no wait), more than a second is not.
pub fn parse_interval_ms(spec: &str) -> Option<f64> {
    spec.trim().parse::<f64>().ok().filter(|ms| ms.is_finite() && (0.0..=1000.0).contains(ms))
}

/// The frame rate the title is given for an interval: `1000 / ms` rounded
/// (16.667 â†’ 60, 8.333 â†’ 120, 33.333 â†’ 30), 0 for no wait (the title's own
/// "no limit"). `ARDEN_TITLE_FPS=<rate>` gives it outright, `off` leaves the
/// title as it is (only our clock changes).
pub fn title_rate(interval_ms: f64, title_fps: Option<&str>) -> Option<u32> {
    match title_fps.map(str::trim) {
        Some("off") => None,
        Some(rate) => rate.parse::<u32>().ok().filter(|r| *r <= 1000),
        None if interval_ms <= 0.0 => Some(0),
        None => Some(((1000.0 / interval_ms).round() as u32).clamp(1, 1000)),
    }
}

/// The frame time the title derives from a rate, in microseconds, as its
/// code computes it (single-precision division, truncated).
pub fn title_frame_us(rate: u32) -> u32 {
    let clamped = if rate == 0 || rate >= 1000 { 1000 } else { rate };
    (1_000_000.0_f32 / clamped as f32) as u32
}

/// The interval the title then asks for (`SetFrameIntervalX`), in
/// microseconds, on a display of 60 Hz (or 120 Hz).
pub fn title_interval_us(rate: u32, display_120: bool) -> u32 {
    const TABLE: [[u32; 5]; 2] = [[16667, 16667, 33333, 50000, 66667], [8333, 8333, 16667, 25000, 33333]];
    let fps = (1_000_000.0_f32 / title_frame_us(rate) as f32) as u32 & 0xffff;
    let display = if display_120 { 120 } else { 60 };
    let index = if fps <= display { (display / fps.max(1)).min(4) } else { 1 };
    TABLE[usize::from(display_120)][index as usize]
}

/// A read of the setting to change: its offset in the image, what it is,
/// and the length and hash of the bytes there, compared first; the
/// replacement goes at the start.
#[derive(Clone, Copy)]
pub struct Site {
    pub at: usize,
    pub kind: Kind,
    pub len: usize,
    pub digest: arden_pack::Digest,
}

/// What a site's replacement is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `mov eax, [reg+210h]` before the frame time is made of it: becomes
    /// `mov eax, rate ; nop` (6 bytes).
    Load,
    /// The rate the timers' shortest step is made of (`1 / rate`): `cmp
    /// dword [rax+210h], 0` becomes `mov eax, rate ; jmp` to its `vcvtsi2ss`
    /// (7 bytes). Left as it was, the timers step at least 1/30 s however
    /// short the frame: at 60 frames a second the game ran at twice its
    /// speed (run fps-1, menus). For no limit, 1000.
    SimRate,
}

/// The title pack's places for this (the parent fork's `TITLEPACK.md`): windows
/// `frame_rate.load` (the reads of the setting) and `frame_rate.sim_rate`
/// (the timers' rate), all of them or nothing (an empty list: the title is
/// left alone). The data places `frame_rate.frame_us`,
/// `frame_rate.limiter_on` and `frame_rate.timers` are read for
/// `ARDEN_TIMER_LOG=1`.
pub fn sites(pack: Option<&arden_pack::Pack>) -> Vec<Site> {
    let Some(pack) = pack else { return Vec::new() };
    let mut sites = Vec::new();
    for (name, kind) in [("frame_rate.load", Kind::Load), ("frame_rate.sim_rate", Kind::SimRate)] {
        for place in pack.places(name) {
            match place.window() {
                Some(w) => sites.push(Site { at: w.rva as usize, kind, len: w.len as usize, digest: w.digest }),
                None => return Vec::new(),
            }
        }
    }
    sites
}

/// What goes at a site of `kind` for `rate`.
pub fn replacement(kind: Kind, rate: u32) -> Vec<u8> {
    match kind {
        // mov eax, rate ; nop
        Kind::Load => {
            let r = rate.to_le_bytes();
            vec![0xb8, r[0], r[1], r[2], r[3], 0x90]
        }
        // mov eax, rate ; jmp +13 (to the vcvtsi2ss, 20 bytes on)
        Kind::SimRate => {
            let r = (if rate == 0 { 1000 } else { rate }).to_le_bytes();
            vec![0xb8, r[0], r[1], r[2], r[3], 0xeb, 0x0d]
        }
    }
}

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    /// This site matched, but another site could not be patched.
    Withheld,
    Failed(&'static str),
}

/// Changes all frame-rate sites together before any title code runs.
/// Every site must match and be writable before any instruction changes.
///
/// # Safety
/// The image stays mapped and all in-range sites are readable. No thread
/// executes its code or changes its mappings until this call returns.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, rate: u32, sites: &[Site]) -> Vec<Patched> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let instructions: Vec<_> = sites.iter().map(|site| replacement(site.kind, rate)).collect();
    let mut results: Vec<_> = sites
        .iter()
        .zip(&instructions)
        .map(|(site, code)| {
            if site.len < code.len() || site.at.checked_add(site.len).is_none_or(|end| end > size) {
                return Patched::Failed("outside the image");
            }
            // SAFETY: the caller guarantees readability and stable mappings.
            let bytes = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.len) };
            if site.digest.matches(bytes) {
                Patched::Done
            } else {
                Patched::Differs
            }
        })
        .collect();

    let mut permissions = Vec::with_capacity(sites.len() * 2);
    if results.iter().all(|&done| done == Patched::Done) {
        'sites: for (index, (site, code)) in sites.iter().zip(&instructions).enumerate() {
            let start = base + site.at;
            // Each instruction fits in at most two pages. Ask for one page
            // at a time because VirtualProtect returns only the first page's
            // previous protection.
            for at in [start, start + code.len() - 1] {
                let mut old = 0;
                // SAFETY: the site is inside the image and no code is running.
                if unsafe { VirtualProtect(at as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
                    results[index] = Patched::Failed("Windows would not make it writable");
                    break 'sites;
                }
                permissions.push((at, old));
            }
        }
    }

    if results.iter().all(|&done| done == Patched::Done) {
        for (site, code) in sites.iter().zip(&instructions) {
            let at = base + site.at;
            // SAFETY: every page of this instruction is writable and the
            // title has yet to start executing.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
                if FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len()) == 0 {
                    tracing::warn!(offset = site.at, "frame rate: instruction cache flush failed");
                }
            }
        }
    } else {
        for result in &mut results {
            if *result == Patched::Done {
                *result = Patched::Withheld;
            }
        }
    }
    for (at, protection) in permissions.into_iter().rev() {
        let mut old = 0;
        // SAFETY: undo each successful change in reverse order, which also
        // restores the original protection when two endpoints share a page.
        if unsafe { VirtualProtect(at as *const _, 1, protection, &mut old) } == 0 {
            tracing::warn!(offset = at - base, "frame rate: original page protection could not be restored");
        }
    }

    for (site, done) in sites.iter().zip(&results) {
        let offset = format_args!("{:#x}", site.at);
        match done {
            Patched::Done => tracing::info!(site = %offset, kind = ?site.kind, rate, "frame rate: patched"),
            Patched::Differs => tracing::warn!(site = %offset, "frame rate: image bytes differ from the expected build"),
            Patched::Failed(why) => tracing::warn!(site = %offset, why, "frame rate: not patched"),
            Patched::Withheld => tracing::warn!(site = %offset, "frame rate: another site failed, so this site was not patched"),
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_and_rates() {
        assert_eq!(parse_interval_ms("16.667"), Some(16.667));
        assert_eq!(parse_interval_ms(" 0 "), Some(0.0));
        assert_eq!(parse_interval_ms("-1"), None);
        assert_eq!(parse_interval_ms("fast"), None);
        assert_eq!(parse_interval_ms("1001"), None);
        assert_eq!(title_rate(16.667, None), Some(60));
        assert_eq!(title_rate(8.333, None), Some(120));
        assert_eq!(title_rate(33.333, None), Some(30));
        assert_eq!(title_rate(0.0, None), Some(0));
        assert_eq!(title_rate(0.5, None), Some(1000));
        assert_eq!(title_rate(16.667, Some("off")), None);
        assert_eq!(title_rate(0.0, Some("90")), Some(90));
        assert_eq!(title_rate(0.0, Some("lots")), None);
        assert_eq!(parse_interval_us("1000"), Some(1000));
        assert_eq!(parse_interval_us("16667"), Some(16667));
        assert_eq!(parse_interval_us("999"), None);
        assert_eq!(parse_interval_us("1000001"), None);
        // 1000 us is the launcher's "no cap". The title's own limiter must
        // follow it: left at its setting of 30, a frame just past 33.3 ms
        // waits out the next tick and the present locks at 66.7 ms.
        assert_eq!(title_rate(1000.0 / 1000.0, None), Some(1000));
        assert_eq!(title_rate(16667.0 / 1000.0, None), Some(60));
        assert_eq!(title_rate(33333.0 / 1000.0, None), Some(30));
    }

    /// The title's own arithmetic: its 30 is the 33,333 us the log shows,
    /// on a 60 Hz display and on a 120 Hz one.
    #[test]
    fn the_titles_intervals() {
        assert_eq!(title_frame_us(30), 33333);
        assert_eq!(title_frame_us(60), 16666);
        assert_eq!(title_frame_us(0), 1000);
        assert_eq!(title_frame_us(5000), 1000);
        assert_eq!(title_interval_us(30, false), 33333);
        assert_eq!(title_interval_us(30, true), 33333);
        assert_eq!(title_interval_us(40, true), 25000);
        assert_eq!(title_interval_us(60, false), 16667);
        assert_eq!(title_interval_us(60, true), 16667);
        assert_eq!(title_interval_us(120, true), 8333);
        assert_eq!(title_interval_us(120, false), 16667);
        assert_eq!(title_interval_us(0, false), 16667);
        assert_eq!(title_interval_us(0, true), 8333);
        assert_eq!(title_interval_us(20, false), 50000);
    }


    #[test]
    fn the_replacements_load_the_rate_and_the_sites_are_hashes() {
        let code = replacement(Kind::SimRate, 60);
        assert_eq!(code.len() + usize::from(code[6]), 20, "the jump lands 20 bytes on (the title's vcvtsi2ss)");
        assert_eq!(replacement(Kind::Load, 60), [0xb8, 60, 0, 0, 0, 0x90]);
        assert_eq!(replacement(Kind::SimRate, 0)[1..5], 1000u32.to_le_bytes());
        assert!(sites(None).is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn frame_rate_sites_are_changed_together() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, VirtualAlloc, VirtualFree, VirtualProtect};
        let site = |at: usize, kind: Kind, bytes: &[u8]| Site {
            at,
            kind,
            len: bytes.len(),
            digest: arden_pack::Digest::Full(*blake3::hash(bytes).as_bytes()),
        };
        // SAFETY: fresh memory of our own, written and run inside it.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!place.is_null());
            // Windows of bytes of our own (int3s): one as expected, one that differs.
            let across_pages = 0xffe;
            let bytes: Vec<u8> = (0..56).map(|n| if n % 7 == 0 { 0x90 } else { 0xcc }).collect();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), place.add(across_pages), bytes.len());
            let mut other = bytes.clone();
            other[2] = 0x14;
            std::ptr::copy_nonoverlapping(other.as_ptr(), place.add(0x200), other.len());
            // The simulation's rate as a function: 20 bytes, then vcvtsi2ss
            // xmm0, xmm0, rax and ret; the replacement jumps over the 20.
            let mut sim = vec![0xcc_u8; 20];
            sim.extend([0xc4, 0xe1, 0xfa, 0x2a, 0xc0]);
            let mut f = sim.clone();
            f.push(0xc3);
            std::ptr::copy_nonoverlapping(f.as_ptr(), place.add(0x300), f.len());
            let mine = [
                site(across_pages, Kind::Load, &bytes),
                Site { at: 0x200, ..site(0x200, Kind::Load, &bytes) },
                site(0x300, Kind::SimRate, &sim),
                site(0xfff0, Kind::Load, &bytes),
            ];
            let mut old = 0;
            assert_ne!(VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
            assert_ne!(VirtualProtect(place.add(0x1000).cast(), 0x1000, PAGE_READONLY, &mut old), 0);
            let done = apply(place as usize, 0x10000, 60, &mine);
            assert_eq!(done[..3], [Patched::Withheld, Patched::Differs, Patched::Withheld]);
            assert!(matches!(done[3], Patched::Failed(_)));
            assert_eq!(std::slice::from_raw_parts(place.add(across_pages), bytes.len()), bytes);
            assert_eq!(std::slice::from_raw_parts(place.add(0x300), sim.len()), sim);
            let done = apply(place as usize, 0x10000, 60, &[mine[0], mine[2]]);
            assert_eq!(done, [Patched::Done; 2]);
            let after = std::slice::from_raw_parts(place.add(across_pages), bytes.len());
            assert_eq!(after[..6], replacement(Kind::Load, 60)[..]);
            assert_eq!(after[6..], bytes[6..]);
            assert_eq!(std::slice::from_raw_parts(place.add(0x200), other.len()), &other[..]);
            let rate: extern "system" fn() -> f32 = std::mem::transmute(place.add(0x300));
            assert_eq!(rate(), 60.0);
            for (offset, protection) in [(0, PAGE_EXECUTE_READ), (0x1000, PAGE_READONLY)] {
                assert_ne!(VirtualProtect(place.add(offset).cast(), 1, PAGE_EXECUTE_READWRITE, &mut old), 0);
                assert_eq!(old, protection);
            }
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }
}

