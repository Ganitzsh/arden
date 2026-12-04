//! The output size asked of a title whose pack can change it
//! (`ARDEN_NATIVE_1440P=1`; `arden_pack::prepare::Op::Output`): the
//! layer picks the size, the pack's plugin writes it into the title.
//!
//! `ARDEN_NATIVE_SIZE=WxH` asks for one (1280..=7680 by 720..=4320,
//! multiples of 8). Otherwise it is 2560x1440, or with
//! `ARDEN_NATIVE_WIDE=1` the shape of the main monitor at 1440 lines
//! (3440x1440 on 21:9, 5120x1440 on 32:9), so a title that follows it draws
//! a picture of the monitor's shape and nothing is stretched or boxed. A
//! monitor with fewer lines, or taller than 16:9, gets 2560x1440: on the
//! title this was made for, smaller targets than its UI pool was sized for
//! stopped every start (see [`for_monitor`]).
//!
//! (Ported from DexNom's fork, DexNom's fork, `apps/arden/src/native_1440p.rs`,
//! GPL-3.0-or-later: its size choice; the title's part is the pack's.)

/// The output size (see the module's doc).
pub(super) fn size() -> (u32, u32) {
    static SIZE: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        let asked = std::env::var("ARDEN_NATIVE_SIZE").ok().and_then(|v| {
            let (w, h) = v.trim().split_once(['x', 'X'])?;
            Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
        });
        match asked {
            Some(size) if usable(size) => size,
            // The monitor's shape only with ARDEN_NATIVE_WIDE=1: a wider
            // output (3440x1440) broke the picture past 2560 columns on the
            // title this was made for (its upscaler and window stayed 2560
            // wide; six reports).
            _ if std::env::var("ARDEN_NATIVE_WIDE").as_deref() == Ok("1") => {
                monitor_size().map_or(DEFAULT, for_monitor)
            }
            _ => DEFAULT,
        }
    })
}

/// The output size before this was settable, and still the one for 16:9.
const DEFAULT: (u32, u32) = (2560, 1440);

fn usable((w, h): (u32, u32)) -> bool {
    (1280..=7680).contains(&w) && (720..=4320).contains(&h) && w % 8 == 0 && h % 8 == 0
}

/// The output size for a monitor of `w` by `h` pixels (see [`size`]).
fn for_monitor((w, h): (u32, u32)) -> (u32, u32) {
    if w == 0 || h == 0 {
        return DEFAULT;
    }
    // 16:9 within 1%: as before.
    if (u64::from(w) * 9).abs_diff(u64::from(h) * 16) * 100 <= u64::from(h) * 16 {
        return DEFAULT;
    }
    // Only a wider monitor with room for 1440 lines keeps its shape. Below
    // 1440 lines (1920x1200, 2560x1080, 3840x1080, or a scaled ultrawide:
    // 5120x1440 at 125% reads 4096x1152) and on taller shapes (2560x1600),
    // the title this was made for made smaller UI targets than the 2560x1440
    // ones its UI pool was sized for, and stopped at its own check every start.
    if h < DEFAULT.1 || u64::from(w) * 9 < u64::from(h) * 16 {
        return DEFAULT;
    }
    let height = h.min(DEFAULT.1) / 8 * 8;
    let width = (u64::from(height) * u64::from(w) / u64::from(h)) as u32 / 8 * 8;
    let size = (width.min(7680), height);
    if usable(size) { size } else { DEFAULT }
}

/// The main monitor's size in pixels.
#[cfg(windows)]
fn monitor_size() -> Option<(u32, u32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
    // SAFETY: plain queries. (The process is not DPI aware yet, so a scaled
    // desktop reports its scaled size; the shape is what counts here.)
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?))
}

#[cfg(not(windows))]
fn monitor_size() -> Option<(u32, u32)> {
    None
}

pub(super) fn width() -> u32 {
    size().0
}
pub(super) fn height() -> u32 {
    size().1
}

/// The image `arden run` prepares, lent to a pack's plugin
/// (`arden_pack::prepare::Image`).
pub(super) struct Lent<'a>(pub(super) &'a mut arden_loader::PreparedImage);

impl arden_pack::prepare::Image for Lent<'_> {
    fn bytes(&mut self, rva: u32, len: usize) -> Option<&mut [u8]> {
        let offset = self.0.info.rva_to_file_offset(rva)? as usize;
        self.0.bytes.get_mut(offset..offset.checked_add(len)?)
    }

    fn add_section(&mut self, name: &[u8; 8], size: usize) -> Result<u32, String> {
        self.0.add_section(name, size).map_err(|e| format!("{e:#}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_follows_the_monitor_shape() {
        assert_eq!(for_monitor((1920, 1080)), (2560, 1440));
        assert_eq!(for_monitor((3840, 2160)), (2560, 1440));
        assert_eq!(for_monitor((3440, 1440)), (3440, 1440));
        assert_eq!(for_monitor((5120, 1440)), (5120, 1440));
        assert_eq!(for_monitor((5120, 2160)), (3408, 1440));
        assert_eq!(for_monitor((3840, 1820)), (3032, 1440));
        assert_eq!(for_monitor((0, 0)), (2560, 1440));
        // Below 1440 lines or taller than 16:9: 2560x1440, which starts.
        assert_eq!(for_monitor((2560, 1080)), (2560, 1440));
        assert_eq!(for_monitor((3840, 1080)), (2560, 1440));
        assert_eq!(for_monitor((4096, 1152)), (2560, 1440));
        assert_eq!(for_monitor((2752, 1152)), (2560, 1440));
        assert_eq!(for_monitor((1920, 1200)), (2560, 1440));
        assert_eq!(for_monitor((2560, 1600)), (2560, 1440));
        assert_eq!(for_monitor((3840, 2400)), (2560, 1440));
    }
}
