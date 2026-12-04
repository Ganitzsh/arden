//! A pack's plugin: a DLL beside the pack (`[plugin] dll`), for work a table
//! of places cannot say. Loaded after the image is mapped and bound and the
//! layer's own changes are in, before the title's entry runs, on the thread
//! that starts it; called once through its export [`EXPORT`]:
//!
//! ```c
//! int32_t arden_pack_plugin(const ArdenPackApi *api); // 0: fine
//! ```
//!
//! [`Api`] is what the layer offers it. A plugin is told where the image is,
//! instead of searching the process for it as the mods of
//! `%LOCALAPPDATA%\arden\mods` do, and its
//! writes into the title's code go through [`Api::patch`], which checks the
//! window's hash before writing, as the pack's own patches are checked. It
//! may start threads of its own and keep files of its own, as a mod does.
//! It is loaded only with its pack, so only for the build it was made for.
//!
//! A plugin may also hook the title's code for the run ([`Hooks`]: a routine's
//! entry, a call), take the host's input as the layer reads it
//! ([`Api::input`]), and tell the layer where the title is ([`Api::title_input`]:
//! in a menu, on its map, in a vehicle), which the layer's input then follows.
//! Hooks name the pack's places: a hooked routine's first bytes are the
//! place's window, checked by its digest (and by `arden pack check`), never
//! given.
//!
//! A plugin may also offer work on the image before it is mapped, through a
//! second export (`crate::prepare`); either export may be left out.

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::{Digest, Pack, Window};

/// The plugin's export.
pub const EXPORT: &[u8] = b"arden_pack_plugin\0";

/// [`Api::version`]: raised when a field is added (at the end) or changes.
/// 2: [`Api::hooks`], [`Api::input`], [`Api::title_input`].
pub const VERSION: u32 = 2;

/// The general registers as a hook's thunk saved them, lowest address first;
/// `ret` is the return address on the stack, which the hook may change (the
/// layer's `arden_loader::callhook::Regs`, field for field).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);
/// Called when a function whose return address was set to an
/// [`Hooks::after_stub`] returns: its `rax`, and the slot to write the real
/// return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Hooks into the title's code (`#[repr(C)]`), for the whole run, at the
/// pack's places (names in UTF-8). Each answers 0 when done, 1 when the code
/// there differs from the place's window, 2 when there is no such place (or it
/// has no window where one is needed) or it lies outside the image, 3 when the
/// layer could not (it logs why).
#[repr(C)]
pub struct Hooks {
    /// `size_of::<Hooks>()`.
    pub size: u32,
    /// `before` runs each time the routine at the place is entered; the
    /// place's window is its first bytes (at least 5, whole instructions, none
    /// jumped into), which the layer moves into the hook itself.
    pub hook_entry: unsafe extern "C" fn(place: *const u8, len: usize, before: Before) -> i32,
    /// `before` runs each time the call at the place `site` to the routine at
    /// the place `target` is made (the call is checked to be that one).
    pub redirect_call:
        unsafe extern "C" fn(site: *const u8, site_len: usize, target: *const u8, target_len: usize, before: Before) -> i32,
    /// The address of a stub that calls `after` (one per `after`, made once): a
    /// `before` puts it in `Regs::ret` and the real return address in a list
    /// of its own. 0 when there is no room near the image for one.
    pub after_stub: unsafe extern "C" fn(after: After) -> usize,
    /// Whether the code at the place is its window's (0), differs (1), or there
    /// is no such window (2): for code a plugin reads or calls without hooking.
    pub matches: unsafe extern "C" fn(place: *const u8, len: usize) -> i32,
}

/// What the layer offers a plugin (`#[repr(C)]`; a C header would mirror it
/// field by field).
#[repr(C)]
pub struct Api {
    /// `size_of::<Api>()`.
    pub size: u32,
    pub version: u32,
    /// The mapped image's first byte and its size.
    pub image_base: usize,
    pub image_size: usize,
    /// The executable's BLAKE3.
    pub build: [u8; 32],
    /// The pack's folder, UTF-16, ending in a 0.
    pub pack_dir: *const u16,
    /// Writes a line to the layer's log: `level` 0 info, 1 warning, 2 error; `text` UTF-8.
    pub log: unsafe extern "C" fn(level: u32, text: *const u8, len: usize),
    /// The rva of the pack's first place of a name (UTF-8): 0, or 1 when there is none.
    pub place: unsafe extern "C" fn(name: *const u8, len: usize, rva: *mut u32) -> i32,
    /// Writes `n` bytes at `rva` once the `len` bytes there hash to `digest`
    /// (BLAKE3-64): 0 written, 1 the window differs, 2 outside the image or
    /// longer than the window, 3 Windows would not make it writable.
    pub patch: unsafe extern "C" fn(rva: u32, len: u32, digest: u64, bytes: *const u8, n: usize) -> i32,
    /// From version 2: hooks into the title's code ([`Hooks`]); the layer's for the run, so a
    /// plugin may keep the pointer.
    pub hooks: *const Hooks,
    /// From version 2: the host's input as the layer reads it (`arden_hle::title_input::Input`,
    /// `#[repr(C)]`, its first field its size); the layer's for the run.
    pub input: *const c_void,
    /// From version 2: where the title is, for the plugin to fill
    /// (`arden_hle::title_input::TitleInput`, `#[repr(C)]`, its size set): its functions are
    /// called from any thread while the title runs. Copied by the layer after the call.
    pub title_input: *mut c_void,
}

/// The image and pack the callbacks work on.
struct Run {
    base: usize,
    size: usize,
    pack: &'static Pack,
}

static RUN: OnceLock<Run> = OnceLock::new();

pub(crate) unsafe extern "C" fn log(level: u32, text: *const u8, len: usize) {
    if text.is_null() {
        return;
    }
    // SAFETY: the plugin gives `len` bytes at `text`.
    let bytes = unsafe { std::slice::from_raw_parts(text, len) };
    let text = String::from_utf8_lossy(bytes);
    match level {
        0 => tracing::info!(target: "pack-plugin", "{text}"),
        1 => tracing::warn!(target: "pack-plugin", "{text}"),
        _ => tracing::error!(target: "pack-plugin", "{text}"),
    }
    eprintln!("pack plugin    {text}");
}

unsafe extern "C" fn place(name: *const u8, len: usize, rva: *mut u32) -> i32 {
    let Some(run) = RUN.get() else { return 1 };
    if name.is_null() || rva.is_null() {
        return 1;
    }
    // SAFETY: the plugin gives `len` bytes at `name`.
    let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, len) });
    match run.pack.place(&name) {
        Some(p) => {
            // SAFETY: the plugin's out pointer.
            unsafe { *rva = p.rva };
            0
        }
        None => 1,
    }
}

unsafe extern "C" fn patch(rva: u32, len: u32, digest: u64, bytes: *const u8, n: usize) -> i32 {
    let Some(run) = RUN.get() else { return 2 };
    if bytes.is_null() {
        return 2;
    }
    // SAFETY: the plugin gives `n` bytes at `bytes`.
    let new = unsafe { std::slice::from_raw_parts(bytes, n) };
    // SAFETY: `run` is the mapped image, and only the plugin's thread runs
    // code of it yet (the title has not started).
    unsafe { write_checked(run.base, run.size, Window { rva, len, digest: Digest::Short(digest) }, 0, new) }
}

/// Writes `new` at `at` bytes into `window` of the mapped image (`base`,
/// `size`) once its bytes hash to the window's digest: 0 written, 1 the
/// window differs, 2 outside the image or longer than the window, 3
/// Windows would not make it writable.
///
/// # Safety
/// The image is mapped at `base` and no thread runs the window's code.
pub unsafe fn write_checked(base: usize, size: usize, window: Window, at: u32, new: &[u8]) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(range) = window.in_image(size) else { return 2 };
    if new.is_empty() || at as usize + new.len() > window.len as usize {
        return 2;
    }
    // SAFETY: inside the mapped image (checked).
    let there = unsafe { std::slice::from_raw_parts((base + range.start) as *const u8, range.len()) };
    if !window.matches(there) {
        return 1;
    }
    let to = base + range.start + at as usize;
    let mut old = 0;
    // SAFETY: inside the image; its protection is put back below.
    if unsafe { VirtualProtect(to as *const c_void, new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return 3;
    }
    // SAFETY: made writable above; no thread runs this code.
    unsafe { std::ptr::copy_nonoverlapping(new.as_ptr(), to as *mut u8, new.len()) };
    let mut ignored = 0;
    // SAFETY: as above.
    unsafe {
        VirtualProtect(to as *const c_void, new.len(), old, &mut ignored);
        FlushInstructionCache(GetCurrentProcess(), to as *const c_void, new.len());
    }
    0
}

/// The pack's plugin's export `name` (NUL-terminated): `None` without a
/// plugin or without that export; the DLL is loaded the first time and stays.
pub(crate) fn export(pack: &Pack, name: &[u8]) -> Result<Option<unsafe extern "system" fn() -> isize>, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    static MODULE: OnceLock<Result<usize, String>> = OnceLock::new();
    let Some(plugin) = pack.plugin.as_ref() else { return Ok(None) };
    let path = pack.dir().join(&plugin.dll);
    let module = MODULE.get_or_init(|| {
        let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            Err(format!("{} did not load (Windows error {})", path.display(), std::io::Error::last_os_error()))
        } else {
            Ok(module as usize)
        }
    });
    let module = module.clone()?;
    // SAFETY: a loaded module and a NUL-terminated name.
    Ok(unsafe { GetProcAddress(module as _, name.as_ptr()) })
}

/// Loads the pack's plugin, if it has one, and calls it: what it answered,
/// or why it was not called. `None` without a plugin, or with one that
/// leaves this export out.
///
/// # Safety
/// The image is mapped at `base` (`size` bytes), bound, and none of its code
/// runs yet; called once. `input` lives for the run; `title_input` for the call.
pub unsafe fn run(
    pack: &'static Pack,
    base: usize,
    size: usize,
    build: [u8; 32],
    hooks: &'static Hooks,
    input: *const c_void,
    title_input: *mut c_void,
) -> Option<Result<i32, String>> {
    let entry = match export(pack, EXPORT) {
        Ok(Some(entry)) => entry,
        Ok(None) => return None,
        Err(why) => return Some(Err(why)),
    };
    if RUN.set(Run { base, size, pack }).is_err() {
        return Some(Err("a plugin was run already".into()));
    }
    // SAFETY: the export's documented signature.
    let entry: unsafe extern "C" fn(*const Api) -> i32 = unsafe { std::mem::transmute(entry) };
    let dir: Vec<u16> = pack.dir().as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
    let api = Api {
        size: size_of::<Api>() as u32,
        version: VERSION,
        image_base: base,
        image_size: size,
        build,
        pack_dir: dir.as_ptr(),
        log,
        place,
        patch,
        hooks,
        input,
        title_input,
    };
    // SAFETY: `api` and `dir` outlive the call; the plugin keeps no pointer
    // into them past it (it is told so: copy what you need).
    Some(Ok(unsafe { entry(&api) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checked write into memory of our own, as into an image.
    #[test]
    fn writes_only_where_the_window_is_the_recorded_one() {
        let mut image = vec![0x90u8; 64];
        image[16..20].copy_from_slice(&[1, 2, 3, 4]);
        let base = image.as_mut_ptr() as usize;
        let digest = Digest::Short(Digest::short_of(&[1, 2, 3, 4]));
        let window = Window { rva: 16, len: 4, digest };
        // SAFETY: our own buffer stands for the image; no code runs in it.
        unsafe {
            assert_eq!(write_checked(base, 64, window, 1, &[9, 9]), 0);
            assert_eq!(write_checked(base, 64, window, 0, &[7]), 1, "the window has changed");
            assert_eq!(write_checked(base, 64, Window { rva: 62, len: 4, digest }, 0, &[7]), 2);
            assert_eq!(write_checked(base, 64, Window { rva: 0, len: 4, digest }, 3, &[7, 7]), 2);
        }
        assert_eq!(&image[16..20], &[1, 9, 9, 4]);
    }
}
