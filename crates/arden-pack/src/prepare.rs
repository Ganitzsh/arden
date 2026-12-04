//! A pack plugin's work on the image before it is mapped: what the player
//! asks of the title that only the title's own code can give, made by
//! writing into its image (the output size it lays its UI out for, the path
//! its upscaler takes, its memory budgets). Called by `arden run` once per
//! thing asked, through the plugin's second export, [`EXPORT`]:
//!
//! ```c
//! int32_t arden_pack_prepare(const ArdenPackPrepareApi *api, const ArdenPackAsk *ask,
//!                              ArdenPackAnswer *answer, uint8_t *why, size_t why_len);
//! // 0: done; otherwise refused, `why` (UTF-8, NUL-terminated) says why
//! ```
//!
//! The image is the copy the layer prepares (the file's layout: an rva is
//! turned into a file offset by [`Api::bytes`]). The plugin checks what it
//! writes over before it writes ([`Api::matches`], against the hashes it
//! keeps of the stock bytes) and refuses a build it does not know: the
//! layer keeps the patched copy in a folder of its own per thing asked,
//! named by the layer, so a copy is never taken for another.
//!
//! A plugin without the export, or no plugin, offers none of it: the layer
//! says so and runs the title as it is.

use std::cell::Cell;

use crate::{Digest, Pack};

/// The plugin's export.
pub const EXPORT: &[u8] = b"arden_pack_prepare\0";

/// [`Api::version`]: raised when a field is added (at the end) or changes.
pub const VERSION: u32 = 1;

/// What is asked ([`Ask::op`]).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// An output of [`Ask::width`] by [`Ask::height`] instead of the console's
    /// (`ARDEN_NATIVE_1440P=1`); with [`Ask::render_1080p`] the scene at
    /// 1920x1080 under it. Answers the scene's size.
    Output = 1,
    /// The title's own upscaler path with the scene at [`Ask::scale`] of the
    /// output, its quality mode [`Ask::upscaler_mode`] (for DLSS or FSR to take
    /// its dispatches over).
    Upscaler = 2,
    /// The title's own temporal pass every time (`ARDEN_RENDERER_TEMPORAL=1`).
    Temporal = 3,
    /// The scene at the output's size, no upscaler (`ARDEN_NATIVE_4K=1`).
    NativeScene = 4,
    /// A render-target heap of [`Ask::amount`] bytes. Answers the stock size.
    RtHeap = 5,
    /// A scene pool of [`Ask::amount`] units of 64 KiB. Answers the stock
    /// size and, in [`Answer::value`], where its new array is.
    ScenePool = 6,
}

impl Op {
    pub fn name(self) -> &'static str {
        match self {
            Op::Output => "the output size",
            Op::Upscaler => "the title's upscaler path",
            Op::Temporal => "the title's temporal pass",
            Op::NativeScene => "the full-size scene",
            Op::RtHeap => "the render-target heap",
            Op::ScenePool => "the scene pool",
        }
    }
}

/// What the player asked (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ask {
    pub op: u32,
    /// [`Op::Output`]: the output's size.
    pub width: u32,
    pub height: u32,
    /// [`Op::Output`]: 1 for a 1920x1080 scene.
    pub render_1080p: u32,
    /// [`Op::Upscaler`]: the FidelityFX quality mode's number, and the
    /// scene's scale of the output. `upscaler_quality` is 1 for the mode
    /// the title's own scale already is (quality, 2/3).
    pub upscaler_mode: u32,
    pub upscaler_quality: u32,
    pub scale: f32,
    /// [`Op::RtHeap`]: bytes; [`Op::ScenePool`]: units.
    pub amount: u64,
}

/// What the plugin answers (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Answer {
    /// [`Op::Output`]: the scene's size.
    pub width: u32,
    pub height: u32,
    /// [`Op::ScenePool`]: the rva of what was added.
    pub value: u64,
    /// [`Op::RtHeap`], [`Op::ScenePool`]: the stock size in MB, for the
    /// line the layer prints.
    pub stock_mb: u64,
}

/// What the layer offers the plugin during the call (`#[repr(C)]`).
#[repr(C)]
pub struct Api {
    /// `size_of::<Api>()`.
    pub size: u32,
    pub version: u32,
    /// The executable's BLAKE3.
    pub build: [u8; 32],
    /// The pack's folder, UTF-16, ending in a 0.
    pub pack_dir: *const u16,
    /// Writes a line to the layer's log: `level` 0 info, 1 warning, 2 error; `text` UTF-8.
    pub log: unsafe extern "C" fn(level: u32, text: *const u8, len: usize),
    /// The rva of the pack's first place of a name (UTF-8): 0, or 1 when there is none.
    pub place: unsafe extern "C" fn(name: *const u8, len: usize, rva: *mut u32) -> i32,
    /// `len` bytes of the image at `rva`, to read and write during this call:
    /// 0 and the pointer, 2 when the file does not hold them.
    pub bytes: unsafe extern "C" fn(rva: u32, len: u32, out: *mut *mut u8) -> i32,
    /// Whether the `len` bytes at `rva` hash to `digest` (`n` bytes: 8, a
    /// BLAKE3-64 as a little-endian number, or 32, a BLAKE3-256): 0 they do,
    /// 1 they differ, 2 the file does not hold them or `n` is neither.
    pub matches: unsafe extern "C" fn(rva: u32, len: u32, digest: *const u8, n: usize) -> i32,
    /// Adds an uninitialised read-write section of at least `size` bytes
    /// after the image's last one, named by the 8 bytes at `name`: 0 and its
    /// rva, 1 refused (the reason is logged).
    pub add_section: unsafe extern "C" fn(name: *const u8, size: usize, rva: *mut u32) -> i32,
}

/// The image being prepared, as the layer hands it over.
pub trait Image {
    /// `len` bytes at `rva`, if the file holds them.
    fn bytes(&mut self, rva: u32, len: usize) -> Option<&mut [u8]>;
    /// Adds a section ([`Api::add_section`]).
    fn add_section(&mut self, name: &[u8; 8], size: usize) -> Result<u32, String>;
}

thread_local! {
    /// The image and the pack of the call under way on this thread.
    static NOW: Cell<Option<(*mut (dyn Image + 'static), &'static Pack)>> = const { Cell::new(None) };
}

/// Runs `f` on the image of the call under way, if there is one.
fn with_image<T>(f: impl FnOnce(&mut dyn Image) -> T) -> Option<T> {
    let (image, _) = NOW.get()?;
    // SAFETY: set by `prepare` for the length of its call into the plugin,
    // from a `&mut` it holds and lends to nothing else meanwhile.
    Some(f(unsafe { &mut *image }))
}

unsafe extern "C" fn place(name: *const u8, len: usize, rva: *mut u32) -> i32 {
    let Some((_, pack)) = NOW.get() else { return 1 };
    if name.is_null() || rva.is_null() {
        return 1;
    }
    // SAFETY: the plugin gives `len` bytes at `name`.
    let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(name, len) });
    match pack.place(&name) {
        Some(p) => {
            // SAFETY: the plugin's out pointer.
            unsafe { *rva = p.rva };
            0
        }
        None => 1,
    }
}

unsafe extern "C" fn bytes(rva: u32, len: u32, out: *mut *mut u8) -> i32 {
    if out.is_null() {
        return 2;
    }
    match with_image(|image| image.bytes(rva, len as usize).map(|b| b.as_mut_ptr())).flatten() {
        Some(p) => {
            // SAFETY: the plugin's out pointer.
            unsafe { *out = p };
            0
        }
        None => 2,
    }
}

unsafe extern "C" fn matches(rva: u32, len: u32, digest: *const u8, n: usize) -> i32 {
    if digest.is_null() {
        return 2;
    }
    // SAFETY: the plugin gives `n` bytes at `digest`.
    let given = unsafe { std::slice::from_raw_parts(digest, n) };
    let digest = match n {
        8 => Digest::Short(u64::from_le_bytes(given.try_into().unwrap_or_default())),
        32 => Digest::Full(given.try_into().unwrap_or_default()),
        _ => return 2,
    };
    match with_image(|image| image.bytes(rva, len as usize).map(|b| digest.matches(b))).flatten() {
        Some(true) => 0,
        Some(false) => 1,
        None => 2,
    }
}

unsafe extern "C" fn add_section(name: *const u8, size: usize, rva: *mut u32) -> i32 {
    if name.is_null() || rva.is_null() {
        return 1;
    }
    let mut eight = [0u8; 8];
    // SAFETY: the plugin gives 8 bytes at `name`.
    eight.copy_from_slice(unsafe { std::slice::from_raw_parts(name, 8) });
    match with_image(|image| image.add_section(&eight, size)) {
        Some(Ok(at)) => {
            // SAFETY: the plugin's out pointer.
            unsafe { *rva = at };
            0
        }
        Some(Err(why)) => {
            tracing::warn!(target: "pack-plugin", "a section was not added: {why}");
            1
        }
        None => 1,
    }
}

/// Asks the pack's plugin for `ask` on `image`: `None` when the pack offers
/// no such work (no plugin, or one without [`EXPORT`]), otherwise what it
/// answered or why it refused.
///
/// # Safety
/// Nothing runs the image's code (it is not mapped yet).
pub unsafe fn prepare(pack: &'static Pack, image: &mut dyn Image, build: [u8; 32], ask: &Ask) -> Option<Result<Answer, String>> {
    let entry = match crate::plugin::export(pack, EXPORT) {
        Ok(Some(entry)) => entry,
        Ok(None) => return None,
        Err(why) => return Some(Err(why)),
    };
    type Entry = unsafe extern "C" fn(*const Api, *const Ask, *mut Answer, *mut u8, usize) -> i32;
    // SAFETY: the export's documented signature.
    let entry: Entry = unsafe { std::mem::transmute(entry) };
    let dir: Vec<u16> = pack.dir().as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
    let api = Api {
        size: size_of::<Api>() as u32,
        version: VERSION,
        build,
        pack_dir: dir.as_ptr(),
        log: crate::plugin::log,
        place,
        bytes,
        matches,
        add_section,
    };
    let mut answer = Answer::default();
    let mut why = [0u8; 512];
    // SAFETY: only for the call below, cleared after it (`image` outlives it);
    // the lifetime is erased to keep it in the thread-local.
    let erased: *mut (dyn Image + 'static) = unsafe { std::mem::transmute::<*mut dyn Image, *mut (dyn Image + 'static)>(image) };
    NOW.set(Some((erased, pack)));
    // SAFETY: every pointer outlives the call; the plugin keeps none past it.
    let code = unsafe { entry(&api, ask, &mut answer, why.as_mut_ptr(), why.len()) };
    NOW.set(None);
    if code == 0 {
        return Some(Ok(answer));
    }
    let end = why.iter().position(|&b| b == 0).unwrap_or(why.len());
    let why = String::from_utf8_lossy(&why[..end]).into_owned();
    Some(Err(if why.is_empty() { format!("the plugin refused (code {code})") } else { why }))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Plain(Vec<u8>);

    impl Image for Plain {
        fn bytes(&mut self, rva: u32, len: usize) -> Option<&mut [u8]> {
            self.0.get_mut(rva as usize..rva as usize + len)
        }
        fn add_section(&mut self, _: &[u8; 8], size: usize) -> Result<u32, String> {
            let at = self.0.len() as u32;
            self.0.resize(self.0.len() + size, 0);
            Ok(at)
        }
    }

    fn pack() -> &'static Pack {
        let text = format!(
            "[pack]\nformat = 1\nlabel = \"t\"\nbuilds = [\"{}\"]\n[places]\n\"a\" = {{ rva = 0x10 }}\n",
            "0".repeat(63) + "1"
        );
        Box::leak(Box::new(Pack::parse(&text, std::path::Path::new("t.toml")).unwrap()))
    }

    /// The callbacks see the image and pack of the call under way, and nothing outside one.
    #[test]
    fn callbacks_work_on_the_image_lent() {
        let mut image = Plain((0..32).collect());
        let mut out = std::ptr::null_mut();
        // SAFETY: test callbacks with our own pointers.
        unsafe {
            assert_eq!(bytes(0, 4, &mut out), 2, "no call under way");
            let erased: *mut (dyn Image + 'static) = std::mem::transmute::<*mut dyn Image, *mut (dyn Image + 'static)>(&mut image as &mut dyn Image);
            NOW.set(Some((erased, pack())));
            assert_eq!(bytes(4, 4, &mut out), 0);
            *out = 0xaa;
            assert_eq!(bytes(30, 4, &mut out), 2);
            let short = Digest::short_of(&[0xaa, 5, 6, 7]).to_le_bytes();
            assert_eq!(matches(4, 4, short.as_ptr(), 8), 0);
            assert_eq!(matches(5, 4, short.as_ptr(), 8), 1);
            let full = *blake3::hash(&[0xaa, 5, 6, 7]).as_bytes();
            assert_eq!(matches(4, 4, full.as_ptr(), 32), 0);
            assert_eq!(matches(4, 4, full.as_ptr(), 7), 2);
            let mut rva = 0;
            assert_eq!(place(b"a".as_ptr(), 1, &mut rva), 0);
            assert_eq!(rva, 0x10);
            assert_eq!(place(b"b".as_ptr(), 1, &mut rva), 1);
            assert_eq!(add_section(b"newsect.".as_ptr(), 16, &mut rva), 0);
            assert_eq!(rva, 32);
            NOW.set(None);
        }
        assert_eq!(image.0[4], 0xaa);
        assert_eq!(image.0.len(), 48);
    }
}
