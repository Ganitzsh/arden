//! What the title's own input state is, as its title pack's plugin reads it from the title,
//! and what the layer's input offers the plugin for that work.
//!
//! The layer's input (`gameinput`) turns the host's mouse, keyboard and pads into the console's
//! readings. Some of it depends on where the title is: in a menu or paused, on its map, in its
//! radial wheel, in a vehicle's seat; and some of it is better done in the title's own code (a
//! mouse camera at one count a step instead of a stick, the map dragged and zoomed under the
//! cursor, a menu's item under the pointer). Both are the title's, so both are its pack's: the
//! plugin hooks the title's code with the layer's hook entries (`arden_pack::plugin::Hooks`),
//! takes the host's input through [`INPUT`], and reports where the title is through a
//! [`TitleInput`] the layer keeps ([`set`]). Without a plugin, or for what it leaves out, the
//! title is on foot, in no menu, on no map and in no wheel, and has no clock: what any title
//! without such a plugin gets.
//!
//! Vehicle camera auto-centring is the layer's setting (`ARDEN_VEHICLE_AUTO_CENTER=1` keeps the
//! title's, F8 toggles it, F1 shows it); a plugin asks for it through [`INPUT`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

use crate::modules::gameinput;

/// The player's seat as the title's plugin reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeatKind {
    #[default]
    None,
    Driver,
    Pilot,
    Passenger,
}

/// A drag step of the mouse on the title's map, as [`Input::take_map_drag_step`] gives it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MapDragStep {
    pub prev_norm: [f32; 2],
    pub cur_norm: [f32; 2],
    pub dx_px: i32,
    pub dy_px: i32,
}

/// What the layer's input offers a plugin (`#[repr(C)]`, given to it as
/// `arden_pack::plugin::Api::input`; a plugin mirrors it field by field). Each function may be
/// called from any thread, at any time while the title runs.
#[repr(C)]
pub struct Input {
    /// `size_of::<Input>()`.
    pub size: u32,
    /// Whether the mouse drives the title's camera natively (`ARDEN_NATIVE_MOUSE`, on unless 0).
    pub native_mouse_enabled: extern "C" fn() -> bool,
    /// Whether the mouse points in menus.
    pub menu_mouse_enabled: extern "C" fn() -> bool,
    /// The camera's sensitivity and whether its pitch is inverted.
    pub mouse_sensitivity: extern "C" fn() -> f32,
    pub mouse_invert_y: extern "C" fn() -> bool,
    /// The map drag's sensitivity, whether it is inverted, and whether a drag is under way.
    pub map_drag_sensitivity: extern "C" fn() -> f32,
    pub map_drag_invert: extern "C" fn() -> bool,
    pub is_map_dragging: extern "C" fn() -> bool,
    /// The pointer in the window, 0 to 1 each way.
    pub ui_cursor_norm: extern "C" fn(out: *mut [f32; 2]),
    /// Whether the map's own cursor follows the pointer, and setting it.
    pub map_mouse_cursor_active: extern "C" fn() -> bool,
    pub set_map_mouse_cursor_active: extern "C" fn(active: bool),
    /// The pointer if it moved since the last call (true), for menus and the map.
    pub take_menu_hover_cursor_if_moved: extern "C" fn(out: *mut [f32; 2]) -> bool,
    pub take_map_cursor_if_moved: extern "C" fn(out: *mut [f32; 2]) -> bool,
    /// The wheel's steps on the map since the last call.
    pub take_map_zoom_wheel_delta: extern "C" fn() -> i32,
    /// The map drag's step since the last call, if any (true).
    pub take_map_drag_step: extern "C" fn(out: *mut MapDragStep) -> bool,
    /// The mouse's counts since the last call for the title's look block at `block`.
    pub take_mouse_delta_for_block: extern "C" fn(block: usize, dx: *mut i32, dy: *mut i32),
    /// The layer's clock, in microseconds.
    pub monotonic_us: extern "C" fn() -> u64,
    /// Whether vehicle camera auto-centring is bypassed (the default).
    pub vehicle_auto_center_disabled: extern "C" fn() -> bool,
    /// Whether the layer's own settings menu (F1) is open: the title then gets no mouse.
    pub settings_menu_open: extern "C" fn() -> bool,
    /// Whether a title's own keyboard prompts are to picture the keys the keyboard's stand-in
    /// gamepad uses (the input path is the keyboard's, through that pad): a plugin that redraws
    /// a title's prompts does so only then.
    pub stock_key_prompts: extern "C" fn() -> bool,
    /// The virtual key that drives a gamepad control on the keyboard's stand-in gamepad, the
    /// control named as `arden_core::pad::PadControl` names it (`"LeftTrigger"`, any case;
    /// `name` UTF-8, `len` bytes): 0 for a name that is none.
    pub pad_key: extern "C" fn(name: *const u8, len: usize) -> u32,
    /// Writes `len` bytes at `at` of the title's memory, for a tool on a thread of its own:
    /// false, and the rest not written, where a page there is gone (the layer's safe copy;
    /// false too when it is off, `ARDEN_SAFE_COPY=0`: the tool then writes another way).
    pub put_title_bytes: extern "C" fn(at: usize, bytes: *const u8, len: usize) -> bool,
    /// Whether the title's input has started (where `ARDEN_KEYS` counts from).
    pub input_started: extern "C" fn() -> bool,
    /// The DirectStorage reads the title has asked for so far; their bytes in `bytes`.
    pub stream_reads: extern "C" fn(bytes: *mut u64) -> u64,
}

extern "C" fn native_mouse_enabled() -> bool {
    gameinput::native_mouse_enabled()
}
extern "C" fn menu_mouse_enabled() -> bool {
    gameinput::menu_mouse_enabled()
}
extern "C" fn mouse_sensitivity() -> f32 {
    gameinput::mouse_sensitivity()
}
extern "C" fn mouse_invert_y() -> bool {
    gameinput::mouse_invert_y()
}
extern "C" fn map_drag_sensitivity() -> f32 {
    gameinput::map_drag_sensitivity()
}
extern "C" fn map_drag_invert() -> bool {
    gameinput::map_drag_invert()
}
extern "C" fn is_map_dragging() -> bool {
    gameinput::is_map_dragging()
}
extern "C" fn ui_cursor_norm(out: *mut [f32; 2]) {
    if !out.is_null() {
        // SAFETY: the plugin's out pointer.
        unsafe { out.write(gameinput::ui_cursor_norm()) };
    }
}
extern "C" fn map_mouse_cursor_active() -> bool {
    gameinput::map_mouse_cursor_active()
}
extern "C" fn set_map_mouse_cursor_active(active: bool) {
    gameinput::set_map_mouse_cursor_active(active);
}
extern "C" fn take_menu_hover_cursor_if_moved(out: *mut [f32; 2]) -> bool {
    give(gameinput::take_menu_hover_cursor_if_moved(), out)
}
extern "C" fn take_map_cursor_if_moved(out: *mut [f32; 2]) -> bool {
    give(gameinput::take_map_cursor_if_moved(), out)
}
extern "C" fn take_map_zoom_wheel_delta() -> i32 {
    gameinput::take_map_zoom_wheel_delta()
}
extern "C" fn take_map_drag_step(out: *mut MapDragStep) -> bool {
    let step = gameinput::take_map_drag_step().map(|s| MapDragStep {
        prev_norm: s.prev_norm,
        cur_norm: s.cur_norm,
        dx_px: s.dx_px,
        dy_px: s.dy_px,
    });
    give(step, out)
}
extern "C" fn take_mouse_delta_for_block(block: usize, dx: *mut i32, dy: *mut i32) {
    let (x, y) = gameinput::take_mouse_delta_for_block(block);
    if !dx.is_null() && !dy.is_null() {
        // SAFETY: the plugin's out pointers.
        unsafe {
            dx.write(x);
            dy.write(y);
        }
    }
}
extern "C" fn monotonic_us() -> u64 {
    gameinput::monotonic_us()
}
extern "C" fn auto_center_disabled() -> bool {
    vehicle_auto_center_disabled()
}
extern "C" fn settings_menu_open() -> bool {
    arden_gpu::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
}
extern "C" fn stock_key_prompts() -> bool {
    gameinput::uses_stock_key_prompts()
}
extern "C" fn pad_key(name: *const u8, len: usize) -> u32 {
    if name.is_null() {
        return 0;
    }
    // SAFETY: the plugin's `len` bytes at `name`.
    let bytes = unsafe { std::slice::from_raw_parts(name, len) };
    pad_key_named(std::str::from_utf8(bytes).unwrap_or(""))
}

extern "C" fn put_title_bytes(at: usize, bytes: *const u8, len: usize) -> bool {
    if bytes.is_null() {
        return false;
    }
    // SAFETY: the plugin's `len` bytes at `bytes`.
    arden_gpu::put_title_bytes(at, unsafe { std::slice::from_raw_parts(bytes, len) })
}
extern "C" fn input_started() -> bool {
    gameinput::INPUT_STARTED.load(Ordering::Relaxed)
}
extern "C" fn stream_reads(bytes: *mut u64) -> u64 {
    let (reads, b) = crate::modules::dstorage::stream_reads();
    give(Some(b), bytes);
    reads
}

/// [`pad_key`] for a name.
fn pad_key_named(name: &str) -> u32 {
    use arden_core::pad::{PadControl, fallback_key};
    PadControl::ALL
        .iter()
        .find(|c| format!("{c:?}").eq_ignore_ascii_case(name.trim()))
        .map_or(0, |&c| u32::from(fallback_key(c)))
}

/// Writes `value` to `out` when there is one: whether there was.
fn give<T>(value: Option<T>, out: *mut T) -> bool {
    match value {
        Some(v) if !out.is_null() => {
            // SAFETY: the plugin's out pointer.
            unsafe { out.write(v) };
            true
        }
        _ => false,
    }
}

/// The layer's input for a plugin (see [`Input`]).
pub static INPUT: Input = Input {
    size: size_of::<Input>() as u32,
    native_mouse_enabled,
    menu_mouse_enabled,
    mouse_sensitivity,
    mouse_invert_y,
    map_drag_sensitivity,
    map_drag_invert,
    is_map_dragging,
    ui_cursor_norm,
    map_mouse_cursor_active,
    set_map_mouse_cursor_active,
    take_menu_hover_cursor_if_moved,
    take_map_cursor_if_moved,
    take_map_zoom_wheel_delta,
    take_map_drag_step,
    take_mouse_delta_for_block,
    monotonic_us,
    vehicle_auto_center_disabled: auto_center_disabled,
    settings_menu_open,
    stock_key_prompts,
    pad_key,
    put_title_bytes,
    input_started,
    stream_reads,
};

/// Where the title is, as its pack's plugin reads it (`#[repr(C)]`; given to the plugin to fill
/// as `arden_pack::plugin::Api::title_input`). A function left out (null) answers as a title
/// without a plugin would.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TitleInput {
    /// `size_of::<TitleInput>()`, set by the layer before the plugin fills the rest.
    pub size: u32,
    pub menu_or_paused: Option<extern "C" fn() -> bool>,
    pub map_active: Option<extern "C" fn() -> bool>,
    pub radial_wheel_active: Option<extern "C" fn() -> bool>,
    /// 0 on foot, 1 driving, 2 piloting an aircraft, 3 a passenger.
    pub vehicle_seat: Option<extern "C" fn() -> u32>,
    /// The title's simulation clock in milliseconds, when it has one to read (true).
    pub engine_time_ms: Option<extern "C" fn(out: *mut u32) -> bool>,
    /// Whether the plugin drags and zooms the title's map itself.
    pub map_drag_hook_active: Option<extern "C" fn() -> bool>,
    pub map_zoom_hook_active: Option<extern "C" fn() -> bool>,
}

static TABLE: OnceLock<TitleInput> = OnceLock::new();

/// Takes the table a plugin filled (once; later calls change nothing).
pub fn set(table: TitleInput) {
    let _ = TABLE.set(table);
}

type Flag = Option<extern "C" fn() -> bool>;

fn ask(table: Option<&TitleInput>, f: impl Fn(&TitleInput) -> Flag) -> bool {
    table.and_then(f).is_some_and(|f| f())
}

fn seat_of(table: Option<&TitleInput>) -> SeatKind {
    match table.and_then(|t| t.vehicle_seat).map_or(0, |f| f()) {
        1 => SeatKind::Driver,
        2 => SeatKind::Pilot,
        3 => SeatKind::Passenger,
        _ => SeatKind::None,
    }
}

fn clock_of(table: Option<&TitleInput>) -> Option<u32> {
    let f = table.and_then(|t| t.engine_time_ms)?;
    let mut ms = 0;
    f(&mut ms).then_some(ms)
}

/// Whether the title is in a menu or paused.
pub fn is_menu_or_paused() -> bool {
    ask(TABLE.get(), |t| t.menu_or_paused)
}

/// Whether the title's map is open.
pub fn is_map_active() -> bool {
    ask(TABLE.get(), |t| t.map_active)
}

/// Whether the title's radial wheel (weapons, equipment, radio) is open.
pub fn is_radial_wheel_active() -> bool {
    ask(TABLE.get(), |t| t.radial_wheel_active)
}

/// Whether the plugin drags the title's map itself.
pub fn map_drag_hook_active() -> bool {
    ask(TABLE.get(), |t| t.map_drag_hook_active)
}

/// Whether the plugin zooms the title's map itself.
pub fn map_zoom_hook_active() -> bool {
    ask(TABLE.get(), |t| t.map_zoom_hook_active)
}

/// The player's seat.
pub fn vehicle_seat() -> SeatKind {
    seat_of(TABLE.get())
}

/// The title's simulation clock in milliseconds, when its plugin reads one.
pub fn engine_time_ms() -> Option<u32> {
    clock_of(TABLE.get())
}

static AUTO_CENTER_DISABLED: LazyLock<AtomicBool> = LazyLock::new(|| AtomicBool::new(env_auto_center_disabled()));

fn env_auto_center_disabled() -> bool {
    std::env::var_os("ARDEN_VEHICLE_AUTO_CENTER").is_none_or(|v| v != "1")
}

/// Whether vehicle camera auto-centring is bypassed (the default).
pub fn vehicle_auto_center_disabled() -> bool {
    AUTO_CENTER_DISABLED.load(Ordering::Relaxed)
}

/// Reads `ARDEN_VEHICLE_AUTO_CENTER` again (when the F1 settings menu changes live settings).
pub fn sync_vehicle_auto_center_from_env() {
    AUTO_CENTER_DISABLED.store(env_auto_center_disabled(), Ordering::Relaxed);
}

/// Toggles the auto-centring bypass (F8) and keeps the environment as the F1 menu reads it:
/// the new `disabled` state (`true` = bypassed).
pub fn toggle_vehicle_auto_center() -> bool {
    let prev = AUTO_CENTER_DISABLED.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some(!v)).unwrap_or_else(|v| v);
    let disabled = !prev;
    // SAFETY: Windows environment block is synchronized by std's lock;
    // `menu.rs` and `sync_vehicle_auto_center_from_env` follow the same contract.
    unsafe {
        if disabled {
            std::env::remove_var("ARDEN_VEHICLE_AUTO_CENTER");
        } else {
            std::env::set_var("ARDEN_VEHICLE_AUTO_CENTER", "1");
        }
    }
    tracing::info!(auto_center_disabled = disabled, "vehicle camera auto-center toggled (F8)");
    disabled
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plugin names a control as the pack does and gets the stand-in pad's key.
    #[test]
    fn pad_keys_by_name() {
        assert_eq!(pad_key_named("LeftTrigger"), u32::from(b'Z'));
        assert_eq!(pad_key_named(" a "), 0x0D);
        assert_eq!(pad_key_named("Menu"), 0x1B);
        assert_eq!(pad_key_named("Nothing"), 0);
        assert_eq!(pad_key(std::ptr::null(), 3), 0);
    }

    /// Without a plugin's table the title is on foot, in no menu, on no map, in no wheel, with
    /// no clock; a table answers through its functions, and what it leaves out still answers so.
    /// (The process's own table is never set here: the input's tests run beside these.)
    #[test]
    fn a_title_without_a_plugin_is_on_foot_in_no_menu() {
        assert!(!ask(None, |t| t.menu_or_paused) && !ask(None, |t| t.map_active));
        assert_eq!(seat_of(None), SeatKind::None);
        assert_eq!(clock_of(None), None);
        extern "C" fn yes() -> bool {
            true
        }
        extern "C" fn piloting() -> u32 {
            2
        }
        extern "C" fn clock(out: *mut u32) -> bool {
            // SAFETY: the layer's out pointer.
            unsafe { out.write(1234) };
            true
        }
        let table = TitleInput {
            size: size_of::<TitleInput>() as u32,
            map_active: Some(yes),
            vehicle_seat: Some(piloting),
            engine_time_ms: Some(clock),
            ..TitleInput::default()
        };
        let t = Some(&table);
        assert!(ask(t, |t| t.map_active) && !ask(t, |t| t.menu_or_paused) && !ask(t, |t| t.map_drag_hook_active));
        assert_eq!(seat_of(t), SeatKind::Pilot);
        assert_eq!(clock_of(t), Some(1234));
    }

    /// F8 flips the bypass and keeps the environment as the F1 menu reads it.
    #[test]
    fn vehicle_auto_center_toggle_flips_state_and_syncs_env() {
        let initial = vehicle_auto_center_disabled();
        let toggled = toggle_vehicle_auto_center();
        assert_eq!(toggled, !initial);
        assert_eq!(vehicle_auto_center_disabled(), toggled);
        assert_eq!(env_auto_center_disabled(), toggled);
        let restored = toggle_vehicle_auto_center();
        assert_eq!(restored, initial);
        assert_eq!(vehicle_auto_center_disabled(), initial);
    }

    /// A drag step crosses as it is, and nothing is written where there is none.
    #[test]
    fn values_cross_only_when_there_are_some() {
        let mut out = [9.0f32; 2];
        assert!(!give(None, &mut out));
        assert_eq!(out, [9.0; 2]);
        assert!(give(Some([0.25, 0.5]), &mut out));
        assert_eq!(out, [0.25, 0.5]);
        assert!(!give(Some([1.0, 1.0]), std::ptr::null_mut()));
    }
}
