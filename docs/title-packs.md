# Title packs

A title pack tells Arden what it needs to know about one build of one title. Arden itself names no
title: whatever is specific to a game lives in its pack, a TOML file plus an optional plugin DLL. The
pack's author writes it and distributes it.

This page describes the format, version 1. Every name, hash and address below is made up.

## When a title needs one

Without a pack, Arden runs a build with its own defaults only. Many titles start and play that way.
A pack is for what only one title needs:

- **Fixes in the title's code.** For example, a frame-rate setting it reads from a fixed place, or a
  watchdog that ends the process during a long stall.
- **Facts about its files.** Which archives it opens first, which files it cannot start without, and
  where its saves live.
- **Rules for its shaders.** Programs to leave out, to count, or to treat in a particular way.
- **Switch values** that suit this title better than Arden's defaults.
- **Work that needs code.** Hooks for mouse or menu input, or redrawn key prompts, done by the plugin.

## Where a pack is found

When `arden run` (or `arden play`) starts an executable, it computes the executable's BLAKE3. Then:

1. If `ARDEN_PACK` names a file, that pack is used. If it is not for this build, the start stops
   with an error.
2. `ARDEN_PACK=0` (also `off` or `none`) means no pack.
3. Otherwise Arden reads every `*.toml` in `%LOCALAPPDATA%\arden\packs` (or `ARDEN_HOME\packs`) and
   takes the one whose `builds` list holds this build's hash. If two packs claim the same build, the
   start stops with an error. Files that are not packs are skipped, and the console lists them with
   the reason.

With no pack, the log says so in plain words:

> no title pack for this build: the title runs with the layer's defaults only (no pack's fixes,
> patches or settings); put its pack in the folder or name its file with ARDEN_PACK

A pack is checked as a whole when it is read: a field Arden does not know, a malformed hash, or a
patch that does not fit its window is an error, and the pack is not used. Each change is checked
against the executable again before anything is written (see [Windows](#windows-and-digests)).

## What a pack may hold, and what it may not

A pack may hold:

- places (offsets in the image), window lengths and hashes;
- shader hashes and names;
- switch values and named numbers;
- file names and sizes of the title's package;
- bytes of its author's own code.

A pack never holds the title's bytes. Where you would compare a few of the title's bytes, store their
hash instead (a window). The same rule applies to the plugin: it carries its author's code, never code
or data copied from the title.

Packs are distributed by their authors, never in this repository. The repository holds only made-up
packs in its tests. Do not add a real pack, a real build hash or a title's
program names.

## Windows and digests

A **window** is a run of the image's bytes, given by `rva` (offset from the image base, the number a
disassembler shows minus the image base), `len` (bytes) and `digest`. The digest is the BLAKE3 of
those bytes in one of two forms:

- 16 hex digits: BLAKE3-64, the first eight bytes of the BLAKE3-256 digest read as a little-endian
  number;
- 64 hex digits: the whole BLAKE3-256.

`arden pack window <exe> <rva> <len>` prints both forms for a window of an executable. It prints
hashes only, never the bytes.

```text
> arden pack window C:\Games\Example\example.exe 1a2b30 24
+0x1a2b30 24 bytes: digest = "0123456789abcdef" (BLAKE3-64), "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff" (BLAKE3-256)
```

The `rva` is hexadecimal, with or without `0x`.

## The file, section by section

### `[pack]`: what it is for

```toml
[pack]
format = 1                      # the format this page describes; any other is refused
label = "Example Game, console build 1.2"
executable = "example.exe"      # optional: for a launcher looking for the title in a folder
builds = [                      # the executable's BLAKE3-256, 64 hex digits each; at least one
  "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
]
```

A pack is used only for the builds it lists, so a pack for one build never touches another.

### `[package]`: the title's files

All fields are optional.

```toml
[package]
startup_archive = "startup.pak"            # the archive the title opens first, beside the executable
archives = ["common.pak", "levels.pak"]    # archives beside the executable
archive_extension = "pak"                  # its archives' extension, without the dot ...
archive_magic = "EXMP"                     # ... the text each file starts with ...
archive_folders = ["dlc", "updates"]       # ... and folders that hold more of them
save_scid = "00000000-0000-0000-0000-000000000000"  # the folder of its saves
settings_container = "settings~0"          # the save container that holds its own settings

[[package.required]]                       # a file the title cannot start without
path = "data/core.bin"                     # relative to the executable's folder, `/`-separated
size = 1048576                             # its size in a copy that runs
without = "the title stops at its logo"    # what happens without it, told to the player
```

Before the title starts, `arden run` names every required file that is missing or has another size,
and every archive that does not start with `archive_magic`. Without this, the title just stops
later with nothing to say why.

`settings_container` is never exported or imported when saves are shared, and the player's own is
kept when an import replaces a save, so one player's settings don't overwrite another's.

### `[switches]` and `[ultra_switches]`: settings for this title

```toml
[switches]
ARDEN_EXAMPLE_SWITCH = "1"
ARDEN_EXAMPLE_PROGRAMS = "0123456789abcdef,fedcba9876543210"

[ultra_switches]       # what the launcher's cheapest preset (F1, ULTRA PERFORMANCE) sets on top of its own
ARDEN_VRAM_BUDGET_MB = "3072"
```

- **`[switches]`** puts its values into the environment at the start, but only for variables that
  are unset. A value the player or a launcher set wins, and the console says which won.
- **Names** must be upper-case letters, digits and `_`. Names from earlier versions of Arden are read
  under their current spelling.
- **Launcher runs:** when the launcher already put the pack's switches into the run, it starts the
  run with `ARDEN_PACK_SWITCHES=0`, so they are not applied twice.

### `[places]`: named offsets in the image

```toml
[places]
"example.data" = { rva = 0x0200000 }                                    # data, trusted as is
"example.code" = { rva = 0x0010a40, len = 16, digest = "0123456789abcdef" }  # checked before use
"example.list" = [ { rva = 0x0300010 }, { rva = 0x0300050 } ]            # several under one name
```

A place is an `rva`, optionally with a window (`len` and `digest`, both or neither). Code is always
given a window. The name is whatever the code that reads it asks for: Arden's own behaviours ask for
the names in [Names Arden reads](#names-arden-reads), and a plugin asks for its own names.

### `[values]`: named numbers

```toml
[values]
"memory.needed_gb" = 40         # RAM and page file together that the title needs
"example.stride" = 0x30         # offsets in a structure, strides, type codes, sizes
```

These are numbers a behaviour needs that are not places in the image.

### `[[patch]]`: changes to the title's code

```toml
[[patch]]
name = "skip the example check"
rva = 0x0010a40          # the window ...
len = 16
digest = "0123456789abcdef"
at = 4                   # where in the window to write (default 0)
write = "90 90"          # the author's own bytes, hex; spaces allowed; must fit inside the window
when = ["ARDEN_EXAMPLE_SWITCH"]   # optional: every condition holds ...
unless = ["series_s"]             # ... and none of these does
```

A patch is written into the image before it is mapped, and only once its window matches. If the
window differs, that patch is refused and the console says so.

Conditions:

| Condition | Holds when |
|---|---|
| `ARDEN_X` | the variable is set, not empty and not `0` |
| `ARDEN_X=a\|b` | its trimmed value is one of the listed values |
| `!<condition>` | the condition does not hold |
| `fidelityfx_path` | the title's own upscaler path is taken (not DLSS or FSR in its place) |
| `series_s`, `series_x` | the console profile of the run |

`ARDEN_TITLE_PATCHES=0` turns off the patches that apply on their own, meaning those without a
`when`.

### `[[shader]]`: rules for the title's shader programs

```toml
[[shader]]
hashes = ["0123456789abcdef"]        # program ids: 16 hex digits, as ARDEN_LEAVE_OUT takes them
tags = ["leave_out"]
note = "an example program left out"

[[shader]]
names = ["CS_ExampleThing_####_"]    # names the program's container holds; `#` is any hex digit
with = ["_Variant"]                  # must hold all of these as well ...
without = ["_Preview"]               # ... and none of these
stages = ["compute"]                 # compute, pixel, vertex, ...; empty means every stage
tags = ["long_compute"]
```

A rule matches a program if any of its `hashes` match, or the container holds any of its `names`,
subject to `with`, `without` and `stages`. The program then gets the rule's `tags`. A rule needs at
least one tag, and at least one hash or name.

The tags Arden understands are listed in [Names Arden reads](#names-arden-reads). Other tags are
accepted and ignored.

`replace` (a shader file beside the pack, in place of the translation) is reserved: it is read but
not yet used.

### `[heap_hooks]`: the title's stores into its view heap

```toml
[heap_hooks]
recipes = ["s5r p4 q7.3"]                      # one instruction per word (below)
tls = [[], [[2, 1]]]                           # lists of [offset in the window, register]
sites = [
  { at = 0x0400100, len = 32, digest = "0123456789abcdef", recipe = 0, span = 6, flags = false, tls = 0 },
]
```

This section is for titles that write descriptors straight into a shader-visible heap. It is used
with `ARDEN_HEAP_HOOKS=1`. Each site is a window of code whose stores into the heap Arden hooks, and
`span` says where the patched span starts in the window. The span's instructions are given as words:

| Word | Instruction |
|---|---|
| `p<n>` | `n` bytes left as they are; they must not depend on where they are |
| `q<n>.<d>` | `n` bytes with a 4-byte displacement at `d` from the instruction's end, adjusted when moved |
| `s<n>r` | a hooked store of `n` bytes that writes a descriptor record |
| `s<n>o` | a hooked store of other bytes |
| `s<n>f` | a hooked store of a slot given back to a pool |
| `s<n>l` | a hooked store of a link in a pool's free list; the store becomes a call |

A `[heap_hooks.pool]` table describes a pool allocator in the same terms, if the title has one:

- `copy_at`, `copy_len`, `copy_digest`, `copy_call`: the copy into a fresh slot;
- `links`, `special`: the free-list stores;
- `table_at`, `table_len`, `table_digest`: the switch table's window;
- `cases`: its entries.

`tested` and `setup` only drive the loader's tests over a private copy of the windows.

### `[plugin]`: the pack's DLL

```toml
[plugin]
dll = "example_pack_plugin.dll"   # beside the pack
```

## The plugin

A plugin is for what a table of places cannot express. It is a 64-bit Windows DLL beside the pack. It
is loaded only with its pack, so only for the builds the pack lists. It may have two exports, and
either may be left out.

### `arden_pack_plugin`: at the start

```c
int32_t arden_pack_plugin(const ArdenPackApi *api);   // 0: fine
```

The plugin is called once, on the thread that starts the title. By then the image is mapped and
bound and the pack's patches are in, but none of the title's code has run. Any answer other than 0 is
logged, and the title runs without what the plugin would have done.

`ArdenPackApi` (`#[repr(C)]`, `crates/arden-pack/src/plugin.rs`, version 2):

| Field | What it is |
|---|---|
| `size`, `version` | the structure's size and version; fields are only ever added at the end |
| `image_base`, `image_size` | the mapped image |
| `build[32]` | the executable's BLAKE3-256 |
| `pack_dir` | the pack's folder, UTF-16, NUL-terminated |
| `log(level, text, len)` | a line in Arden's log; level 0 info, 1 warning, 2 error; UTF-8 |
| `place(name, len, *rva)` | the pack's first place of a name: 0 found, 1 none |
| `patch(rva, len, digest, bytes, n)` | writes `n` bytes at `rva` once the `len` bytes there match the BLAKE3-64 `digest`: 0 written, 1 the window differs, 2 outside the image or longer than the window, 3 Windows refused |
| `hooks` | from version 2: hook entries into the title's code (below); valid for the whole run |
| `input` | from version 2: the host's input as Arden reads it (below); valid for the whole run |
| `title_input` | from version 2: a table the plugin fills to say where the title is (below); copied after the call |

Pointers into `ArdenPackApi` and `pack_dir` are valid only during the call. Copy what you need;
`hooks` and `input` stay valid for the run.

**Hooks** (`Hooks`, by place name). Each entry returns 0 when done, 1 when the code there is not the
place's window, 2 when there is no such place (or it has no window, or lies outside the image), and
3 when Arden could not hook it (the log says why).

- `hook_entry(place, len, before)` runs `before` each time the routine at the place is entered. The
  place's window is the routine's first bytes: at least 5, whole instructions, none of them a jump
  target.
- `redirect_call(site, site_len, target, target_len, before)` runs `before` at one call from `site`
  to `target`. Arden checks that the call really goes there.
- `after_stub(after)` gives the address of a stub that calls `after` when a hooked routine returns.
  A `before` puts the stub in `Regs::ret` and keeps the real return address.
- `matches(place, len)` checks code the plugin reads or calls without hooking it: 0 it matches, 1 it
  differs, 2 there is no such window.

`before` receives the saved general registers (`Regs`: r11, r10, r9, r8, rdx, rcx, rax, flags, ret),
which it may change.

**Input** (`Input`, `crates/arden-hle/src/title_input.rs`) is what Arden's input offers a plugin.
Each function may be called from any thread while the title runs:

- **Mouse and camera:** whether the mouse drives the camera natively or points in menus; the
  camera's sensitivity and pitch inversion.
- **Map:** drag sensitivity and inversion; drag steps, cursor and zoom-wheel steps since the last
  call; whether the map's cursor follows the pointer, and setting it.
- **Pointer:** its position in the window, 0 to 1 each way.
- **Look:** mouse counts since the last call, for a look block at a given address.
- **Arden's state:** its clock in microseconds; whether its settings menu (F1) is open; whether
  vehicle camera auto-centring is bypassed.
- **Key prompts:** whether the title's keyboard prompts should picture the stand-in gamepad's keys,
  and the virtual key bound to a named pad control (`"LeftTrigger"`, any case). A plugin that redraws
  prompts uses these.
- **Title memory:** `put_title_bytes(at, bytes, len)` writes to the title's memory from a tool's own
  thread, safely where a page is gone (false when it could not).
- **Progress:** whether the title's input has started; the streaming reads asked for so far.

**Where the title is** (`TitleInput`). The plugin fills this table with functions Arden calls from
any thread. A function left null answers as a title without a plugin would:

| Field | Meaning |
|---|---|
| `menu_or_paused() -> bool` | the title is in a menu or paused |
| `map_active() -> bool` | its map is open |
| `radial_wheel_active() -> bool` | a selection wheel is open |
| `vehicle_seat() -> u32` | 0 on foot, 1 driving, 2 piloting, 3 a passenger |
| `engine_time_ms(*out) -> bool` | the title's simulation clock, when it has one |
| `map_drag_hook_active()`, `map_zoom_hook_active() -> bool` | the plugin drags or zooms the map itself |

Arden's input follows these answers: for example, mouse buttons are mapped by seat, and the pointer
appears in menus.

### `arden_pack_prepare`: before the image is mapped

```c
int32_t arden_pack_prepare(const ArdenPackPrepareApi *api, const ArdenPackAsk *ask,
                           ArdenPackAnswer *answer, uint8_t *why, size_t why_len);
// 0: done; otherwise refused, and `why` (UTF-8, NUL-terminated) says why
```

This export handles what the player asks of the title that only the title's own code can give,
written into a copy of the image before it is mapped. `ask->op` says what is asked:

| `op` | Asked | Answered |
|---|---|---|
| 1 | an output of `width` x `height` (with `render_1080p`, the scene at 1920x1080 under it) | the scene's size |
| 2 | the title's own upscaler path at `scale`, quality mode `upscaler_mode` | — |
| 3 | the title's own temporal pass every frame | — |
| 4 | the scene at the output's size, no upscaler | — |
| 5 | a render-target heap of `amount` bytes | the stock size (`stock_mb`) |
| 6 | a scene pool of `amount` units of 64 KiB | the stock size, and in `value` the rva of what was added |

`ArdenPackPrepareApi` (version 1) gives:

- `build`, `pack_dir`, `log`, `place`, as in `ArdenPackApi`;
- `bytes(rva, len, *out)`: the image copy's bytes, readable and writable during the call;
- `matches(rva, len, digest, n)`: checks bytes against a BLAKE3-64 (`n` = 8) or BLAKE3-256 (`n` = 32);
- `add_section(name[8], size, *rva)`: a new read-write section after the image's last.

The plugin checks the bytes it writes over and refuses a build it does not know. Arden keeps each
prepared copy in a folder of its own, per thing asked.

### What a plugin may and may not do

A plugin may:

- write into the title's code, only through `patch`, `hook_entry` and `redirect_call`, so that every
  write is checked against a window;
- read the title's memory;
- start threads of its own and keep files of its own in its folder;
- log through `log`.

A plugin may not:

- carry the title's code or data;
- search the process for the image (it is told where the image is);
- keep pointers into the call's structures after the call, except `hooks` and `input`;
- block the thread that calls it for long, because the title starts after it returns.

## Checking a pack

```text
> arden pack check C:\Games\Example\example.exe
build aaaaaaaa...: Example Game, console build 1.2 (C:\Users\me\AppData\Local\arden\packs\example.toml)
12 windows checked, 0 differ; 3 switches, 2 shader rules, plugin example_pack_plugin.dll
```

`arden pack check <exe>` finds the executable's pack the same way `arden run` does (`ARDEN_PACK`
included) and checks every window it names against the executable's bytes: its patches, its places
with windows, and its heap hooks' sites. A pack that passes will have nothing refused at load for
not matching. Run it after every change to the pack, and against every build the pack lists.

`ARDEN_PACK` takes the pack's file, not its folder.

## Names Arden reads

Arden asks a pack for these names. A pack without them simply goes without the behaviour.

**Places**

| Name | Behaviour |
|---|---|
| `watchdog.trap` (window), `watchdog.quit` | a title watchdog that ends the process after a stall: `trap` is where it ends it, `quit` the byte whose flag makes its thread leave. Arden sets the flag, so a long stall that recovers is not treated as a hang (`ARDEN_TITLE_WATCHDOG=1` leaves it alone) |
| `frame_rate.load`, `frame_rate.sim_rate` (windows) | where the title reads its frame-rate setting, and where its timers' shortest step is made; rewritten for the chosen frame rate. The instruction forms Arden can rewrite are listed in `crates/arden-loader/src/frame_rate.rs` |
| `frame_rate.frame_us`, `frame_rate.limiter_on`, `frame_rate.timers` | data read for `ARDEN_TIMER_LOG=1` |

**Values**

| Name | Behaviour |
|---|---|
| `memory.needed_gb` | RAM and page file together that the title needs; the launcher warns when Windows' limit is lower |

**Shader tags**

| Tag | Behaviour |
|---|---|
| `leave_out` | the program's pipelines are not made or run (`ARDEN_TITLE_LEAVE_OUT=0` runs them) |
| `long_compute` | a compute program that takes many seconds to make on a cold cache: made first |
| `count_dispatches` | its dispatches are counted in the log |
| `scene_input` | a program the first frames of a scene need: its pipeline is made at creation, even on a cold cache, so no dispatch is dropped while it is being made |
| `bake_pixel`, `bake_geometry` | programs that bake textures (made at creation as `scene_input`) |
| `face` | a program that draws faces (diagnostics) |
| `velocity_a`, `velocity_b` | the two halves of the title's motion-vector pass |
| `composite_a`, `composite_b` | the two halves of its final composite |
| `mirror:mask`, `mirror:sky` | a mirror's mask and sky passes |
| `ambient:air`, `ambient:miss`, `ambient:radiance`, `ambient:resolve` | the passes Arden's ambient light reads (with `[values]` named `ambient.*`) |
| `census:<kind>` | programs counted by kind in the draw census (diagnostics) |
| `dead_rt_skin`, `dead_rt_hair`, `dead_rt_probe_trace`, `dead_rt_reflections`, `dead_rt_gather` | ray-tracing passes that are left out when the card builds no acceleration structure for them |
| `rt_resolve` | shades ray-tracing hits: left out when no acceleration structure is built (`ARDEN_RT_RESOLVE=1` runs it) |
| `activate_rays` | activates rays for screen probes: left out only with `ARDEN_ACTIVATE_RAYS=0` |
| `water_light` | lights water in tiles: left out on hosts of 32-lane waves, where it drew dark blocks (`ARDEN_WATER_LIGHT=1` runs it) |

The code that reads a tag is the authority on what it does: search the tree for the tag in quotes.

## A complete, made-up pack

```toml
[pack]
format = 1
label = "Example Game 1.2"
executable = "example.exe"
builds = ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]

[package]
startup_archive = "startup.pak"

[[package.required]]
path = "data/core.bin"
size = 1048576
without = "the title stops at its logo"

[switches]
ARDEN_EXAMPLE_SWITCH = "1"

[places]
"watchdog.trap" = { rva = 0x0010a40, len = 16, digest = "0123456789abcdef" }
"watchdog.quit" = { rva = 0x0200000 }

[values]
"memory.needed_gb" = 24

[[shader]]
names = ["CS_ExampleThing"]
stages = ["compute"]
tags = ["long_compute"]

[plugin]
dll = "example_pack_plugin.dll"
```

The authority on the format is `crates/arden-pack/src/lib.rs` (the TOML), `plugin.rs` and
`prepare.rs` (the plugin), and `crates/arden-hle/src/title_input.rs` (input).
