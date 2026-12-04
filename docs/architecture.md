# Architecture

Arden runs an Xbox Series X|S title's own x86-64 executable on Windows. The console and the PC share
the processor's instruction set, so nothing of the title's code is emulated or recompiled: it is mapped
into our process and called. Everything else is about what surrounds that code on the console and is
different on a PC: the system's DLLs, Direct3D 12.X, a GPU that runs RDNA2 binaries, and one memory
that both the processor and the GPU address.

The rule for every part: it is written against the **console's** interfaces, never against one title.
A title is the input, as a file is to a compiler. What can only be said about one title (its known
builds, a patch at an address, a hook for its camera) is the exception, kept apart so that it can be
named, switched off and, for a title not yet tested, left out: in its title pack, outside the
repository ([The layer and the title](#the-layer-and-the-title)).

```
 user's files (outside repo)             Arden
 ───────────────────────────             ─────────────────────────────────────────
 title pack (TOML, optional) ──────────► arden-pack ─► which build, its patches and hooks
 title's assets ───────────────────────► arden-pipeline
                                         (arden-formats, arden-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 title's executable ─► arden-loader ───► title code (native x86-64)
                       prepare, map, bind   │ imports
                                            ▼
                                         arden-hle ── host Windows (shared APIs)
                                            │ D3D12.X
                                            ▼
                                         arden-gpu ─► host D3D12
                                            │ shaders at pipeline creation
                                            ▼
                                         arden-shader ◄─► cache_dir
```

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time from files is only a warm-up.

## Crates

| Crate | Role |
|-------|------|
| `arden-core` | config, asset-policy guard, logging, and `legacy`: the project's old name still read (below) |
| `arden-pe` | read-only PE32+ and import-library analysis |
| `arden-loader` | prepare, map, bind, inline call/entry hooks (`callhook`), and start the title image |
| `arden-hle` | console API implementations, host pass-through policy, and the input layer (`gameinput`; `title_input`, the title's input state as a pack's plugin reports it) |
| `arden-gpu` | D3D12.X objects, command lists and GPU memory → host D3D12 |
| `arden-shader` | Xbox shader containers → host shaders |
| `arden-formats` | the GPU's texture layouts (sizes, tiling, detiling), BCPack, audio codecs |
| `arden-simd` | SIMD kernels shared by the others, each beside the scalar code it must agree with |
| `arden-pipeline` | converter trait, content-addressed cache |
| `arden-pack` | reads title packs: identity, places, patches, switches, shader rules, a package's file check, the plugin |
| `apps/arden` | command-line front end and the player's launcher (`arden play`) |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests |

Everything is platform-level and can be tested with any Xbox Series title; what a
title needs of its own is in its pack (data, and a plugin for code).

## The layer and the title

One title has been run end to end so far (from its Xbox Series build), so every
part of this tree was first proved on it, and some of it knows that title by name. Being a layer for
any title means being able to say exactly which parts those are:

- **A title's pack plugin**: code the layer cannot hold as data, such as a title's own file
  formats, its keyboard prompts or its mouse camera, placed through the layer's plugin interface
  (`arden-pack`'s `plugin`, `arden-hle`'s `title_input`); which builds exist, and their places,
  are the pack's.
- **Behaviours at a title's places**: the watchdog told to quit (`apps/arden/src/run.rs`), the hooks of
  the title's stores into its view heap (`arden-loader`'s `heap_sites`, `ARDEN_HEAP_HOOKS=1`), write
  sites learned while it runs (`write_sites`), and the hooks a pack's plugin places for input
  (`arden-pack::plugin`'s `Hooks`, reporting through `arden-hle::title_input`). The layer holds the
  mechanism; the pack says where.
- **Settings for it**: a pack's `[switches]`, set before the layer reads them.

These facts live in **title packs**: one TOML file per title build in `<home>\packs\`, read by
`arden-pack` (`ARDEN_PACK=<file>`, `0` for none), with an optional plugin DLL beside it for code a
table cannot express. A place at the wrong address would crash another build, so the layer looks
before it patches: a pack's places are windows checked by their hash before anything is written
there (the watchdog's flag is set only for the image the pack was made from), a plugin's writes into
the title's code go through the same check, and `write_sites` decodes the instruction at each site
and skips one it does not recognise. A title without a pack gets the layer alone, which is
the honest test of how far the layer goes by itself; `arden census` says which imports such a title
would find missing before anything is run.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `arden-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like
   the executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL we implement (e.g. `xgameruntime.dll`)
returns a pseudo handle; `GetProcAddress` on it finds our functions.
`LoadLibrary*` of a title DLL returns its mapped image, mapping it first if
nothing imports it. By name, as by import, a title gets only host DLLs
`HostPolicy` passes through, and `GetProcAddress` on one returns our
override where import binding would.
`QueryApiImpl` hands out our runtime objects by provider and interface id
(`arden-hle::modules::xgameruntime` lists the areas); online areas answer
as an offline console. Game saves are files under `ARDEN_DATA_DIR`.

Title storage is a drive on the console, and titles build paths on that.
`arden-hle::modules::files` binds every path-taking title import
(kernel32 and the C/C++ runtime) and rewrites paths on a virtual drive to
the host folder behind it; persistent local storage is one such drive over
a folder under `ARDEN_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0; mapped as a DLL it gets
another slot, so the loader redirects those loads (`arden-loader::tls`).
`arden-loader::callhook` uses the same `rel32`-reachable trampoline pool for
verified call-site redirects and entry/return hooks, which a pack's plugin
asks for (`arden-pack::plugin`'s `Hooks`) to read the title's own input state
into `arden-hle::title_input` for `arden-hle::modules::gameinput`.
`arden run --execute` installs a crash reporter that names faults as
`module+rva` and unwinds the faulting thread's stack
(`arden-loader::crash`).

`arden census` shows this classification without running anything (it
does not map title DLLs; `arden run` without `--execute` does).

## Shaders

`arden_shader::ir::build` turns a native program into SSA, one
instruction per machine instruction. `arden_shader::structure` then
removes EXEC: lane masks become per-lane booleans, wave-wide mask tests
become per-lane branches, and vector instructions keep a guard only where
a lane can reach them with its EXEC bit clear. `arden_shader::resource`
traces each descriptor and scalar memory address to the root parameter it
comes from (table, heap, root descriptor or constant). A descriptor a
waterfall loop reads from the first lane (`v_readfirstlane_b32`) is traced
to the per-lane load or choice that gives each lane its own (a mask's
`v_cndmask_b32`, or an if/else whose arms each set it: traced on the paths
the lanes take, from structurisation), and accessed with a non-uniform heap
index in one pass. `arden translate`
runs every shader container it finds through these and
lists what they cannot handle yet.

