# Arden

Arden runs an Xbox Series X|S title's **own x86-64 executable natively on Windows**, from files
**you** supply. There is no CPU emulation: the console and a PC run the same instruction set (both
are AMD Zen 2 or later), so the title's code is mapped into our process and runs as it is. What
differs is around it: its console imports are bound to our implementations, its Direct3D 12.X calls
become the PC's Direct3D 12, and its RDNA2 shader binaries are translated to PC DXIL when it creates
its pipelines.

> **This repository contains no game files, code or assets**, and never will (`cargo xtask policy`
> refuses them; see [docs/asset-policy.md](docs/asset-policy.md)). You need your own, legally
> obtained copy of a title. Arden is not affiliated with or endorsed by Microsoft, by any title's
> developer or publisher, or by NVIDIA or AMD. "Xbox" and "Xbox Series X|S" are used only to say
> which console's programs it runs.

**Why "Arden".** It is the codename of the Xbox Series X's chip, whose RDNA2 graphics are what the
largest part of this tree translates (the shader translator and the GPU side are some 170,000 of its
lines). It runs on NVIDIA and AMD cards and is meant for more than one title, so it is named after
neither a card maker nor a title. The family's codename, Scarlett, was the first choice, but other Xbox layers already carry it,
and the console's own tools use it for the platform (a title's executable is called
`..._scarlett_...`), so it would have named two things in this tree. Durango (the Xbox One) is
taken by another layer too, Anaconda is a Python distribution, Lockhart and Scorpio name one console
of a pair.

## Where it stands

**One title runs, end to end**, from its Xbox Series build. It is the only one tested so far, and
much of what this tree has learnt came from it; what is about it alone belongs in its title pack
(below), not in this repository.

| PC | Profile | Measured |
|---|---|---|
| Ryzen 7 9800X3D, 64 GB, GeForce RTX 5070 12 GB, Windows 11 | Series X, 2560x1440, DLSS Quality | 26-30 frames a second in the opening; frame generation 2x to 6x on top (Streamline's own count) |
| Ryzen 7 7800X3D, 32 GB, Radeon RX 7900 XTX 24 GB, Windows 11 | Series X | about 24 frames a second while driving through its city, 30 standing (2026-12-03) |

Other titles: **none confirmed yet.** Everything the layer does is written against the console's
interfaces (its system DLLs, Direct3D 12.X, the GPU's instruction set and memory layouts), not
against one game, and `arden census <exe>` lists, for any title, the imports Arden serves, passes to
Windows, or does not have yet: that list is the first thing to look at for a new one.

### What belongs to one title: title packs

Some of what makes the tested title run is about that title alone: which builds are known (by the
executable's hash), patches at known addresses (a watchdog told to quit, a write site moved), hooks
for its mouse camera, menus and map, and settings that only make sense for it. None of that is in
this repository: it is in the title's **title pack**, one TOML file per title build, kept outside
the repository in `%LOCALAPPDATA%\arden\packs\` and read by the game-neutral `arden-pack` crate
(`ARDEN_PACK=<file>`, or `0` for none), with an optional plugin DLL beside it for what a table cannot
say. [docs/title-packs.md](docs/title-packs.md) describes the format.

Title packs are made and shared by their authors, outside this repository; none comes with it. With
no pack, a title runs on the layer's defaults alone, and it may not run well, or at all.

## What a PC needs

- Windows 10 or 11, x64, a processor with AVX2 (the titles' own code uses it), 32 GB of RAM or
  more, an SSD.
- A graphics card and driver with **Direct3D 12, shader model 6.6** and directly indexed descriptor
  heaps (every translated shader uses them), and mesh shaders (`D3D12_OPTIONS7`) for the parts of a
  world drawn with them: GeForce RTX 20 and later, Radeon RX 6000 and later (of those, an RX 7900 XTX
  is the one tested). GeForce GTX 10 cards
  lack mesh shaders even with a newer runtime. Windows 10's own Direct3D 12 stops at shader model
  6.5; `arden.exe get-d3d12` fetches Microsoft's newer runtime (the Agility SDK) beside it.
- For upscaling and frame generation, see the table below; none of it is needed to play.

### Upscaling and frame generation

| Card | Frame generation | Limits |
|---|---|---|
| GeForce RTX 40 and RTX 50 | **DLSS frame generation** | 2x on RTX 40; more than 2x (up to 6x) needs an RTX 50 |
| GeForce RTX 20 and RTX 30 | **AMD FSR 3 frame generation**, or DLSS multi frame generation through a third-party mod | FSR 3: 2x at most. DLSS upscaling works on these cards either way |
| Other cards (no DLSS), Radeon included | **None** for now | FSR 3 frame generation here needs DLSS upscaling on ([docs/dlss.md](docs/dlss.md)) |

NVIDIA's files (Streamline, DLSS) and AMD's (FidelityFX) are theirs, under their licences, and are
not part of this repository or of what it builds: Arden asks once, at the first start, whether to download
them from their makers' own GitHub releases, and checks each against the copy it was tested with
(AMD's are also loaded only with AMD's valid signature). [docs/dlss.md](docs/dlss.md) has the details.

## Running a title

Arden is published as source only: there is no release to download. Build it first (see
[Building it](#building-it)), then put the `arden.exe` you built (`target\release\arden.exe`) in the
folder of your own dump, beside the title's executable, and double-click it. Started with nothing
after its name, it plays the title beside it. From a command line:

```powershell
.\arden.exe play 'D:\Games\MyDump\<title>.exe'           # the built-in launcher, with the F1 menu
.\arden.exe run 'D:\Games\MyDump\<title>.exe' --execute  # the bare loader, every switch from the environment
.\arden.exe census 'D:\Games\MyDump\<title>.exe'         # what the title imports and who serves it, nothing run
.\arden.exe config                                       # where settings, saves, caches and logs go
```


**The first start of each new version makes every shader first** (translated and built before the
title's first frame; it says so, and it takes a while). Without that, a new version with DLSS frame
generation on ran at about 14 frames a second through its whole first start. A mark in
`%LOCALAPPDATA%\arden\warmed` keeps it from happening twice.

**In the game:** **F1** opens the settings menu, **F3** the statistics panel.

### Where your files go

Settings (`arden-settings.txt`, written by the F1 menu), saves, caches, logs and the vendors' files
are kept in `%LOCALAPPDATA%\arden`. `ARDEN_HOME` names another folder for all of them (for a full
C: drive: `setx ARDEN_HOME "E:\Arden Data"`, then a fresh terminal); `ARDEN_CACHE_DIR` and
`ARDEN_DATA_DIR` move one of them, and `arden.toml` (copy `arden.example.toml`) can name them too.
Every path must be outside this repository: Arden refuses to write anything made from a title inside
a source tree.


### Reporting a problem

Attach **both logs** of the run that went wrong; without them we can only guess.

1. **The play log**: the newest `arden-play-<date>-<time>-<number>.log` in
   `%LOCALAPPDATA%\arden\logs\` (the window names it on its `Log:` line at the start).
2. **The crash log**: `crashes.log` under `%LOCALAPPDATA%\arden\data\<title id>\`, and the newest
   `*.crash.log` in its `temp\` folder, if that run made one.

Say which title and build, which card, which Windows (10 or 11) and which commit of Arden you built
(`git rev-parse --short HEAD`). Many errors
already have an answer in [docs/troubleshooting.md](docs/troubleshooting.md).

## Building it

Install [Rust](https://rustup.rs) (the toolchain is pinned by `rust-toolchain.toml`) and the
[Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with
"Desktop development with C++", then:

```powershell
git clone https://github.com/Ganitzsh/arden
cd arden
cargo build --release --locked -p arden                              # target\release\arden.exe
cargo build --locked --profile diag -p arden --features diagnostics  # target\diag\arden.exe: timelines, captures
cargo test --workspace --locked                                      # no title, no card needed
.\Get-NVIDIA-DLSS.cmd                                                # optional: NVIDIA's files, into nvidia-sdk\
```

Nothing of a title, NVIDIA or AMD is needed to build or to test. `scripts\play-nvidia.ps1 -Exe <title
exe>` builds and starts in one step, with options for every common setting.
[AGENTS.md](AGENTS.md) has the commands, conventions and checks every change has to pass, and
[CONTRIBUTING.md](CONTRIBUTING.md) how to send one.

## How it works

```
 title's executable ─► arden-loader ─► the title's code, running natively (x86-64)
                       prepare, map, bind    │ console imports
                                             ▼
                                        arden-hle ─► Windows (what the console shares with it)
                                             │ Direct3D 12.X
                                             ▼
                                        arden-gpu ─► Direct3D 12 (+ DLSS, FSR 3)
                                             │ shader binaries, when a pipeline is made
                                             ▼
                                        arden-shader ◄─► the shader cache (outside the repository)
```

[docs/architecture.md](docs/architecture.md) says what each part does and why it is cut there.
Measurements behind the choices are in [docs/findings.md](docs/findings.md); the others:

- [docs/dlss.md](docs/dlss.md): DLSS, DLSS frame generation and FSR 3.
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md): the title's ray tracing and the light estimate.
- [docs/unified-memory-classes.md](docs/unified-memory-classes.md), [docs/windows-memory.md](docs/windows-memory.md):
  the console's one memory on a PC's two, and checking a PC's.
- [docs/linux-proton.md](docs/linux-proton.md): building for Linux and running under Proton (experimental).
- [docs/simd.md](docs/simd.md): the shared SIMD kernels.
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be in this repository.

## Credits

What Arden is derived from, the copyright notices kept and the other licences inside this tree are in
[CREDITS.md](CREDITS.md).

## License

GPL-3.0-or-later, as upstream and foxhound. See [LICENSE](LICENSE); the one file that is not covered
is named in [docs/asset-policy.md](docs/asset-policy.md).
