# Credits and notices

Arden is free software: you can redistribute it and/or modify it under the terms of the GNU General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at
your option) any later version. See [LICENSE](LICENSE). It comes with no warranty.

## Where it comes from

Arden is a modified version of **VIctory**, a compatibility layer by Marvisak and its contributors,
published under GPL-3.0-or-later. It was changed further in forks of VIctory, whose work it carries,
and then by the Arden contributors; this version's changes run to 2026-12. The history of those
changes is not part of this repository; each piece of work that came from a fork names it in the
source, as "*handle*'s fork" with the commit it came from. In the source, "upstream" means VIctory,
and "the parent fork" means the fork this tree was exported from.

Copyright notices kept as the licence requires:

- Copyright (C) Marvisak and the VIctory contributors.
- Copyright (C) the authors of the forks whose work is carried here, named by handle in the source,
  among them readmet3xt-lab (foxhound, this tree's base from 2026-11-26).
- Copyright (C) the Arden contributors.

## Ported from other projects

The code comments say "ported, see CREDITS.md"; who it came from is here.

- **bcpack-rs** (Ahmet Dedeler), MIT: the BCPack lanes' clocked schedule in `crates/arden-formats`
  follows its specification and decoder; the notices are in [docs/bcpack-third-party.md](docs/bcpack-third-party.md),
  with Xbox2Windows' and silicon-rans' (both MIT).
- **CHZM-SiliconFuse** (shiman1901), Apache-2.0: the architecture of the dedicated copy-queue
  readback in `crates/arden-gpu/src/gpu_owned.rs` is adapted from it, and was contributed by its
  author under this repository's licence.

## Other licences inside this tree

- `crates/arden-formats/src/texture.rs`: parts after AMD's addrlib, Copyright (C) 2007-2026 Advanced
  Micro Devices, Inc., MIT (the notice is in the file).
- `crates/arden-shader/src/gfx10/opcodes.rs`: after Mesa's tables, Copyright (c) 2018 Valve
  Corporation, MIT (the notice is in the file).
- `crates/arden-formats/src/bcpack_bc2_tables.rs` and the BC2 reconstruction: adapted from
  Xbox2Windows, Copyright (c) 2026 Xbox2Windows contributors, MIT; that notice and the others BCPack
  needs are in [docs/bcpack-third-party.md](docs/bcpack-third-party.md). The format's constant tables
  (`bcpack-tables.bin`) are the one exception [docs/asset-policy.md](docs/asset-policy.md) describes.

## Not included

NVIDIA Streamline and DLSS, AMD FidelityFX and Microsoft's Direct3D 12 Agility SDK are their makers',
under their licences. They are not part of this repository or its builds; Arden fetches them, when
asked, from their makers' own releases.

No part of any game is included, and none may be (`cargo xtask policy`, [docs/asset-policy.md](docs/asset-policy.md)).
