# BCPack BC1-BC7 decoding

`arden_formats::bcpack::decode` reconstructs BC1, BC2, BC3, BC4, BC5,
BC6H and BC7 blocks. The DirectStorage path in `arden-hle` already routes
the BC format option to this function, including zlib followed by BCPack.
No developer SDK, runtime calibration or fitted predictor profile is needed.

## How it decodes

A packed request feeds 12, 15 or 16 rANS lanes from one shared byte stream.
Which lane takes the next byte follows from the lanes' states as the hardware
clocks them: at most eight bytes a clock, served to the asking lanes in lane
order, every lane handing over its symbols in lockstep with the others.
`lanes_strip` runs that clocked model a strip of blocks at a time; the lanes'
state and the 256-block history carry from strip to strip, and reconstructed
blocks go straight into the caller's destination.

A flushed fragment may leave out at most two trailing zero bytes; the lane puts
them back itself, and reads the next fragment's header only once its state is
home again. Reserved entropy slots, a lane ending away from a legal end state,
truncated input and nonzero bytes after the stream are errors; zero padding is
accepted. On an error, earlier strips may already have written destination
bytes.

BC2 uses fifteen lanes, two symbols per lane per block: explicit 4-bit alpha
after the endpoint reference, colour indices after their own reference. Its
rank table and dictionary are Rust constants in `bcpack_bc2_tables.rs`; the
other formats' constants are in `bcpack-tables.bin`, unchanged (the one
exception `asset-policy.md` describes).

## Sources

The lanes, the BC2 path and the tests' encoders were written in December 2026
from three MIT-licensed public sources, whose notices are in the source file
and in [the third-party notices](bcpack-third-party.md):

- [bcpack-rs](https://github.com/Ahmet-Dedeler/bcpack-rs) (MIT OR Apache-2.0,
  used under MIT): the clock and phase model (`docs/BCPACK_SPEC.md` sections 3
  and 4, `src/rans.rs`) and the interleaving encoder (`src/encode.rs`).
- [Xbox2Windows](https://github.com/R0Y00/Xbox2Windows): the flushed-fragment
  rule, BC2's lane widths, reconstruction and constants.
- [silicon-rans](https://github.com/microsoft/silicon-rans): one lane's control
  states, fragment header, renormalisation and end states (`mdu_minirans.v`).

No SDK binary, private header, disassembly, title input, title-derived output
or fitted data is included.

## Tests

The tests build every stream in code: an encoder interleaves per-lane
fragments in the clocked schedule, and a scalar oracle (a division-based rANS
with full-request records, separate from the strip path) decodes them. They
cover every format and layout, multi-fragment and flushed lanes with none, some
or all of their trailing zeros left out, lanes that read their input early,
end-state and trailing-byte errors, truncated and damaged streams, and BC2
blocks with and without references. No reference data is stored.

```powershell
cargo test -p arden-formats --locked
cargo test -p arden-hle --locked modules::dstorage::tests -- --test-threads=1
cargo clippy -p arden-formats --all-targets --locked -- -D warnings
```
