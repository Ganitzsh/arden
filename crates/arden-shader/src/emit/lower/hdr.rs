//! The console's HDR range on the colours a pixel program writes: `H` of
//! the parent fork's `rebrand/CLEAN-CLAMPS.md` (section 2). Each 32-bit float
//! component a pixel program (not a mesh program) writes to a render-target
//! colour output goes through it, after the optional NaN scrub
//! (`Lower::scrub_nan`).
//!
//! `H` keeps a value in -65024..=65024 as it is (-0.0 included), takes a
//! larger one, an infinity among them, to the nearer end, and a NaN to +0.0.
//! 65024 is the console's HDR range. Above 65504 a value written to a
//! 16-bit float target becomes +infinity on the host, and the title's tone
//! mapping turns infinities into black blobs or glitter; a NaN does the
//! same. `ARDEN_HDR_CLAMP=0` makes `H` the identity. Depth, integer outputs
//! and other stages are left alone.
//!
//! The clamp is DXIL's `FMax` then `FMin`, which keep -0.0 and take the
//! infinities to the ends. Neither can be trusted with a NaN: `FMax` gives
//! the other operand, and a driver may fold the pair into a clamp of its
//! own that does something else. So the NaN is found on the input's bits
//! (`Lower::is_nan_f32`, an integer compare that fast-math cannot fold to
//! false) and selects +0.0 over whatever the clamp gave.
//!
//! Written from that specification alone, as a replacement for the clamp
//! the lowering had before, whose provenance the tree could not record.

use super::*;

/// The console's HDR range: `H` keeps values within plus or minus this.
const RANGE: f32 = 65024.0;

/// DXIL `FMax` and `FMin` (`binary.f32`).
const FMAX: u32 = 35;
const FMIN: u32 = 36;

/// Whether colour outputs go through `H`: `ARDEN_HDR_CLAMP`, on unless `0`,
/// read once. It changes the translation, so the shader cache must key on
/// it where the lowering calls [`Lower::hdr_range`].
pub(crate) fn hdr_range_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ARDEN_HDR_CLAMP").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    /// `f` through `H` where `ARDEN_HDR_CLAMP` is on (the default), else
    /// `f` itself.
    pub(super) fn hdr_range(&mut self, f: V) -> V {
        if !hdr_range_on() {
            return f;
        }
        self.hdr_range_value(f)
    }

    /// `H(f)`, whatever the switch says.
    pub(super) fn hdr_range_value(&mut self, f: V) -> V {
        let c = self.cur;
        let low = self.s.m.f32((-RANGE).to_bits());
        let high = self.s.m.f32(RANGE.to_bits());
        let raised = self.binary(FMAX, f, low);
        let clamped = self.binary(FMIN, raised, high);
        let nan = self.is_nan_f32(f);
        let zero = self.s.m.f32(0);
        self.s.m.select(c, nan, zero, clamped)
    }
}
