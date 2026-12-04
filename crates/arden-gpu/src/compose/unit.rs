//! The composer's clamp of a colour into the unit range, `U` of
//! the parent fork's `rebrand/CLEAN-CLAMPS.md` (section 1). The composer's pixel
//! shader writes `U(o.rgb + s.rgb * (1 - U(o.a)))`: the overlay over the
//! scene, clamped for a display that shows nothing outside 0..1.
//!
//! HLSL's `saturate` alone would do, but for one value: it gives 0 for a
//! NaN. A NaN in the scene is a light that overflowed, so it sits where the
//! picture is brightest, and `saturate` turns it into black specks or a
//! black sun. `U` gives 1 there instead, and is `saturate` for every other
//! value (the infinities included: +infinity gives 1, -infinity 0).
//! `ARDEN_COMPOSE_NAN=0` makes `U` plain `saturate` again.
//!
//! The NaN test is made on the bits, as integers: drivers compile shaders
//! with fast-math assumptions, under which `isnan(x)` or `x != x` may be
//! folded to false and the NaN would go through to `saturate` after all.
//!
//! Written from that specification alone, as a replacement for the clamp
//! the composer had before, whose provenance the tree could not record.

/// The preprocessor name [`HLSL`] reads: 1 (or not defined), a NaN gives 1;
/// 0, plain `saturate`. The composer prepends `#define UNIT_NAN_TO_ONE n`
/// from [`nan_to_one`] to its source.
pub(super) const DEFINE: &str = "UNIT_NAN_TO_ONE";

/// `float unit(float)` and `float3 unit3(float3)`: `U` for one component
/// and per component of a colour. Needs nothing else of the composer's
/// source, so it may come anywhere before the first use.
pub(super) const HLSL: &str = r#"
#ifndef UNIT_NAN_TO_ONE
#define UNIT_NAN_TO_ONE 1
#endif
float unit(float x) {
#if UNIT_NAN_TO_ONE
    // A NaN: all exponent bits set and a mantissa that is not zero, so its
    // magnitude bits are above those of an infinity (0x7F800000), whatever
    // its sign, payload or quietness.
    return (asuint(x) & 0x7FFFFFFFu) > 0x7F800000u ? 1.0 : saturate(x);
#else
    return saturate(x);
#endif
}
float3 unit3(float3 x) {
    return float3(unit(x.x), unit(x.y), unit(x.z));
}
"#;

/// Whether `U` takes a NaN to 1: `ARDEN_COMPOSE_NAN`, on unless `0`, read
/// once. A composer bakes it into its shader when it is made.
pub(super) fn nan_to_one() -> bool {
    crate::toggled!("ARDEN_COMPOSE_NAN")
}

/// The edge values of the specification's section 3, as bits.
#[cfg(test)]
pub(super) const EDGES: [u32; 23] = [
    0x7FC0_0000, // quiet NaN
    0xFFC0_0000, // negative NaN
    0x7F80_0001, // signalling NaN
    0x7FFF_FFFF, // NaN with a payload
    0x7F80_0000, // +infinity
    0xFF80_0000, // -infinity
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // the smallest denormal
    0x3F00_0000, // 0.5
    0x3F80_0000, // 1.0
    0x3F80_0001, // the next float above 1.0
    0x4000_0000, // 2.0
    0xBF00_0000, // -0.5
    0x477D_FF00, // 65023.0
    0x477E_0000, // 65024.0
    0x477E_0001, // the next float above 65024
    0x477F_E000, // 65504.0
    0x477F_F000, // 65520.0
    0x7149_F2CA, // 1e30
    0xF149_F2CA, // -1e30
    0xC77E_0000, // -65024.0
    0xC77E_0001, // the next float below -65024
];

/// `U` on the CPU, from the specification's table.
#[cfg(test)]
pub(super) fn reference(x: f32, nan_to_one: bool) -> f32 {
    if x.is_nan() {
        return if nan_to_one { 1.0 } else { 0.0 };
    }
    // `clamp` keeps -0.0 and takes the infinities to the ends.
    x.clamp(0.0, 1.0)
}

/// Whether `actual` is what `U` should give, `expected`: equal as numbers
/// (+0 and -0 alike), or 0 where a denormal was expected and the host
/// flushed it.
#[cfg(test)]
pub(super) fn agrees(actual: f32, expected: f32) -> bool {
    actual == expected || (expected.is_subnormal() && actual == 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    #[test]
    fn edge_values_are_the_specifications() {
        let f = |i: usize| f32::from_bits(EDGES[i]);
        assert!((0..4).all(|i| f(i).is_nan()));
        assert_eq!((f(4), f(5)), (f32::INFINITY, f32::NEG_INFINITY));
        assert!(f(7) == 0.0 && f(7).is_sign_negative());
        assert_eq!(f(8), f32::from_bits(1));
        assert_eq!(f(11), 1.0f32.next_up());
        assert_eq!([f(14), f(15), f(17), f(18)], [65023.0, 65024.0, 65504.0, 65520.0]);
        assert_eq!(f(16), 65024.0f32.next_up());
        assert_eq!([f(19), f(20), f(21)], [1e30, -1e30, -65024.0]);
        assert_eq!(f(22), (-65024.0f32).next_down());
    }

    /// The snippet itself, compiled with the define at 1, at 0 and left
    /// out (the default, on), run on the software adapter over the edge
    /// values: `unit` and each component of `unit3` against the table.
    /// The values come in as root constants, bit for bit, so nothing
    /// between them and `U` can change a NaN or an infinity.
    #[test]
    fn unit_follows_the_specifications_table_on_warp() {
        use crate::indirect::tests::WarpHarness;
        let n = EDGES.len();
        for define in [Some(1u8), Some(0), None] {
            let Some(mut gpu) = WarpHarness::new() else {
                eprintln!("skipping the unit clamp check: no D3D12 WARP adapter");
                return;
            };
            let prefix = define.map_or(String::new(), |d| format!("#define {DEFINE} {d}\n"));
            let source = format!(
                "{prefix}{HLSL}
cbuffer Edges : register(b0) {{ uint4 edges[6]; }};
RWByteAddressBuffer result : register(u0);
[RootSignature(\"RootConstants(num32BitConstants=24, b0), UAV(u0)\")]
[numthreads({n}, 1, 1)]
void main(uint i : SV_GroupIndex) {{
    float x = asfloat(edges[i / 4][i % 4]);
    result.Store4(i * 16, asuint(float4(unit(x), unit3(float3(x, x, x)))));
}}
"
            );
            let code = crate::host::compile(&source, s!("main"), s!("cs_5_1")).expect("the unit clamp compiles");
            let (buffer, mapped, address) = gpu.shared_buffer(16 * n as u64);
            let mut constants = [0u32; 24];
            constants[..n].copy_from_slice(&EDGES);
            // SAFETY: the bytecode outlives both calls; the buffer, root
            // signature and pipeline live until the harness's fence is
            // reached, and the mapped bytes are read after it.
            let results = unsafe {
                let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &code).unwrap();
                let pso: ID3D12PipelineState = gpu
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .unwrap();
                let l = &gpu.list;
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRoot32BitConstants(0, 24, constants.as_ptr().cast(), 0);
                l.SetComputeRootUnorderedAccessView(1, address);
                l.Dispatch(1, 1, 1);
                gpu.submit_and_wait();
                let words = std::slice::from_raw_parts(mapped.cast::<u32>(), 4 * n).to_vec();
                drop((buffer, pso, root));
                words
            };
            let on = define != Some(0);
            for (i, &bits) in EDGES.iter().enumerate() {
                let expected = reference(f32::from_bits(bits), on);
                for (k, &out) in results[4 * i..4 * i + 4].iter().enumerate() {
                    assert!(
                        agrees(f32::from_bits(out), expected),
                        "define {define:?}, input {bits:#010x}, output {k}: {out:#010x} ({}), expected {expected}",
                        f32::from_bits(out)
                    );
                }
            }
        }
    }
}
