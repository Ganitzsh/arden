//! The HDR range of pixel colour outputs (`H`,
//! the parent fork's `rebrand/CLEAN-CLAMPS.md` sections 2 and 3), through the
//! whole translation: a small pixel program writes the edge values to an
//! `R32G32B32A32_FLOAT` target, is translated, drawn on the host (the
//! hardware adapter where there is one, and WARP), and what it wrote is
//! checked against the table.
//!
//! The values are not constants the host's compiler could fold: each is a
//! literal multiplied by 1.0 made at run time (`SV_Position.x` doubled, at
//! the one pixel's centre, 0.5), so the NaN test meets a NaN it could not
//! have seen coming.
//!
//! Only the f32 branch of the lowering is reached. A pixel program's colour
//! never takes the f16 branch: compressed exports are refused, and the
//! halves are a parameter row's (vertex outputs).

use super::container::SigElement;
use super::host::{Draw, Host};
use super::{HostShader, container, emit, validator};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const LITERAL: u32 = 0xFF;

/// The edge values of the specification's section 3, as bits.
const EDGES: [u32; 23] = [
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

/// VOP2 `vdst = src0 op vsrc1`; `src0` 0xFF takes the literal after it.
const fn vop2(op: u32, vdst: u8, src0: u32, vsrc1: u8) -> u32 {
    op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | src0
}
const V_ADD_F32: u32 = 3;
const V_MUL_F32: u32 = 8;

/// What `H` should give for `f`: `None` for any NaN. With
/// `ARDEN_NAN_SCRUB=1` the scrub has made a NaN or an infinity 0 first.
fn reference(f: f32, on: bool, scrubbed: bool) -> Option<f32> {
    let f = if scrubbed && !f.is_finite() { 0.0 } else { f };
    match (on, f.is_nan()) {
        (false, true) => None,
        (false, false) => Some(f),
        (true, true) => Some(0.0),
        // `clamp` keeps -0.0 and takes the infinities to the ends.
        (true, false) => Some(f.clamp(-65024.0, 65024.0)),
    }
}

/// Bit for bit (so -0.0 stays -0.0), any NaN for a NaN, and 0 for a
/// denormal the host flushed.
fn agrees(actual: f32, expected: Option<f32>) -> bool {
    match expected {
        None => actual.is_nan(),
        Some(e) => actual.to_bits() == e.to_bits() || (e.is_subnormal() && actual == 0.0),
    }
}

/// A pixel program that writes `values` to colour target 0, translated.
fn writer(values: [u32; 4]) -> (SigElement, HostShader) {
    // v2 = SV_Position.x (input_addr: PERSP_CENTER, POS_X, POS_Y).
    let mut w = vec![0xBEFC_0380]; // s_mov_b32 m0, 0
    w.push(vop2(V_ADD_F32, 8, 256 + 2, 2)); // v8 = 2 * x: 1.0 at the pixel centre
    for (k, v) in values.into_iter().enumerate() {
        w.extend_from_slice(&[vop2(V_MUL_F32, 4 + k as u8, LITERAL, 8), v]); // v4+k = value * 1.0
    }
    w.extend_from_slice(&[0xF800_180F, 0x0706_0504]); // exp mrt0 v4, v5, v6, v7 done vm
    w.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 1 | 1 << 8 | 1 << 9,
            db_shader_control: 0,
            patches: vec![],
        },
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let pos = SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 3,
        half: false,
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let isg1 = container::signature(std::slice::from_ref(&pos), true);
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let ps = emit(&c, &native, &p, &st, &io, &res).expect("the colour writer translates");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut ps.dxil.clone()).expect("the colour writer's DXIL validates");
    }
    (pos, ps)
}

/// A vertex shader that passes `POSITION` through as `SV_Position`.
fn passthrough(pos: SigElement) -> HostShader {
    use super::bitcode::{Attr, Term};
    use super::shader::Shader;
    let mut s = Shader::new(false);
    s.inputs = vec![SigElement {
        name: "POSITION".into(),
        kind: 0,
        interp: 0,
        usage: 15,
        ..pos.clone()
    }];
    s.outputs = vec![SigElement { usage: 15, ..pos }];
    for col in 0..4 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        let v = s.op(s.entry, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), v];
        s.op(s.entry, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(s.entry, Term::Ret);
    HostShader {
        ray_queries: Default::default(),
        promoted_cbvs: Vec::new(),
        light_views: Vec::new(),
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
    }
}

#[test]
fn pixel_colour_outputs_follow_the_hdr_range_table_on_gpu() {
    // The defaults (both switches as the environment leaves them), read as
    // the lowering reads them.
    let on = std::env::var_os("ARDEN_HDR_CLAMP").is_none_or(|v| v != "0");
    let scrubbed = super::lower::nan_scrub();
    // One triangle over the whole 1x1 target.
    let vertices: [f32; 12] = [
        -1.0, -1.0, 0.5, 1.0,
        -1.0, 3.0, 0.5, 1.0,
        3.0, -1.0, 0.5, 1.0,
    ];
    let groups: Vec<[u32; 4]> = EDGES
        .chunks(4)
        .map(|g| std::array::from_fn(|k| g.get(k).copied().unwrap_or(0.5f32.to_bits())))
        .collect();
    let shaders: Vec<_> = groups.iter().map(|&g| writer(g)).collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; HDR range test skipped there");
            continue;
        };
        let mut wrong = Vec::new();
        for (group, (pos, ps)) in groups.iter().zip(&shaders) {
            let vs = passthrough(pos.clone());
            let (root, pso) = host
                .pipeline(&vs, ps)
                .unwrap_or_else(|e| panic!("{label}: colour writer pipeline failed: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: Vec::new(),
                        textures: &[],
                        buffers: &[],
                        samplers: &[],
                        vertices: &vertices,
                        stride: 16,
                        size: (1, 1),
                        mesh_groups: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: colour writer draw failed: {e}"));
            for (&bits, &out) in group.iter().zip(&texels[0]) {
                let expected = reference(f32::from_bits(bits), on, scrubbed);
                if !agrees(out, expected) {
                    wrong.push(format!(
                        "{bits:#010x}: {:#010x} ({out}), expected {expected:?}",
                        out.to_bits()
                    ));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{label}: pixel colour outputs (ARDEN_HDR_CLAMP on: {on}, NaN scrub: {scrubbed}):\n{}",
            wrong.join("\n")
        );
        eprintln!("[PASS] HDR range of {} colour values on {label}", EDGES.len());
    }
}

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
