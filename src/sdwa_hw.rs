//! Hardware differential test for the RDNA 4 SDWA lowering (src/isa/rdna4/sdwa.rs).
//!
//! SDWA exists on the RDNA 2 iGPU with the PS5's semantics, and the lowered sequence is plain
//! GFX10 code as well, so both can run side by side. For every distinct SDWA instruction shape of
//! the corpus (register numbers canonicalised, everything else kept: opcode, constants, special
//! registers, selectors, modifiers, and which operands name the same register) one small compute
//! program runs the original instruction and its lowering from identical register state on a few
//! thousand lanes and stores everything either may write: the three operand VGPRs, EXEC, VCC and
//! the scalar registers. A shape passes only if all of that is bit-identical on every lane in
//! every mode of `MODES`: wave64 and wave32, IEEE mode on and off, DX10 clamp on and off, and
//! float modes with f32 denormals flushed or kept and each rounding direction.
//!
//! Per-lane inputs are float edge cases crossed with each other (zeros, denormals, infinities,
//! quiet and signalling NaNs with payloads, values around 1), 16-bit float and integer edge
//! values in both register halves, integer and shift-count edge values, ordinary floats and
//! random bits. Scalar operands, VCC (a mask for some instructions, a value for others), EXEC
//! and SCC vary per wave. Because an equality with a constant or between a register field and
//! another operand would otherwise never hold, part of the lanes and waves get values derived
//! from the shape's own constants and from each other.
//!
//! `--controls` runs deliberately wrong lowerings through the same comparison, to show that it
//! notices them.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Wait};
use crate::isa::check::{program_insts, programs};
use crate::isa::rdna4::{sdwa, Cx};
use crate::isa::{Ext, Format, Inst};
use crate::pm4;
use std::collections::BTreeMap;

static PRE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sdwa_hw_pre.bin"));
static MID: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sdwa_hw_mid.bin"));
static POST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sdwa_hw_post.bin"));

/// Canonical registers of a test shape: VGPR operands become v1 (src0), v2 (src1), v3 (dst),
/// general SGPR operands s20, s21, s22 in order of appearance; operands that name the same
/// register still do. Special scalar registers (VCC, EXEC, ...) and constants are kept. The
/// lowering gets v8-v11 as its spare VGPRs.
const V_SRC0: u32 = 1;
const V_SRC1: u32 = 2;
const V_DST: u32 = 3;
const S_FIRST: u32 = 20;
const SPARE: u32 = 8;

const LANES: usize = 16384;
/// Output dwords per lane: the SDWA instruction's results at 0, the lowering's at 16.
const OUT_DWORDS: usize = 32;
const CAPTURED: [&str; 11] = ["v1", "v2", "v3", "exec_lo", "exec_hi", "vcc_lo", "vcc_hi", "s20", "s21", "s22", "s23"];
const NONCE_AT: usize = 27;
const NONCE_PLACEHOLDER: u32 = 0x4E4F_4E43;

/// The canonical form of an SDWA instruction and the register renaming that leads to it
/// (original number, canonical number) for VGPRs and for general SGPRs.
type Renaming = (Vec<(u32, u32)>, Vec<(u32, u32)>);

pub fn canon(i: &Inst) -> (Inst, Renaming) {
    let Ext::Sdwa(x) = i.ext else { panic!("not SDWA") };
    let mut c = i.clone();
    let mut x = x;
    let mut vmap: Vec<(u32, u32)> = Vec::new();
    let mut smap: Vec<(u32, u32)> = Vec::new();
    let mut v = |n: u32, want: u32| -> u32 {
        if let Some(&(_, c)) = vmap.iter().find(|(o, _)| *o == n) {
            return c;
        }
        vmap.push((n, want));
        want
    };
    let mut s = |n: u32| -> u32 {
        if n > 105 {
            return n;
        }
        if let Some(&(_, c)) = smap.iter().find(|(o, _)| *o == n) {
            return c;
        }
        let c = S_FIRST + smap.len() as u32;
        smap.push((n, c));
        c
    };
    let src0 = x & 0xFF;
    let n0 = if x >> 23 & 1 == 0 { v(src0, V_SRC0) } else { s(src0) };
    x = x & !0xFF | n0;
    if i.format != Format::Vop1 {
        let src1 = i.get("vsrc1");
        let n1 = if x >> 31 & 1 == 0 { v(src1, V_SRC1) } else { s(src1) };
        c.set("vsrc1", n1);
    }
    if i.format == Format::Vopc {
        if x >> 15 & 1 == 1 {
            let d = s(x >> 8 & 0x7F);
            x = x & !(0x7F << 8) | d << 8;
        }
    } else {
        let d = v(i.get("vdst"), V_DST);
        c.set("vdst", d);
    }
    c.ext = Ext::Sdwa(x);
    (c, (vmap, smap))
}

/// Applies a renaming to one lowered (VOP3) instruction; None if it names a register the
/// renaming does not cover.
fn rename(l: &Inst, (vmap, smap): &Renaming) -> Option<Inst> {
    let v = |n: u32| vmap.iter().find(|(o, _)| *o == n).map(|m| m.1);
    let s = |n: u32| if n > 105 { Some(n) } else { smap.iter().find(|(o, _)| *o == n).map(|m| m.1) };
    let mut r = l.clone();
    // Compares (the VOPC opcode range of VOP3) write an SGPR, everything else a VGPR.
    let d = l.get("vdst");
    r.set("vdst", if l.op < 0x100 { s(d)? } else { v(d)? });
    let sources: &[&str] = match l.op {
        0x148..=0x14A => &["src0", "src1", "src2"],
        0x180..=0x1FF => &["src0"],
        _ => &["src0", "src1"],
    };
    for f in sources {
        let n = l.get(f);
        r.set(f, if n >= 256 { 256 + v(n - 256)? } else { s(n)? });
    }
    Some(r)
}

/// Every distinct canonical SDWA instruction of the corpus with its use count. Also checks that
/// testing the canonical form tests what the encoder emits: for every SDWA instruction of every
/// program, its lowering (with that program's spare VGPRs) must be the lowering of its canonical
/// form with the registers renamed.
pub fn shapes() -> Result<Vec<(Inst, usize)>, String> {
    let mut m: BTreeMap<(Format, u16, [u32; 2], u32), usize> = BTreeMap::new();
    for (h, code) in programs() {
        let insts = program_insts(&code).0;
        let cx = Cx { tmp: crate::isa::regs::vgpr_count(&insts) };
        for (at, i) in &insts {
            let Ext::Sdwa(_) = i.ext else { continue };
            let (c, (mut vmap, smap)) = canon(i);
            vmap.extend((0..4).map(|k| (cx.tmp + k, SPARE + k)));
            let real = sdwa::lower(i, &cx);
            let shape = sdwa::lower(&c, &Cx { tmp: SPARE });
            let same = match (&real, &shape) {
                (Ok(a), Ok(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| rename(a, &(vmap.clone(), smap.clone())).as_ref() == Some(b)),
                (Err(a), Err(b)) => a == b,
                _ => false,
            };
            if !same {
                return Err(format!("{h}+{:#x}: the lowering of {} is not the lowering of its canonical form {}", at * 4, hex(i), describe(&c)));
            }
            let Ext::Sdwa(x) = c.ext else { unreachable!() };
            *m.entry((c.format, c.op, c.w, x)).or_default() += 1;
        }
    }
    Ok(m.into_iter().map(|((format, op, w, x), n)| (Inst { format, op, w, ext: Ext::Sdwa(x), literal: None, nsa: vec![] }, n)).collect())
}

/// Shapes the corpus does not contain, for `--synthetic`: one corpus shape of every opcode and
/// operand kind (VGPR, SGPR, special register, integer or float constant, per operand) with each
/// other source selector (with and without sign extension), each other destination selector,
/// each neg/abs combination, clamp and output multiplier, and a few random combinations of
/// those. Only bits of the SDWA dword change, never a register number or the length of the
/// instruction. They show how far the lowering holds beyond the corpus, and where it must
/// refuse instead.
fn synthetic(corpus: &[(Inst, usize)]) -> Vec<(Inst, usize)> {
    let key = |i: &Inst| {
        let Ext::Sdwa(x) = i.ext else { unreachable!() };
        (i.format, i.op, i.w, x)
    };
    let kind = |scalar: u32, n: u32| match (scalar, n) {
        (0, _) => 0,
        (_, 0..=105) => 1,
        (_, 128..=208) => 2,
        (_, 240..=248) => 3,
        _ => 4 + n,
    };
    let mut seen: std::collections::BTreeSet<_> = corpus.iter().map(|(i, _)| key(i)).collect();
    let mut bases = std::collections::BTreeSet::new();
    let mut r = Rng(0x5DEE_CE66_D1CE_4E5D);
    let mut out = Vec::new();
    for (i, _) in corpus {
        let Ext::Sdwa(x) = i.ext else { unreachable!() };
        let two = i.format != Format::Vop1;
        let vopc = i.format == Format::Vopc;
        let k1 = if two { kind(x >> 31, i.get("vsrc1")) } else { 0 };
        if !bases.insert((i.format, i.op, kind(x >> 23 & 1, x & 0xFF), k1)) {
            continue;
        }
        // (selector, sign extension) of a source; (selector, unused) of the destination.
        let sources: Vec<u32> = (0..=6).flat_map(|sel| (0..=1).map(move |sext| sel | sext << 3)).filter(|v| *v != (6 | 1 << 3)).collect();
        let dests = [6, 0 | 2 << 3, 1 | 2 << 3, 2 | 2 << 3, 3 | 2 << 3, 4 | 2 << 3, 5 | 2 << 3];
        let src = |x: u32, k: u32, v: u32| x & !(0xF << (16 + 8 * k)) | v << (16 + 8 * k);
        let mods = |x: u32, k: u32, v: u32| x & !(3 << (20 + 8 * k)) | v << (20 + 8 * k);
        let dst = |x: u32, v: u32| x & !(0x1F << 8) | v << 8;
        let result = |x: u32, v: u32| x & !(7 << 13) | v << 13;
        let mut variants = Vec::new();
        variants.extend(sources.iter().map(|&v| src(x, 0, v)));
        variants.extend((0..4).map(|v| mods(x, 0, v)));
        if two {
            variants.extend(sources.iter().map(|&v| src(x, 1, v)));
            variants.extend((0..4).map(|v| mods(x, 1, v)));
        }
        if !vopc {
            variants.extend(dests.iter().map(|&v| dst(x, v)));
            variants.extend((0..8).map(|v| result(x, v)));
        }
        for _ in 0..12 {
            let mut v = mods(src(x, 0, r.of(&sources)), 0, r.next() % 4);
            if two {
                v = mods(src(v, 1, r.of(&sources)), 1, r.next() % 4);
            }
            if !vopc {
                v = result(dst(v, r.of(&dests)), r.next() % 8);
            }
            variants.push(v);
        }
        for v in variants {
            let c = Inst { ext: Ext::Sdwa(v), ..i.clone() };
            if seen.insert(key(&c)) {
                out.push((c, 0));
            }
        }
    }
    out
}

fn hex(i: &Inst) -> String {
    let mut w = Vec::new();
    i.encode(&mut w);
    w.iter().map(|d| format!("{d:08x}")).collect::<Vec<_>>().join(" ")
}

/// A scalar-space operand (SGPR, special register or inline constant) roughly as LLVM writes it.
fn scalar_text(n: u32) -> String {
    match n {
        0..=105 => format!("s{n}"),
        106 => "vcc_lo".into(),
        107 => "vcc_hi".into(),
        108..=123 => format!("ttmp{}", n - 108),
        124 => "m0".into(),
        125 => "null".into(),
        126 => "exec_lo".into(),
        127 => "exec_hi".into(),
        128..=192 => format!("{}", n - 128),
        193..=208 => format!("-{}", n - 192),
        240..=247 => ["0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"][n as usize - 240].into(),
        248 => "0.15915494".into(),
        253 => "src_scc".into(),
        _ => format!("<{n}>"),
    }
}

/// Text of an SDWA instruction for reports.
pub fn describe(i: &Inst) -> String {
    let sel = |s: u32| ["BYTE_0", "BYTE_1", "BYTE_2", "BYTE_3", "WORD_0", "WORD_1", "DWORD", "?"][s as usize];
    let x = |f: &str| i.ext_get(f);
    let operand = |reg: u32, scalar: u32, sext: u32, neg: u32, abs: u32| {
        let mut t = if scalar == 1 { scalar_text(reg) } else { format!("v{reg}") };
        if sext == 1 {
            t = format!("sext({t})");
        }
        if abs == 1 {
            t = format!("|{t}|");
        }
        if neg == 1 {
            t = format!("-{t}");
        }
        t
    };
    let mut ops = Vec::new();
    let mut tail = String::new();
    if i.format == Format::Vopc {
        if !i.name().starts_with("v_cmpx") {
            ops.push(if x("sd") == 1 { scalar_text(x("sdst")) } else { "vcc".into() });
        }
    } else {
        ops.push(format!("v{}", i.get("vdst")));
        if x("clamp") == 1 {
            tail += " clamp";
        }
        tail += ["", " mul:2", " mul:4", " div:2"][x("omod") as usize];
        tail += &format!(" dst_sel:{} dst_unused:{}", sel(x("dst_sel")), ["UNUSED_PAD", "UNUSED_SEXT", "UNUSED_PRESERVE", "?"][x("dst_unused") as usize]);
    }
    ops.push(operand(x("src0"), x("s0"), x("src0_sext"), x("src0_neg"), x("src0_abs")));
    tail += &format!(" src0_sel:{}", sel(x("src0_sel")));
    if i.format != Format::Vop1 {
        ops.push(operand(i.get("vsrc1"), x("s1"), x("src1_sext"), x("src1_neg"), x("src1_abs")));
        tail += &format!(" src1_sel:{}", sel(x("src1_sel")));
    }
    format!("{}_sdwa {}{tail}", i.name(), ops.join(", "))
}

/// `isa-sdwa-shapes`: every shape with its use count, encoding, text and what the RDNA 4
/// encoder makes of it (target dwords, or why not).
pub fn cmd_shapes() -> Result<(), String> {
    let sh = shapes()?;
    let cx = Cx { tmp: SPARE };
    for (i, n) in &sh {
        let target = match crate::isa::rdna4::lower_inst(i, &cx) {
            Ok(w) => w.iter().map(|d| format!("{d:08x}")).collect::<Vec<_>>().join(" "),
            Err(why) => format!("not lowered: {why}"),
        };
        println!("{n}\t{}\t{}\t{}\t{target}", i.name(), hex(i), describe(i));
    }
    eprintln!("{} shapes", sh.len());
    Ok(())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    /// A normal f32 with an exponent near zero, so that sums and products round instead of
    /// overflowing.
    fn moderate_f32(&mut self) -> u32 {
        let r = self.next();
        (r & 0x807F_FFFF) | (120 + (self.next() % 16)) << 23
    }
    fn moderate_f16(&mut self) -> u32 {
        let r = self.next();
        (r & 0x83FF) | (11 + (r >> 16) % 9) << 10
    }
    fn of(&mut self, pool: &[u32]) -> u32 {
        pool[self.next() as usize % pool.len()]
    }
}

const F32_EDGES: [u32; 32] = [
    0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF, 0x0080_0000, 0x8080_0000, // zeros, denormals, least normals
    0x3F80_0000, 0xBF80_0000, 0x3F00_0000, 0xBF00_0000, 0x4000_0000, 0xC080_0000, 0x3F7F_FFFF, 0x3F80_0001, // 1, 0.5, 2, -4, 1 -/+ ulp
    0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0xFF80_1234, // max, inf, qNaN, sNaN
    0x7FC1_2345, 0xFFFF_FFFF, 0x4F00_0000, 0xCF00_0000, 0x4F80_0000, 0x4B80_0000, 0x3EAA_AAAB, 0x4049_0FDB, // NaN payloads, 2^31, 2^32, 2^24
];
const H16_EDGES: [u32; 32] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x3800, 0x4000, 0x3BFF, 0x3C01, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, // f16 zero .. inf
    0x7C01, 0xFC01, 0x7E00, 0xFE00, 0x7FFF, 0xFFFF, 0x00FF, 0x0080, 0x007F, 0x0100, 0x7F80, 0x80FF, 0xFF00, 0x8080, 0x3555, 0x4248, // NaNs, byte edges
];
const INT_EDGES: [u32; 32] = [
    0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 24, 31, 32, 33, 63, 64, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x1_0000, 0xFF_FFFF,
    0x100_0000, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFE, 0xFFFF_0000,
];

/// The 32-bit value of an inline constant operand code, and its 16-bit form if it is a float.
fn constant_values(code: u32) -> Vec<u32> {
    match code {
        128..=192 => vec![code - 128],
        193..=208 => vec![(code as i32 - 192).wrapping_neg() as u32],
        240..=247 => {
            let f = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][code as usize - 240];
            let h = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400][code as usize - 240];
            vec![f.to_bits(), h]
        }
        248 => vec![0x3E22_F983],
        _ => vec![],
    }
}

/// Values worth meeting exactly for one shape: its constants, their neighbours and negations.
fn hints(i: &Inst) -> Vec<u32> {
    let mut h = vec![0, 1, u32::MAX, 0x3F80_0000, 0x8000_0000];
    // Where conversions round, saturate or leave a byte or word: the largest f16 and the values
    // that round to it or to infinity, the f16 denormal range, 2^31 and 2^32, halves, 255/256,
    // 65535/65536.
    h.extend([
        0x477F_E000, 0x477F_EFFF, 0x477F_F000, 0xC77F_F001, 0x3380_0000, 0x3300_0000, 0x3300_0001, 0x3880_0000, 0x387F_FFFF, 0x4EFF_FFFF,
        0xCF00_0001, 0x4F7F_FFFF, 0x3EFF_FFFF, 0x3FC0_0000, 0xC020_0000, 0x437F_0000, 0x437F_8000, 0x4380_0000, 0x477F_FF00, 0x4780_0000,
    ]);
    let mut codes = Vec::new();
    if i.ext_get("s0") == 1 {
        codes.push(i.ext_get("src0"));
    }
    if i.format != Format::Vop1 && i.ext_get("s1") == 1 {
        codes.push(i.get("vsrc1"));
    }
    for c in codes.into_iter().flat_map(constant_values) {
        h.extend([c, c.wrapping_add(1), c.wrapping_sub(1), c ^ 0x8000_0000, c ^ 0x8000]);
    }
    h
}

/// (first bit, mask) of sub-dword field `k`: four bytes, then two words.
fn subfield(k: usize) -> (u32, u32) {
    if k % 6 < 4 { (8 * (k % 6) as u32, 0xFF) } else { (16 * (k % 6 - 4) as u32, 0xFFFF) }
}

/// Per-lane inputs (a, b, c, unused) and per-wave scalars (s20-s23 initial values, VCC, the EXEC
/// mask). `seed` varies the random parts and rotates the pools between runs; `hint` values are
/// planted in some waves and lanes. The random stream does not depend on the hints, so all
/// other lanes are the same for every shape.
fn inputs(seed: u32, per_wave: usize, hint: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed as u64) << 32 | seed as u64 + 1);
    let pick = |r: &mut Rng, kind: usize, n: usize| {
        let (composed, moderate) = (r.of(&H16_EDGES) << 16 | r.of(&H16_EDGES), r.moderate_f32());
        match kind % 4 {
            0 => F32_EDGES[n % 32],
            1 => INT_EDGES[n % 32],
            2 => composed,
            _ => moderate,
        }
    };
    let waves = LANES / per_wave;
    let mut scalars = Vec::with_capacity(waves * 8);
    for w in 0..waves {
        let mut sa = pick(&mut r, w, w / 4 + seed as usize * 5);
        let (kb, nb) = (r.next() as usize, r.next() as usize);
        let mut sb = pick(&mut r, kb, nb);
        let (sc, sd) = (r.next(), r.next());
        // VCC: random mask bits in half of the waves, a value like the other scalars in the rest.
        let (mut vcc_lo, mut vcc_hi) = (r.next(), r.next());
        let (kl, nl, kh, nh) = (r.next() as usize, r.next() as usize, r.next() as usize, r.next() as usize);
        let (pl, ph) = (pick(&mut r, kl, nl), pick(&mut r, kh, nh));
        if (w / 4) % 2 == 1 {
            (vcc_lo, vcc_hi) = (pl, ph);
        }
        let h = |n: usize| hint[n % hint.len()];
        match w % 16 {
            6 | 14 => sa = h(w / 8),
            7 | 15 => (vcc_lo, vcc_hi) = (h(w / 8), h(w / 8 + 1 + w / 64)),
            3 => sb = h(w / 16),
            11 => sb = sa,
            12 => sb = sa ^ 1,
            13 => vcc_hi = vcc_lo,
            10 => vcc_lo = sa,
            _ => {}
        }
        let rnd = [r.next(), r.next()];
        let exec = match w {
            5 => [0, 0],
            _ if (w / 2) % 4 == 1 => rnd,
            _ => [u32::MAX, u32::MAX],
        };
        scalars.extend([sa, sb, sc, sd, vcc_lo, vcc_hi, exec[0], exec[1]]);
    }
    let mut lanes = Vec::with_capacity(LANES * 4);
    for i in 0..LANES {
        let (j, k) = (i % 32, (i / 32 + seed as usize) % 32);
        let h16 = |r: &mut Rng| {
            let (e, m) = (r.of(&H16_EDGES), r.moderate_f16());
            if r.next() & 1 == 0 { e } else { m }
        };
        let (mut a, mut b, c);
        match (i / 1024) % 4 {
            // Every pair of float edge cases.
            0 => {
                a = F32_EDGES[j];
                b = F32_EDGES[(j + k) % 32];
                c = r.next();
            }
            // Every pair of 16-bit edge cases in the high words; edge cases or ordinary f16
            // values in the low words.
            1 => {
                a = H16_EDGES[j] << 16 | h16(&mut r);
                b = H16_EDGES[(j + k) % 32] << 16 | h16(&mut r);
                c = h16(&mut r) << 16 | h16(&mut r);
            }
            // Every pair of integer edge cases (shift counts, byte and word boundaries).
            2 => {
                a = INT_EDGES[j];
                b = INT_EDGES[(j + k) % 32];
                let (e, x) = (r.of(&INT_EDGES), r.next());
                c = if x & 1 == 0 { e } else { x };
            }
            // Ordinary floats and random bits.
            _ => {
                let (fa, fb, xa, xb) = (r.moderate_f32(), r.moderate_f32(), r.next(), r.next());
                (a, b) = if i % 2 == 0 { (fa, fb) } else { (xa, xb) };
                c = r.next();
            }
        }
        // The second half of the lanes has the two operands exchanged and mixes the pools; some
        // of its lanes meet the hints and the wave's scalars, exactly or in a sub-dword field,
        // or have one operand equal to a field of the other.
        let (noise, fe, ie) = (r.next(), r.of(&F32_EDGES), r.of(&INT_EDGES));
        if i >= LANES / 2 {
            std::mem::swap(&mut a, &mut b);
            let n = i / 16;
            let h = hint[n % hint.len()];
            let s = scalars[i / per_wave * 8 + [0, 1, 4, 5][n % 4]];
            let (first, mask) = subfield(n / 2);
            let planted = |v: u32| noise & !(mask << first) | (v & mask) << first;
            let part = |v: u32| {
                let f = v >> first & mask;
                // Zero- or sign-extended.
                if (n / 12) % 2 == 0 || f & (mask + 1) >> 1 == 0 { f } else { f | !mask }
            };
            match (i % 16, n % 2) {
                (3, _) => b = fe,
                (6, _) => a = ie,
                (9, _) => a = h,
                (10, _) => b = h,
                (11, 0) => a = planted(h),
                (11, _) => b = planted(h),
                (12, _) => b = s,
                (13, _) => a = s,
                (14, 0) => a = planted(s),
                (14, _) => b = planted(s),
                (15, 0) => b = part(a),
                (15, _) => a = part(b),
                _ => {}
            }
        }
        lanes.extend([a, b, c, 0]);
    }
    (lanes, scalars)
}

fn dwords(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The test program for one shape: prologue, SDWA instruction, capture and reset, lowered
/// sequence, capture and end. `nonce` replaces the placeholder literal of the last part.
fn program(orig: &Inst, lowered: &[Inst], nonce: u32) -> Vec<u32> {
    let mut code = dwords(PRE);
    orig.encode(&mut code);
    code.extend(dwords(MID));
    for l in lowered {
        l.encode(&mut code);
    }
    let post = dwords(POST);
    assert_eq!(post.iter().filter(|d| **d == NONCE_PLACEHOLDER).count(), 1);
    code.extend(post.iter().map(|&d| if d == NONCE_PLACEHOLDER { nonce } else { d }));
    code
}

/// How a dispatch is set up. `float_mode` is the FLOAT_MODE field of COMPUTE_PGM_RSRC1: bits 0-1
/// round f32 (0 nearest even, 1 up, 2 down, 3 toward zero), bits 2-3 round f16/f64, bits 4-5
/// f32 denormals (0 flushed, 3 kept), bits 6-7 f16/f64 denormals.
#[derive(Clone, Copy)]
struct Mode {
    wave32: bool,
    ieee: bool,
    dx10_clamp: bool,
    float_mode: u32,
}

const fn mode(wave32: bool, ieee: bool, dx10_clamp: bool, float_mode: u32) -> Mode {
    Mode { wave32, ieee, dx10_clamp, float_mode }
}

/// The modes every shape runs in. The first four are the default float mode (f32 denormals
/// flushed, round to nearest) in both wave sizes with IEEE on and off; the rest vary what else a
/// program's mode can differ in: clamp of NaN, denormals, rounding direction.
const MODES: [Mode; 11] = [
    mode(false, true, true, 0xC0),
    mode(true, true, true, 0xC0),
    mode(false, false, true, 0xC0),
    mode(true, false, true, 0xC0),
    mode(false, true, false, 0xC0),
    mode(true, false, false, 0xC0),
    mode(false, false, true, 0xF0),
    mode(true, true, true, 0xF0),
    mode(false, false, false, 0xFF),
    mode(true, false, true, 0x05),
    mode(false, true, true, 0xCA),
];

impl Mode {
    fn per_wave(&self) -> usize {
        if self.wave32 { 32 } else { 64 }
    }

    fn name(&self) -> String {
        let on = |b: bool| if b { "on" } else { "off" };
        format!("wave{} ieee {} dx10 clamp {} float mode {:#04x}", if self.wave32 { 32 } else { 64 }, on(self.ieee), on(self.dx10_clamp), self.float_mode)
    }
}

struct Rig<'d> {
    ctx: crate::amdgpu::Context<'d>,
    code: Buffer<'d>,
    out: Buffer<'d>,
    lanes: Buffer<'d>,
    scalars: Buffer<'d>,
    ib: Buffer<'d>,
    ib_len: usize,
    nonce: u32,
    mode: Mode,
    seed: u32,
    /// The inputs of the last run (lanes, scalars).
    inputs: (Vec<u32>, Vec<u32>),
}

impl<'d> Rig<'d> {
    fn new(dev: &'d crate::amdgpu::Device) -> Result<Rig<'d>, String> {
        Ok(Rig {
            ctx: dev.context()?,
            code: dev.alloc(4096, DOMAIN_GTT)?,
            out: dev.alloc((LANES * OUT_DWORDS * 4) as u64, DOMAIN_GTT)?,
            lanes: dev.alloc((LANES * 16) as u64, DOMAIN_GTT)?,
            scalars: dev.alloc((LANES / 32 * 32) as u64, DOMAIN_GTT)?,
            ib: dev.alloc(4096, DOMAIN_GTT)?,
            ib_len: 0,
            nonce: 0x5D00_0000,
            mode: MODES[0],
            seed: 0,
            inputs: (vec![], vec![]),
        })
    }

    fn set_mode(&mut self, m: Mode, seed: u32) {
        (self.mode, self.seed) = (m, seed);
        let threads = m.per_wave() as u32;
        let mut rsrc1 = pm4::rsrc1(16, m.wave32);
        if !m.ieee {
            rsrc1 &= !(1 << 23);
        }
        if !m.dx10_clamp {
            rsrc1 &= !(1 << 21);
        }
        rsrc1 = rsrc1 & !(0xFF << 12) | m.float_mode << 12;
        let d = pm4::Dispatch {
            code_va: self.code.va,
            rsrc1,
            rsrc2: pm4::rsrc2(7, [true, false, false], 0),
            rsrc3: 0,
            threads: [threads, 1, 1],
            groups: [LANES as u32 / threads, 1, 1],
            user_data: vec![
                self.out.va as u32, (self.out.va >> 32) as u32, self.lanes.va as u32, (self.lanes.va >> 32) as u32,
                self.scalars.va as u32, (self.scalars.va >> 32) as u32, threads,
            ],
            wave32: m.wave32,
        };
        let mut s = pm4::Stream::default();
        d.emit(&mut s);
        s.pad();
        self.ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);
        self.ib_len = s.dw.len();
    }

    /// Runs one shape; returns the lanes (index, captured register, SDWA value, lowered value)
    /// that differ, at most `keep` of them, and the total number of differing lanes.
    fn run(&mut self, orig: &Inst, lowered: &[Inst], keep: usize) -> Result<(Vec<(usize, usize, u32, u32)>, usize), String> {
        self.nonce += 1;
        self.inputs = inputs(self.seed, self.mode.per_wave(), &hints(orig));
        let (l, s) = &self.inputs;
        self.lanes.dwords()[..l.len()].copy_from_slice(l);
        self.scalars.dwords()[..s.len()].copy_from_slice(s);
        let code = program(orig, lowered, self.nonce);
        if code.len() * 4 > 4096 {
            return Err("test program too long".into());
        }
        self.code.dwords()[..code.len()].copy_from_slice(&code);
        match self.ctx.submit_and_wait(&self.ib, self.ib_len, &[&self.code, &self.out, &self.lanes, &self.scalars, &self.ib], crate::TIMEOUT)? {
            Wait::Done(_) => {}
            Wait::TimedOut => return Err(format!("timed out, reset flags {:#x}", self.ctx.reset_flags())),
        }
        let nonce = self.nonce;
        let out = self.out.dwords();
        let (mut diffs, mut bad_lanes) = (Vec::new(), 0);
        for lane in 0..LANES {
            let o = &out[lane * OUT_DWORDS..][..OUT_DWORDS];
            if o[NONCE_AT] != nonce {
                return Err(format!("lane {lane} was not written by this program"));
            }
            if o[..CAPTURED.len()] != o[16..16 + CAPTURED.len()] {
                bad_lanes += 1;
                for k in 0..CAPTURED.len() {
                    if o[k] != o[16 + k] && diffs.len() < keep {
                        diffs.push((lane, k, o[k], o[16 + k]));
                    }
                }
            }
        }
        Ok((diffs, bad_lanes))
    }
}

/// Deliberately wrong variants of a lowered sequence, for `--controls`: the comparison must
/// notice each of them.
fn mutations(low: &[Inst]) -> Vec<(&'static str, Vec<Inst>)> {
    let mut m = vec![("nothing emitted", vec![])];
    // Another register or constant in place of the first one (never an operand code that
    // changes the instruction's length or is not a valid source).
    let other = |s: u32| match s {
        0..=105 | 106..=107 | 240..=247 | 256..=511 => Some(s ^ 1),
        128..=191 => Some(s + 1),
        _ => None,
    };
    for f in ["src0", "src1"] {
        if let Some(o) = other(low[0].get(f)) {
            let mut v = low.to_vec();
            v[0].set(f, o);
            m.push(("an operand replaced by its neighbour", v));
            break;
        }
    }
    // neg/abs dropped (VOP3a only; VOP3b has an SGPR number in the abs bits).
    let has_mods = |i: &Inst| !crate::isa::rdna4::vop3b(i.name()) && (i.get("neg") != 0 || i.get("abs") != 0);
    if low.iter().any(has_mods) {
        let mut v = low.to_vec();
        for i in v.iter_mut().filter(|i| has_mods(i)) {
            i.set("neg", 0);
            i.set("abs", 0);
        }
        m.push(("neg/abs dropped", v));
    }
    // clamp/omod dropped.
    let has_out = |i: &Inst| i.get("clamp") != 0 || i.get("omod") != 0;
    if low.iter().any(has_out) {
        let mut v = low.to_vec();
        for i in v.iter_mut().filter(|i| has_out(i)) {
            i.set("clamp", 0);
            i.set("omod", 0);
        }
        m.push(("clamp/omod dropped", v));
    }
    // One more bit in a mask or sign-bit literal.
    if low.iter().any(|i| i.literal.is_some()) {
        let mut v = low.to_vec();
        for i in v.iter_mut() {
            i.literal = i.literal.map(|l| l ^ 0x0100_0100);
        }
        m.push(("literal with two bits flipped", v));
    }
    // A field extraction or insertion shift moved by one bit.
    if low.len() > 1 {
        let mut v = low.to_vec();
        let f = if v[0].op == 0x148 || v[0].op == 0x149 { "src2" } else { "src0" };
        let k = if f == "src2" { 0 } else { v.len() - 2 };
        if (129..=192).contains(&v[k].get(f)) {
            let w = v[k].get(f);
            v[k].set(f, w - 1);
            m.push(("field narrowed or moved by one bit", v));
        }
    }
    // Sign and zero extension exchanged, in every field extraction (v_bfe_u32 / v_bfe_i32).
    if low.iter().any(|i| i.op == 0x148 || i.op == 0x149) {
        let mut v = low.to_vec();
        for i in v.iter_mut().filter(|i| i.op == 0x148 || i.op == 0x149) {
            i.op ^= 1;
            let op = i.op as u32;
            i.set("op", op);
        }
        m.push(("sign and zero extension exchanged", v));
    }
    // An implicit operand routed to another register: the mask of v_cndmask_b32 and the
    // carry-out of v_add_co_ci_u32 (s22 instead of VCC), the destination of a compare (s23
    // instead), and v_cmpx made a plain compare into VCC (the v_cmpx opcodes are the v_cmp ones
    // plus 0x10).
    if let Some(k) = low.iter().position(|i| i.op == 0x101 || i.op == 0x128 || i.op < 0x100) {
        let mut v = low.to_vec();
        let i = &mut v[k];
        match i.op {
            0x101 => i.set("src2", 22),
            0x128 => i.w[0] = i.w[0] & !(0x7F << 8) | 22 << 8,
            _ if i.get("vdst") == 126 => {
                i.op -= 0x10;
                let op = i.op as u32;
                i.set("op", op);
                i.set("vdst", 106);
            }
            _ => i.set("vdst", 23),
        }
        m.push(("an implicit operand or mask destination misrouted", v));
    }
    // A preserved destination zero-filled instead: v_bfi_b32 merges with 0 instead of the old
    // destination.
    if let Some(k) = low.iter().position(|i| i.op == 0x14A) {
        let mut v = low.to_vec();
        v[k].set("src2", 128);
        m.push(("unused destination bits zeroed instead of preserved", v));
    }
    // Only valid code may reach the hardware: every variant must decode back to itself, with
    // the same instruction boundaries.
    m.retain(|(_, v)| {
        let mut w = Vec::new();
        v.iter().for_each(|i| i.encode(&mut w));
        let (back, err) = crate::isa::decode(&w);
        err.is_none() && back.len() == v.len() && back.iter().zip(v).all(|((_, a), b)| a == b)
    });
    m
}

/// `sdwa-hw --controls`: runs deliberately wrong lowerings through the same comparison and
/// lists the ones it does not notice (only wrong variants that happen to be equivalent may be
/// listed, e.g. a changed operand of an instruction that ignores it, or the other extension of
/// a field when only bits inside the field's width reach the result).
fn controls(sh: &[(Inst, usize)], rig: &mut Rig, modes: &[Mode]) -> Result<(), String> {
    let cx = Cx { tmp: SPARE };
    let mut tally: BTreeMap<&'static str, (usize, usize, Vec<String>)> = BTreeMap::new();
    let mut variants: Vec<(usize, &'static str, Vec<Inst>, bool)> = Vec::new();
    for (si, (inst, _)) in sh.iter().enumerate() {
        if let Ok(low) = sdwa::lower(inst, &cx) {
            variants.extend(mutations(&low).into_iter().map(|(k, v)| (si, k, v, false)));
        }
    }
    for (mi, m) in modes.iter().enumerate() {
        rig.set_mode(*m, mi as u32);
        for (si, _, low, caught) in variants.iter_mut().filter(|v| !v.3) {
            let inst = &sh[*si].0;
            *caught = rig.run(inst, low, 0).map_err(|e| format!("{} [{}], {}: {e}", describe(inst), hex(inst), m.name()))?.1 > 0;
        }
    }
    for (si, kind, low, caught) in &variants {
        let t = tally.entry(kind).or_default();
        t.0 += 1;
        if !caught {
            t.1 += 1;
            t.2.push(format!("{} -> {}", describe(&sh[*si].0), low.iter().map(hex).collect::<Vec<_>>().join(" | ")));
        }
    }
    for (kind, (n, missed, list)) in &tally {
        println!("{kind}: {} of {n} wrong variants noticed, {missed} not", n - missed);
        for l in list.iter().take(40) {
            println!("    not noticed: {l}");
        }
    }
    Ok(())
}

/// `sdwa-hw [--only <text>] [--dump <n>] [--controls] [--print] [--synthetic]`: the differential
/// test over all corpus shapes, or with `--synthetic` over shapes the corpus does not contain
/// (see `synthetic`). `--only` keeps shapes whose description or encoding contains the text;
/// `--dump n` also prints n evenly spaced lanes of each shape (inputs and both results), for
/// looking at what the hardware does; `--controls` runs the wrong variants instead; `--print`
/// writes the programs (or, with `--controls`, the wrong variants) as byte lists for a
/// disassembler and does not open the device.
pub fn cmd_hw(args: &[String]) -> Result<(), String> {
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|p| args.get(p + 1)).cloned();
    let only = opt("--only");
    let dump: usize = opt("--dump").and_then(|d| d.parse().ok()).unwrap_or(0);
    let mut sh = shapes()?;
    let synthetic_run = args.iter().any(|a| a == "--synthetic");
    if synthetic_run {
        sh = synthetic(&sh);
    }
    if let Some(t) = &only {
        sh.retain(|(i, _)| describe(i).contains(t.as_str()) || hex(i).contains(t.as_str()));
    }
    let cx = Cx { tmp: SPARE };
    if args.iter().any(|a| a == "--print") {
        // The test programs as byte lists for a disassembler, without touching the GPU. With
        // --controls: the wrong variants alone, one per line.
        let bytes = |w: Vec<u32>| w.iter().flat_map(|d| d.to_le_bytes()).map(|b| format!("0x{b:02x}")).collect::<Vec<_>>().join(",");
        for (inst, _) in &sh {
            let Ok(low) = sdwa::lower(inst, &cx) else { continue };
            if args.iter().any(|a| a == "--controls") {
                for (_, v) in mutations(&low).into_iter().filter(|m| !m.1.is_empty()) {
                    let mut w = Vec::new();
                    v.iter().for_each(|i| i.encode(&mut w));
                    println!("{}", bytes(w));
                }
                continue;
            }
            let bytes: Vec<String> = program(inst, &low, 0).iter().flat_map(|d| d.to_le_bytes()).map(|b| format!("0x{b:02x}")).collect();
            println!("{}", bytes.join(","));
        }
        return Ok(());
    }
    let dev = crate::open()?;
    let mut rig = Rig::new(&dev)?;
    // The synthetic shapes run in a cross-section of the modes.
    let modes: Vec<Mode> = if synthetic_run { vec![MODES[0], MODES[3], MODES[6]] } else { MODES.to_vec() };
    if args.iter().any(|a| a == "--controls") {
        return controls(&sh, &mut rig, &modes);
    }
    // Per shape: None = passed so far, Some(text) = first failure.
    let mut failed: Vec<Option<String>> = vec![None; sh.len()];
    let mut not_lowered: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut lengths: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut dispatches = 0usize;
    for (mi, m) in modes.iter().enumerate() {
        rig.set_mode(*m, mi as u32);
        for (si, (inst, uses)) in sh.iter().enumerate() {
            let low = match sdwa::lower(inst, &cx) {
                Ok(l) => l,
                Err(why) => {
                    if mi == 0 {
                        let e = not_lowered.entry(why).or_default();
                        e.0 += 1;
                        e.1 += uses;
                    }
                    continue;
                }
            };
            if mi == 0 {
                let e = lengths.entry(low.len()).or_default();
                e.0 += 1;
                e.1 += uses;
            }
            if failed[si].is_some() {
                continue;
            }
            let (diffs, bad) = rig.run(inst, &low, 6).map_err(|e| format!("{} [{}], {}: {e}", describe(inst), hex(inst), m.name()))?;
            dispatches += 1;
            let (lanes_in, scalars_in) = rig.inputs.clone();
            let show = |lane: usize| {
                let (l, s) = (&lanes_in[lane * 4..][..3], &scalars_in[lane / m.per_wave() * 8..][..8]);
                format!(
                    "lane {lane}: a {:08x} b {:08x} c {:08x}  s20 {:08x} s21 {:08x} vcc {:08x}:{:08x} exec mask {:08x}:{:08x}",
                    l[0], l[1], l[2], s[0], s[1], s[5], s[4], s[7], s[6]
                )
            };
            if dump > 0 {
                println!("{} [{}], {}", describe(inst), hex(inst), m.name());
                for l in &low {
                    println!("    -> {}", hex(l));
                }
                let out = rig.out.dwords();
                for lane in (0..LANES).step_by(LANES / dump.max(1)).take(dump) {
                    let o = &out[lane * OUT_DWORDS..][..OUT_DWORDS];
                    println!("  {}\n     sdwa    {:08x?}\n     lowered {:08x?}", show(lane), &o[..CAPTURED.len()], &o[16..16 + CAPTURED.len()]);
                }
            }
            if bad > 0 {
                let mut t = format!("{} [{}], {} uses: {bad} of {LANES} lanes differ in {}", describe(inst), hex(inst), uses, m.name());
                for l in &low {
                    t += &format!("\n    -> {}", hex(l));
                }
                for (lane, k, a, b) in diffs {
                    t += &format!("\n    {}: {} sdwa {a:08x} lowered {b:08x}", show(lane), CAPTURED[k]);
                }
                failed[si] = Some(t);
            }
        }
    }
    let lowered: usize = lengths.values().map(|v| v.0).sum();
    let bad: Vec<&String> = failed.iter().flatten().collect();
    println!("{} SDWA shapes ({} instructions in the corpus), {dispatches} dispatches of {LANES} lanes", sh.len(), sh.iter().map(|s| s.1).sum::<usize>());
    for (n, (shapes, uses)) in &lengths {
        println!("  lowered to {n} instruction(s): {shapes} shapes, {uses} uses");
    }
    for (why, (shapes, uses)) in &not_lowered {
        println!("  not lowered: {why}: {shapes} shapes, {uses} uses");
    }
    if synthetic_run {
        println!("(synthetic shapes: none of these is in the corpus)");
    }
    for t in &bad {
        println!("FAIL {t}");
    }
    if bad.is_empty() {
        println!("PASS: all {lowered} lowered shapes match the SDWA instruction bit for bit on every lane in {} modes:", modes.len());
        for m in &modes {
            println!("  {}", m.name());
        }
        Ok(())
    } else {
        Err(format!("{} of {lowered} lowered shapes differ", bad.len()))
    }
}
