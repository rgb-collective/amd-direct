//! Hardware probe on the RDNA 2 iGPU for the 16-bit lowering to RDNA 4 (isa/rdna4/half16.rs).
//!
//! Every distinct shape of a 16-bit VALU instruction in the corpus is run on 1,024 threads with
//! chosen register contents, and the destination register and the VCC / EXEC masks are read
//! back. Two questions are answered per shape:
//! - what the instruction does with the half of the destination it does not compute, and
//!   whether its result depends on bits 31:16 of its sources (threads come in pairs that differ
//!   only in those bits);
//! - for the e32 shapes, whether the sequence half16::lower produces gives the same 32
//!   destination bits and the same masks.
//! Registers are renamed to a fixed set first (aliasing between operands is kept), so one
//! harness serves every shape: v10 destination, v11-v13 further VGPR operands, s20/s21 SGPR
//! operands, v16-v19 the lowering's scratch registers. A shape that reads a scalar register is
//! run with six values for it. Each case runs on raw bit patterns and on f32 values, with
//! IEEE_MODE and DX10_CLAMP set and clear, on a second set of bit patterns, and with part of the
//! wave switched off in EXEC (an inactive thread must keep its destination register, gets a 0
//! in VCC from a compare and stays out of EXEC after v_cmpx).
//!
//! Usage: amd-direct half16-probe [text] [--dry] --while-playing
//!   text   only shapes whose LLVM text contains it
//!   --dry  build and assemble the programs without dispatching them

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::isa::rdna4::{half16, valu_sdst, Cx};
use crate::isa::{check, Ext, Format, Inst};
use crate::pm4;
use std::collections::BTreeMap;

const GROUPS: u32 = 16;
const N: usize = 64 * GROUPS as usize;
const TMP: u32 = 16;
const CASES_PER_RUN: usize = 48;
const SEED: u64 = 0x2545_F491_4F6C_DD1D;
const SEED2: u64 = 0x9E37_79B9_7F4A_7C15;
/// Threads left active in the partial-EXEC runs (bit = thread within its wave). Bits 2k and 2k+1
/// are equal, so the two threads of an input pair are both active or both inactive.
const EXEC_MASK: u64 = 0xF0C3_3C0F_0F3C_C3F0;
/// Values for scalar-register operands: f32 and f16 bit patterns with unrelated upper halves.
const SCALARS: [u32; 6] = [0x3FC0_0000, 0x5A5A_3C00, 0xA5A5_C248, 0x4049_0FDB, 0xFFFF_7C00, 0x8000_0001];

struct Case {
    label: String,
    body: Vec<Inst>,
    variant: usize,
    /// Index of the case this one must equal (the original of a lowered sequence).
    same_as: Option<usize>,
}

fn assemble(text: &str) -> Result<Vec<u32>, String> {
    let dir = "out/rdna4/probe16";
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let (s, o, b) = (format!("{dir}/p.s"), format!("{dir}/p.o"), format!("{dir}/p.bin"));
    std::fs::write(&s, text).map_err(|e| e.to_string())?;
    let run = |cmd: &str, args: &[&str]| -> Result<(), String> {
        let r = std::process::Command::new(cmd).args(args).output().map_err(|e| format!("{cmd}: {e}"))?;
        if r.status.success() { Ok(()) } else { Err(format!("{cmd}: {}", String::from_utf8_lossy(&r.stderr))) }
    };
    run("/usr/bin/llvm-mc-21", &["-arch=amdgcn", "-mcpu=gfx1036", "-mattr=+wavefrontsize64", "-filetype=obj", "-o", &o, &s])?;
    run("/usr/bin/llvm-objcopy-21", &["-O", "binary", "--only-section=.text", &o, &b])?;
    let bytes = std::fs::read(&b).map_err(|e| e.to_string())?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Number of source operands of the VOP3 / VOP3P opcodes probed here.
fn vop3_sources(name: &str) -> usize {
    match name {
        "v_sub_nc_i16" | "v_mul_lo_u16" | "v_pack_b32_f16" => 2,
        _ => 3,
    }
}

/// The instruction with its registers renamed to the harness's; true if it reads a scalar register.
fn canon(i: &Inst) -> (Inst, bool) {
    let mut o = i.clone();
    let mut vmap: Vec<u32> = Vec::new();
    let mut smap: Vec<u32> = Vec::new();
    let mut scalar = false;
    let mut v = |r: u32| -> u32 {
        let k = vmap.iter().position(|&x| x == r).unwrap_or_else(|| {
            vmap.push(r);
            vmap.len() - 1
        });
        10 + k as u32
    };
    let mut src9 = |x: u32, v: &mut dyn FnMut(u32) -> u32| -> u32 {
        if x >= 256 {
            256 + v(x - 256)
        } else if x < 128 {
            scalar = true;
            if x >= 106 {
                x
            } else {
                let k = smap.iter().position(|&y| y == x).unwrap_or_else(|| {
                    smap.push(x);
                    smap.len() - 1
                });
                20 + k as u32
            }
        } else {
            x
        }
    };
    let name = i.name();
    match i.format {
        Format::Vop1 | Format::Vop2 | Format::Vopc => {
            if i.format != Format::Vopc && !valu_sdst(name) {
                o.set("vdst", v(i.get("vdst")));
            }
            match i.ext {
                Ext::None => o.set("src0", src9(i.get("src0"), &mut v)),
                Ext::Dpp16(x) => o.ext = Ext::Dpp16(x & !0xFF | v(x & 0xFF)),
                _ => unreachable!(),
            }
            if i.format != Format::Vop1 {
                o.set("vsrc1", v(i.get("vsrc1")));
            }
        }
        Format::Vop3 | Format::Vop3p => {
            o.set("vdst", v(i.get("vdst")));
            for f in ["src0", "src1", "src2"].iter().take(vop3_sources(name)) {
                o.set(f, src9(i.get(f), &mut v));
            }
        }
        _ => unreachable!(),
    }
    assert!(vmap.len() <= 4 && smap.len() <= 2);
    (o, scalar)
}

/// The shapes to probe: (canonical instruction, reads a scalar register, LLVM text of one use, uses).
fn shapes() -> Vec<(Inst, bool, String, usize)> {
    let mut m: BTreeMap<Vec<u32>, (Inst, bool, String, usize)> = BTreeMap::new();
    for (h, code) in check::programs() {
        let texts: Vec<String> = std::fs::read_to_string(format!("out/oracle2/{h}.txt")).unwrap_or_default().lines().map(str::to_string).collect();
        for (k, (_, i)) in check::program_insts(&code).0.iter().enumerate() {
            let name = i.name();
            let wanted = match (i.format, i.ext) {
                (Format::Vop1 | Format::Vop2 | Format::Vopc, Ext::None | Ext::Dpp16(_)) => name.contains("16") && !name.contains("pk"),
                (Format::Vop3 | Format::Vop3p, _) => name.contains("16") && !name.contains("pk") && !name.contains("permlane"),
                _ => false,
            };
            if !wanted {
                continue;
            }
            let (c, scalar) = canon(i);
            let mut key = Vec::new();
            c.encode(&mut key);
            let e = m.entry(key).or_insert_with(|| (c, scalar, texts.get(k).cloned().unwrap_or_default(), 0));
            e.3 += 1;
        }
    }
    let mut v: Vec<_> = m.into_values().collect();
    v.sort_by(|a, b| (a.0.format as u8, a.0.op, std::cmp::Reverse(a.3)).cmp(&(b.0.format as u8, b.0.op, std::cmp::Reverse(b.3))));
    v
}

fn program(cases: &[Case], exec_mask: Option<u64>) -> Result<Vec<u32>, String> {
    let mut t = String::new();
    t += "s_lshl_b32 s5, s4, 6\nv_add_nc_u32 v1, s5, v0\nv_lshlrev_b32 v2, 4, v1\n";
    t += &format!("s_mov_b32 s6, {}\nv_mul_lo_u32 v3, v1, s6\n", cases.len() * 8);
    t += "global_load_dword v4, v2, s[2:3]\nglobal_load_dword v5, v2, s[2:3] offset:4\n";
    t += "global_load_dword v6, v2, s[2:3] offset:8\nglobal_load_dword v7, v2, s[2:3] offset:12\n";
    t += "s_waitcnt vmcnt(0)\ns_mov_b64 s[30:31], exec\n";
    for c in cases {
        let k = |j: usize| SCALARS[(c.variant + j) % SCALARS.len()];
        t += "v_mov_b32 v10, v7\nv_mov_b32 v11, v4\nv_mov_b32 v12, v5\nv_mov_b32 v13, v6\n";
        t += "v_mov_b32 v16, v6\nv_mov_b32 v17, v5\nv_mov_b32 v18, v4\nv_mov_b32 v19, v7\n";
        t += &format!("s_mov_b32 s20, {:#x}\ns_mov_b32 s21, {:#x}\ns_mov_b32 vcc_lo, {:#x}\ns_mov_b32 vcc_hi, {:#x}\n", k(0), k(1), k(2), k(3));
        if let Some(m) = exec_mask {
            t += &format!("s_mov_b32 s34, {:#x}\ns_mov_b32 s35, {:#x}\ns_and_b64 exec, s[30:31], s[34:35]\n", m as u32, (m >> 32) as u32);
        }
        let mut w = Vec::new();
        c.body.iter().for_each(|i| i.encode(&mut w));
        for d in w {
            t += &format!(".long {d:#010x}\n");
        }
        t += "s_mov_b64 s[32:33], exec\ns_mov_b64 exec, s[30:31]\n";
        t += "v_cndmask_b32_e64 v14, 0, 1, vcc\nv_cndmask_b32_e64 v15, 0, 2, s[32:33]\nv_or_b32 v14, v14, v15\n";
        t += "global_store_dword v3, v10, s[0:1]\nglobal_store_dword v3, v14, s[0:1] offset:4\nv_add_nc_u32 v3, 8, v3\n";
    }
    t += "s_waitcnt_vscnt null, 0x0\ns_endpgm\n";
    assemble(&t)
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, (h >> 10 & 31) as i32, (h & 0x3FF) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

/// Per thread (a, b, c, d): the initial contents of v11, v12, v13 and v10. Threads 2k and 2k+1
/// share d and the low halves of a, b, c. The first 196 pairs go through the f16 special values
/// (zeros, ones, infinities, quiet and signalling NaNs, denormals, the largest finite value).
/// `floats`: a, b, c are f32 values in and around the f16 range instead of raw bit patterns.
fn inputs(floats: bool, seed: u64) -> Vec<[u32; 4]> {
    let mut x = seed;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 16) as u32
    };
    const SPECIAL: [u16; 14] = [0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0x7D00, 0xFE00, 0x0001, 0x83FF, 0x0400, 0x7BFF, 0x4248];
    let mut v = Vec::with_capacity(N);
    for p in 0..N / 2 {
        let mut t = [rnd(), rnd(), rnd(), rnd()];
        if p < SPECIAL.len() * SPECIAL.len() {
            // With the second seed the special values go to the other pair of operands.
            let (i, j) = if seed == SEED { (0, 1) } else { (1, 2) };
            t[i] = t[i] & 0xFFFF_0000 | SPECIAL[p / SPECIAL.len()] as u32;
            t[j] = t[j] & 0xFFFF_0000 | SPECIAL[p % SPECIAL.len()] as u32;
            // Every special value also meets every other one through d (3 is coprime to the table size).
            t[3] = t[3] & 0xFFFF_0000 | SPECIAL[(p / SPECIAL.len() + 3 * (p % SPECIAL.len())) % SPECIAL.len()] as u32;
        }
        if floats {
            for k in 0..3 {
                if p % 4 != 3 {
                    // An f16 value, exact or nudged by a few low mantissa bits to exercise rounding.
                    let f = half_to_f32(t[k] as u16).to_bits();
                    t[k] = if p % 4 == 0 { f } else { f ^ (rnd() & 0x3FFF) };
                }
            }
            v.push(t);
            v.push(t);
        } else {
            v.push(t);
            v.push([t[0] ^ (rnd() | 1) << 16, t[1] ^ (rnd() | 1) << 16, t[2] ^ (rnd() | 1) << 16, t[3]]);
        }
    }
    v
}

/// Runs the cases on one input set; returns per case, per thread (destination, masks).
/// `mode_flip` is XORed into COMPUTE_PGM_RSRC1 (to clear DX10_CLAMP and IEEE_MODE).
fn run(dev: &Device, cases: &[Case], inp: &[[u32; 4]], mode_flip: u32, exec_mask: Option<u64>) -> Result<Vec<Vec<(u32, u32)>>, String> {
    let words = program(cases, exec_mask)?;
    if std::env::args().any(|a| a == "--dry") {
        // Assemble only (out/rdna4/probe16/p.s holds the last program); nothing is dispatched.
        return Ok(vec![vec![(0, 0); N]; cases.len()]);
    }
    let ctx = dev.context()?;
    let mut code = dev.alloc((words.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    code.dwords()[..words.len()].copy_from_slice(&words);
    let mut ibuf = dev.alloc((N * 16) as u64, DOMAIN_GTT)?;
    for (k, t) in inp.iter().enumerate() {
        ibuf.dwords()[k * 4..k * 4 + 4].copy_from_slice(t);
    }
    let stride = cases.len() * 2;
    let mut out = dev.alloc((N * stride * 4) as u64, DOMAIN_GTT)?;
    out.dwords().fill(0xDEAD_BEEF);
    let d = pm4::Dispatch {
        code_va: code.va,
        rsrc1: pm4::rsrc1(24, false) ^ mode_flip,
        rsrc2: pm4::rsrc2(4, [true, false, false], 0),
        rsrc3: 0,
        threads: [64, 1, 1],
        groups: [GROUPS, 1, 1],
        user_data: vec![out.va as u32, (out.va >> 32) as u32, ibuf.va as u32, (ibuf.va >> 32) as u32],
        wave32: false,
    };
    crate::run(dev, &ctx, &d, &[&code, &ibuf, &out])?;
    let g = out.dwords();
    Ok((0..cases.len()).map(|c| (0..N).map(|t| (g[t * stride + c * 2], g[t * stride + c * 2 + 1])).collect()).collect())
}

pub fn probe(filter: Option<&str>) -> Result<(), String> {
    let dev = crate::open()?;
    let mut cases: Vec<Case> = Vec::new();
    let mut not_lowered: Vec<String> = Vec::new();
    for (inst, scalar, text, uses) in shapes() {
        if filter.is_some_and(|f| !text.contains(f)) {
            continue;
        }
        let e32 = inst.ext == Ext::None && matches!(inst.format, Format::Vop1 | Format::Vop2 | Format::Vopc);
        for variant in 0..if scalar { SCALARS.len() } else { 1 } {
            let label = format!("{text}  [x{uses}{}]", if scalar { format!(", scalars {variant}") } else { String::new() });
            let orig = cases.len();
            cases.push(Case { label: label.clone(), body: vec![inst.clone()], variant, same_as: None });
            if e32 {
                match half16::lower(&inst, &Cx { tmp: TMP }) {
                    Ok(body) => cases.push(Case { label: format!("  lowered ({} instruction{})", body.len(), if body.len() == 1 { "" } else { "s" }), body, variant, same_as: Some(orig) }),
                    Err(why) => not_lowered.push(format!("{label}: {why}")),
                }
            }
        }
    }
    // DX10_CLAMP (bit 21) and IEEE_MODE (bit 23) change how NaNs come out of float operations;
    // every case runs with both set (as pm4::rsrc1 does) and with both clear.
    const NAN_MODES: u32 = 1 << 21 | 1 << 23;
    let sets = [
        ("bit patterns", inputs(false, SEED), 0, None),
        ("f32 values", inputs(true, SEED), 0, None),
        ("bits, no ieee", inputs(false, SEED), NAN_MODES, None),
        ("f32, no ieee", inputs(true, SEED), NAN_MODES, None),
        ("bits, seed 2", inputs(false, SEED2), 0, None),
        ("f32, seed 2", inputs(true, SEED2), 0, None),
        ("bits, exec", inputs(false, SEED), 0, Some(EXEC_MASK)),
        ("f32, exec", inputs(true, SEED2), NAN_MODES, Some(EXEC_MASK)),
    ];
    let mut results: Vec<Vec<Vec<(u32, u32)>>> = vec![Vec::new(); sets.len()];
    // A lowered case stays in the same run as its original.
    let mut start = 0;
    while start < cases.len() {
        let mut end = (start + CASES_PER_RUN).min(cases.len());
        while end < cases.len() && cases[end].same_as.is_some() {
            end += 1;
        }
        for (s, (_, inp, flip, mask)) in sets.iter().enumerate() {
            results[s].extend(run(&dev, &cases[start..end], inp, *flip, *mask)?);
        }
        start = end;
    }
    let (mut compared, mut differing, mut off_model) = (0, 0, 0);
    for (k, c) in cases.iter().enumerate() {
        println!("{}", c.label);
        for (s, (set, inp, _, mask)) in sets.iter().enumerate() {
            let r = &results[s][k];
            if let Some(o) = c.same_as {
                let ro = &results[s][o];
                let bad: Vec<usize> = (0..N).filter(|&t| r[t] != ro[t]).collect();
                compared += 1;
                differing += !bad.is_empty() as usize;
                print!("    {set:13}: {} of {N} threads equal the original in all 32 destination bits and both masks", N - bad.len());
                for &t in bad.iter().take(3) {
                    print!("\n      thread {t}: inputs {:08x?} original {:08x?} lowered {:08x?}", inp[t], ro[t], r[t]);
                }
                println!();
                continue;
            }
            let cnt = |f: &dyn Fn(usize) -> bool| (0..N).filter(|&t| f(t)).count();
            let whole = cnt(&|t| r[t].0 == inp[t][3]);
            let hi_kept = cnt(&|t| r[t].0 >> 16 == inp[t][3] >> 16);
            let hi_zero = cnt(&|t| r[t].0 >> 16 == 0);
            let lo_kept = cnt(&|t| r[t].0 as u16 == inp[t][3] as u16);
            // What the instruction computes: a compare's VCC or EXEC bit, otherwise the register.
            let name = c.body[0].name();
            let value = |t: usize| if name.starts_with("v_cmpx") { r[t].1 & 2 } else if name.starts_with("v_cmp") { r[t].1 & 1 } else { r[t].0 };
            let pairs = (0..N / 2).filter(|&p| value(2 * p) == value(2 * p + 1)).count();
            // The model the lowering relies on: a 16-bit result leaves the other half of its
            // destination alone (the high half is the one written by v_fma_mixhi_f16 and under
            // op_sel[3]), a compare leaves the register alone, and an e32 operation with 16-bit
            // sources does not see bits 31:16 of them.
            let i0 = &c.body[0];
            let e32 = i0.ext == Ext::None && matches!(i0.format, Format::Vop1 | Format::Vop2 | Format::Vopc);
            let writes_high = name == "v_fma_mixhi_f16" || i0.format == Format::Vop3 && i0.get("op_sel") & 8 != 0;
            let dst_ok = match name {
                n if n.starts_with("v_cmp") => whole == N,
                "v_cvt_f32_f16" | "v_pack_b32_f16" => true, // 32-bit results
                _ if writes_high => lo_kept == N,
                _ => hi_kept == N,
            };
            let src_ok = !e32 || name == "v_cvt_f16_f32" || pairs == N / 2;
            // A thread outside EXEC keeps its register, reads as 0 in the VCC a compare writes
            // and is not in EXEC afterwards.
            let off_ok = mask.is_none_or(|m| {
                (0..N).filter(|&t| m >> (t % 64) & 1 == 0).all(|t| r[t].0 == inp[t][3] && r[t].1 & 2 == 0 && (!name.starts_with("v_cmp_") || r[t].1 & 1 == 0))
            });
            if !dst_ok || !src_ok || !off_ok {
                off_model += 1;
                println!("    {set:13}: NOT AS MODELLED (destination {dst_ok}, sources {src_ok}, inactive threads {off_ok})");
            }
            if name.starts_with("v_cmp") {
                let set_bits = cnt(&|t| value(t) != 0);
                println!("    {set:13}: mask set on {set_bits} threads, destination register unchanged {whole}; pairs with equal result {pairs} of {}", N / 2);
                continue;
            }
            println!(
                "    {set:13}: destination unchanged {whole}, bits 31:16 kept {hi_kept}, zero {hi_zero}, bits 15:0 kept {lo_kept}; pairs with equal result {pairs} of {}",
                N / 2
            );
        }
    }
    for l in &not_lowered {
        println!("not lowered: {l}");
    }
    println!("{} cases on {N} threads x {} input sets", cases.len(), sets.len());
    println!("{off_model} runs where a 16-bit result touched the other half of its destination, an e32 operation saw bits 31:16 of a 16-bit source or an inactive thread was written");
    println!("{compared} lowered-vs-original comparisons, {differing} differ");
    if differing == 0 && off_model == 0 { Ok(()) } else { Err("the 16-bit lowering does not match this hardware".into()) }
}
