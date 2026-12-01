//! Lowering of a PS5 program to RDNA 4 (gfx1200 = RX 9060 XT, gfx1201 = RX 9070).
//!
//! RDNA 4 (GFX12) renumbers most opcodes, swaps the m0 and null register numbers, drops SDWA and
//! several instructions, splits s_waitcnt into per-counter waits, and has new encodings for every
//! memory format. There is no RDNA 4 hardware here yet, so each lowering is checked with LLVM's
//! gfx1200 decoder (tools/compare_rdna4.py): the lowered instruction must read the same as the
//! PS5 one, modulo the renames and expansions listed there.
//!
//! This file: the ALU formats without SDWA/DPP (opcode table in ops_gfx12.rs, generated from
//! LLVM), the multiply-add split, s_cmpk_*, s_waitcnt, s_waitcnt_vscnt, s_barrier and
//! s_inst_prefetch. One submodule per remaining class; each returns `Err(reason)` for what it
//! does not lower yet, and the census groups by reason.

pub mod half16;
pub mod sdwa;
pub mod smem;
pub mod valu_dpp;
pub mod vbuffer;
pub mod vds;
pub mod vflat;
pub mod vimage;

use super::rdna2::lower_mad;
use super::{Ext, Format, Inst};

/// What a lowering may use besides the instruction itself.
pub struct Cx {
    /// First of `SPARE_VGPRS` VGPRs the PS5 program does not touch (tmp, tmp+1, ...). Their
    /// contents do not survive from one PS5 instruction to the next.
    pub tmp: u32,
}
/// A BVH lookup can need all of them: a 64-bit node pointer and three vectors of three, each
/// copied to consecutive registers.
pub const SPARE_VGPRS: u32 = 11;

pub const TARGET: super::layout::Target = super::layout::Target { s_branch: 0xBFA0_0000, code_end: 0xBF9F_0000 };

/// Why an instruction is not lowered yet (the census groups by this).
pub type Todo = &'static str;

const ALU: [Format; 10] =
    [Format::Sop2, Format::Sopk, Format::Sop1, Format::Sopc, Format::Sopp, Format::Vop2, Format::Vop1, Format::Vopc, Format::Vop3, Format::Vop3p];

/// GFX10 numbers m0 124 and null 125; GFX11 and later swap them.
pub fn sgpr(n: u32) -> u32 {
    match n {
        124 => 125,
        125 => 124,
        n => n,
    }
}

/// VOP3 opcodes whose bits 8-14 are an SGPR destination (VOP3b) instead of abs/op_sel.
pub fn vop3b(name: &str) -> bool {
    matches!(
        name,
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_div_scale_f32"
            | "v_div_scale_f64" | "v_mad_u64_u32" | "v_mad_i64_i32"
    )
}

/// VALU opcodes whose `vdst` field holds an SGPR.
pub fn valu_sdst(name: &str) -> bool {
    name.starts_with("v_cmp") || name.starts_with("v_readlane") || name.starts_with("v_readfirstlane")
}

/// 16-bit VALU operations: on GFX11+ the e32 encodings address register halves (bit 7 of a VGPR
/// field selects the high half), so these need their own lowering.
pub fn is_16bit(name: &str) -> bool {
    name.contains("16") && !name.contains("pk")
}

/// The GFX12 opcode. VOP3 encodes the e64 forms of VOP2 at 0x100 + op, VOP1 at 0x180 + op and
/// VOPC at op in both generations, so a VOP3 opcode the table lacks follows from its e32 entry.
/// The generated table covers the corpus; sdwa.rs and ops_extra.rs add what it lacks.
pub fn op12(f: Format, op: u16) -> Option<u16> {
    let t = |f, op| super::ops_gfx12::op(f, op).or_else(|| sdwa::op12(f, op)).or_else(|| super::ops_extra::op12(f, op));
    t(f, op).or_else(|| match (f, op) {
        (Format::Vop3, 0x000..=0x0FF) => t(Format::Vopc, op),
        (Format::Vop3, 0x100..=0x13F) => t(Format::Vop2, op - 0x100).map(|o| o + 0x100),
        (Format::Vop3, 0x180..=0x1FF) => t(Format::Vop1, op - 0x180).map(|o| o + 0x180),
        (Format::Vop2, _) => t(Format::Vop3, op + 0x100).map(|o| o - 0x100),
        (Format::Vop1, _) => t(Format::Vop3, op + 0x180).map(|o| o - 0x180),
        (Format::Vopc, _) => t(Format::Vop3, op),
        _ => None,
    })
}

/// Re-encodes one plain ALU instruction (same field layout, new opcode and register numbers).
pub fn alu(i: &Inst) -> Result<Inst, Todo> {
    if i.ext != Ext::None {
        return Err(match i.ext {
            Ext::Sdwa(_) => "SDWA",
            _ => "DPP",
        });
    }
    let name = i.name();
    let op = op12(i.format, i.op).ok_or("no GFX12 opcode")?;
    let mut o = i.clone();
    o.op = op;
    o.set("op", op as u32);
    let remap = |o: &mut Inst, f: &str| {
        let v = o.get(f);
        if v < 256 {
            o.set(f, sgpr(v));
        }
    };
    match i.format {
        Format::Sop2 => ["ssrc0", "ssrc1", "sdst"].iter().for_each(|f| remap(&mut o, f)),
        Format::Sop1 => ["ssrc0", "sdst"].iter().for_each(|f| remap(&mut o, f)),
        Format::Sopc => ["ssrc0", "ssrc1"].iter().for_each(|f| remap(&mut o, f)),
        Format::Sopk => remap(&mut o, "sdst"),
        Format::Sopp => {}
        Format::Vop1 | Format::Vop2 | Format::Vopc => {
            remap(&mut o, "src0");
            if i.format != Format::Vopc && valu_sdst(name) {
                remap(&mut o, "vdst");
            }
        }
        Format::Vop3 | Format::Vop3p => {
            ["src0", "src1", "src2"].iter().for_each(|f| remap(&mut o, f));
            if valu_sdst(name) {
                remap(&mut o, "vdst");
            }
            if i.format == Format::Vop3 && vop3b(name) {
                // sdst occupies bits 8-14.
                let s = (o.w[0] >> 8) & 0x7F;
                o.w[0] = o.w[0] & !(0x7F << 8) | sgpr(s) << 8;
            }
        }
        _ => unreachable!(),
    }
    Ok(o)
}

pub fn sopp(op: u32, simm: u32) -> u32 {
    0xBF80_0000 | op << 16 | simm & 0xFFFF
}

/// Encodes source-numbered plain ALU instructions (what sdwa/half16 produce) for the target.
fn encode_alu(insts: &[Inst]) -> Result<Vec<u32>, Todo> {
    let mut w = Vec::new();
    for i in insts {
        alu(i)?.encode(&mut w);
    }
    Ok(w)
}

/// Target dwords for one PS5 instruction.
pub fn lower_inst(i: &Inst, cx: &Cx) -> Result<Vec<u32>, Todo> {
    let mut w = Vec::new();
    match i.format {
        Format::Smem => return smem::lower(i, cx),
        Format::Mubuf | Format::Mtbuf => return vbuffer::lower(i, cx),
        Format::Mimg => return vimage::lower(i, cx),
        Format::Ds => return vds::lower(i, cx),
        Format::Flat => return vflat::lower(i, cx),
        Format::Vintrp | Format::Exp => return Err("format"),
        _ => {}
    }
    match i.ext {
        Ext::Sdwa(_) => return encode_alu(&sdwa::lower(i, cx)?),
        Ext::Dpp16(_) | Ext::Dpp8(_) => return valu_dpp::lower(i, cx),
        Ext::None => {}
    }
    if matches!(i.format, Format::Vop1 | Format::Vop2 | Format::Vopc) && is_16bit(i.name()) {
        return encode_alu(&half16::lower(i, cx)?);
    }
    if let Some(pair) = lower_mad(i, cx.tmp).map_err(|_| "multiply-add form")? {
        return encode_alu(&pair);
    }
    match (i.format, i.op) {
        // s_cmpk_<cmp> sN, imm16 -> s_cmp_<cmp> sN, literal. The i32 forms sign-extend the immediate.
        (Format::Sopk, 3..=14) => {
            let imm = i.get("simm16");
            let lit = if i.op <= 8 { imm as u16 as i16 as i32 as u32 } else { imm };
            w.push(0xBF00_0000 | (i.op as u32 - 3) << 16 | 0xFF << 8 | sgpr(i.get("sdst")));
            w.push(lit);
        }
        // s_waitcnt vmcnt(a) expcnt(b) lgkmcnt(c): GFX12 counts loads, samples and BVH lookups
        // separately, and LDS separately from constant loads and messages. A wait for "at most n
        // outstanding" over the combined counter becomes waits for zero on each part, which can
        // only wait longer, never shorter.
        (Format::Sopp, 0xC) => {
            let s = i.get("simm16");
            let (vm, exp, lgkm) = (s & 0xF | (s >> 14 & 3) << 4, s >> 4 & 7, s >> 8 & 0x3F);
            if vm != 0x3F {
                w.extend([sopp(0x40, 0), sopp(0x42, 0), sopp(0x43, 0)]); // loadcnt, samplecnt, bvhcnt
            }
            if exp != 7 {
                w.push(sopp(0x44, exp));
            }
            if lgkm != 0x3F {
                w.extend([sopp(0x46, 0), sopp(0x47, 0)]); // dscnt, kmcnt
            }
        }
        // s_waitcnt_vscnt null, n -> s_wait_storecnt n
        (Format::Sopk, 0x17) => w.push(sopp(0x41, i.get("simm16") & 0x3F)),
        // s_barrier -> s_barrier_signal -1; s_barrier_wait -1 (as LLVM lowers a workgroup barrier)
        (Format::Sopp, 0xA) => w.extend([0xBE80_4EC1, sopp(0x14, 0xFFFF)]),
        // s_inst_prefetch is a hint with no GFX12 form.
        (Format::Sopp, 0x20) => {}
        (Format::Sopk, 0x12 | 0x13 | 0x15) => return vflat::lower_setreg(i, cx),
        _ => alu(i)?.encode(&mut w),
    }
    Ok(w)
}

pub struct Lowered {
    pub code: Vec<u32>,
    /// VGPRs the lowered program needs: the PS5 count plus the scratch registers.
    pub vgprs: u32,
    /// Dwords of code (before the padding and the data that followed s_endpgm).
    pub code_dwords: usize,
    pub islands: usize,
}

/// Lowers one PS5 program (the raw blob, including any data after s_endpgm) for RDNA 4.
pub fn lower(code: &[u32]) -> Result<Lowered, String> {
    let (insts, complete) = super::check::program_insts(code);
    if !complete {
        return Err("no s_endpgm".into());
    }
    let end = insts.last().map(|(o, i)| o + i.len_dwords()).unwrap();
    let tail = &code[end..];
    let cx = Cx { tmp: super::regs::vgpr_count(&insts) };
    if cx.tmp + SPARE_VGPRS > 256 {
        return Err("no room for scratch VGPRs".into());
    }
    let mut pieces = Vec::with_capacity(insts.len());
    for (o, i) in &insts {
        pieces.push(lower_inst(i, &cx).map_err(|why| format!("{} at {:#x}: {why}", i.name(), o * 4))?);
    }
    let l = super::layout::lay_out(&insts, end, tail, pieces, &TARGET)?;
    super::layout::verify(&insts, end, tail, &l, &TARGET)?;
    Ok(Lowered { vgprs: cx.tmp + SPARE_VGPRS, code_dwords: *l.offsets.last().unwrap(), islands: l.islands.len(), code: l.code })
}

/// Lowers every whole program and writes out/rdna4/bin/<hash>.bin (+ .len: code dwords), for
/// tools/rdna4_whole.py to have LLVM decode each program end to end.
pub fn lower_all() -> Result<(), String> {
    let _ = std::fs::remove_dir_all("out/rdna4/bin");
    std::fs::create_dir_all("out/rdna4/bin").map_err(|e| e.to_string())?;
    let (mut ok, mut islands, mut grown, mut src) = (0usize, 0usize, 0usize, 0usize);
    let mut errs: std::collections::BTreeMap<String, usize> = Default::default();
    let progs = super::check::programs();
    let mut tsv = String::new(); // hash, source code dwords, lowered code dwords (0 = not lowered)
    for (h, code) in &progs {
        let src_dwords = super::check::program_insts(code).0.last().map(|(o, i)| o + i.len_dwords()).unwrap_or(0);
        let r = lower(code);
        tsv += &format!("{h}\t{src_dwords}\t{}\n", r.as_ref().map(|l| l.code_dwords).unwrap_or(0));
        match r {
            Ok(l) => {
                ok += 1;
                islands += l.islands;
                grown += l.code_dwords;
                src += super::check::program_insts(code).0.last().map(|(o, i)| o + i.len_dwords()).unwrap();
                let bytes: Vec<u8> = l.code.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(format!("out/rdna4/bin/{h}.bin"), bytes).map_err(|e| e.to_string())?;
                std::fs::write(format!("out/rdna4/bin/{h}.len"), l.code_dwords.to_string()).map_err(|e| e.to_string())?;
            }
            Err(e) => *errs.entry(e.splitn(2, ": ").nth(1).unwrap_or(&e).to_string()).or_default() += 1,
        }
    }
    std::fs::write("out/rdna4/programs.tsv", tsv).map_err(|e| e.to_string())?;
    println!("RDNA 4: {ok} of {} whole programs lowered and laid out ({islands} branch islands; code {src} -> {grown} dwords, {:+.1}%)", progs.len(), (grown as f64 / src as f64 - 1.0) * 100.0);
    for (e, n) in errs {
        println!("  {n:5} programs: {e}");
    }
    Ok(())
}

/// Lowers every instruction of the corpus that can be lowered so far and writes, per program,
/// out/rdna4/split/<hash>.hex: each instruction's target dwords followed by a marker (an empty
/// group where it is not lowered yet). Prints the census of what is left.
pub fn census() -> Result<(), String> {
    use std::collections::BTreeMap;
    let _ = std::fs::remove_dir_all("out/rdna4/split");
    std::fs::create_dir_all("out/rdna4/split").map_err(|e| e.to_string())?;
    let (mut done, mut total, mut progs_done, mut progs) = (0usize, 0usize, 0usize, 0usize);
    let mut todo: BTreeMap<Todo, (usize, String)> = BTreeMap::new();
    for (h, code) in super::check::programs() {
        let (insts, _) = super::check::program_insts(&code);
        let cx = Cx { tmp: super::regs::vgpr_count(&insts) };
        let mut line = String::new();
        let mut status = String::new(); // one char per instruction: 1 lowered, 0 not yet
        let mut all = true;
        for (_, i) in &insts {
            total += 1;
            let mut w = match lower_inst(i, &cx) {
                Ok(w) => {
                    done += 1;
                    status.push('1');
                    w
                }
                Err(why) => {
                    all = false;
                    status.push('0');
                    let e = todo.entry(why).or_insert((0, i.name().to_string()));
                    e.0 += 1;
                    vec![]
                }
            };
            // The marker: s_nop 0x3fe in GFX12 numbering is still SOPP opcode 0.
            w.push(0xBF80_03FE);
            for d in w {
                for b in d.to_le_bytes() {
                    line += &format!("0x{b:02x} ");
                }
            }
        }
        progs += 1;
        progs_done += all as usize;
        std::fs::write(format!("out/rdna4/split/{h}.hex"), line.trim_end()).map_err(|e| e.to_string())?;
        std::fs::write(format!("out/rdna4/split/{h}.status"), format!("{}\n{status}", cx.tmp)).map_err(|e| e.to_string())?;
    }
    println!("RDNA 4: {done} of {total} instructions lowered ({:.1}%), {progs_done} of {progs} programs complete", done as f64 * 100.0 / total as f64);
    let mut v: Vec<_> = todo.into_iter().collect();
    v.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (why, (n, ex)) in v {
        println!("  {n:8} {why} (e.g. {ex})");
    }
    Ok(())
}
