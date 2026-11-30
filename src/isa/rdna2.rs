//! Lowering of a PS5 program to desktop RDNA 2 (gfx1036, the 7900X iGPU; also gfx1030-1035).
//!
//! The PS5 instruction set is GFX10.1 plus the unfused f32 multiply-adds, which desktop RDNA 2
//! dropped. Everything else is encoded the same, so instructions pass through unchanged except:
//! - v_mad_f32, v_mac_f32 (e32/e64), v_madmk_f32, v_madak_f32 become v_mul_f32 into a spare VGPR
//!   followed by v_add_f32: two roundings, as on the PS5 (and as Kyty's OpFMul + OpFAdd with
//!   NoContraction), so results are bit-exact. FMA would differ by up to 69 ulp in GTA's code.
//! - Branches (SOPP simm16) are re-targeted for the new layout.
//! - PC-relative addresses (s_getpc_b64 sN; s_add_u32 sN, lit, sN) are re-targeted too: GTA's
//!   compute programs keep a constant table after s_endpgm and address it this way.
//! The data after the last s_endpgm is kept and keeps its alignment modulo 256 bytes.

use super::{check::program_insts, decode, Ext, Format, Inst, SRC_LITERAL};

const V_ADD_F32_E64: u32 = 0x103;
const V_MUL_F32_E64: u32 = 0x108;
const V_MAC_F32_E64: u16 = 0x11F;
const V_MAD_F32: u16 = 0x141;
const VOP2_MAC_F32: u16 = 0x1F;
const VOP2_MADMK_F32: u16 = 0x20;
const VOP2_MADAK_F32: u16 = 0x21;
const S_CODE_END: u32 = 0xBF9F_0000;
const S_GETPC_B64: u16 = 0x1F; // SOP1
const S_ADD_U32: u16 = 0x0; // SOP2

pub struct Lowered {
    pub code: Vec<u32>,
    /// VGPRs the lowered program needs (the PS5 count, plus one if a multiply-add was split).
    pub vgprs: u32,
    pub mads: usize,
    pub branches: usize,
    pub pc_relocs: usize,
    /// Dword offsets of the branch islands inserted for out-of-reach branches.
    pub islands: Vec<usize>,
}

/// A VOP3 instruction from its parts: `abs`/`neg` are 3-bit per-source masks.
fn vop3(op: u32, vdst: u32, src: [u32; 3], abs: u32, neg: u32, clamp: u32, omod: u32, literal: Option<u32>) -> Inst {
    let mut i = Inst { format: Format::Vop3, op: op as u16, w: [0b110101 << 26, 0], ext: Ext::None, literal: None, nsa: vec![] };
    i.set("op", op);
    i.set("vdst", vdst);
    i.set("abs", abs);
    i.set("clamp", clamp);
    i.set("src0", src[0]);
    i.set("src1", src[1]);
    i.set("src2", src[2]);
    i.set("omod", omod);
    i.set("neg", neg);
    if src.contains(&SRC_LITERAL) {
        i.literal = literal;
    }
    i
}

/// d = a * b + c with per-source abs/neg (bit 0 a, 1 b, 2 c) as mul into `tmp` then add.
fn split_mad(d: u32, [a, b, c]: [u32; 3], abs: u32, neg: u32, clamp: u32, omod: u32, lit: Option<u32>, tmp: u32) -> [Inst; 2] {
    let t = 256 + tmp;
    [
        vop3(V_MUL_F32_E64, tmp, [a, b, 0], abs & 3, neg & 3, 0, 0, lit),
        vop3(V_ADD_F32_E64, d, [t, c, 0], (abs >> 2 & 1) << 1, (neg >> 2 & 1) << 1, clamp, omod, lit),
    ]
}

fn lower_mad(i: &Inst, tmp: u32) -> Result<Option<[Inst; 2]>, String> {
    let v = |r: u32| 256 + r;
    Ok(Some(match (i.format, i.op) {
        (Format::Vop3, V_MAD_F32) => {
            if i.get("op_sel") != 0 {
                return Err("v_mad_f32 with op_sel".into());
            }
            split_mad(i.get("vdst"), [i.get("src0"), i.get("src1"), i.get("src2")], i.get("abs"), i.get("neg"), i.get("clamp"), i.get("omod"), i.literal, tmp)
        }
        (Format::Vop3, V_MAC_F32_E64) => {
            let d = i.get("vdst");
            split_mad(d, [i.get("src0"), i.get("src1"), v(d)], i.get("abs") & 3, i.get("neg") & 3, i.get("clamp"), i.get("omod"), i.literal, tmp)
        }
        (Format::Vop2, VOP2_MAC_F32 | VOP2_MADMK_F32 | VOP2_MADAK_F32) => {
            if i.ext != Ext::None {
                return Err(format!("{} with SDWA/DPP", i.name()));
            }
            let (d, s0, s1) = (i.get("vdst"), i.get("src0"), v(i.get("vsrc1")));
            let srcs = match i.op {
                VOP2_MAC_F32 => [s0, s1, v(d)],
                VOP2_MADMK_F32 => [s0, SRC_LITERAL, s1],
                _ => [s0, s1, SRC_LITERAL],
            };
            split_mad(d, srcs, 0, 0, 0, 0, i.literal, tmp)
        }
        _ => return Ok(None),
    }))
}

fn is_branch(i: &Inst) -> bool {
    i.format == Format::Sopp && (i.name().starts_with("s_branch") || i.name().starts_with("s_cbranch"))
}

/// Lowers one PS5 program (the raw code blob, including any data after s_endpgm).
pub fn lower(code: &[u32]) -> Result<Lowered, String> {
    let (insts, complete) = program_insts(code);
    if !complete {
        return Err("no s_endpgm".into());
    }
    let end = insts.last().map(|(o, i)| o + i.len_dwords()).unwrap();
    let tail = &code[end..];
    let ps5_vgprs = super::regs::vgpr_count(&insts);
    let tmp = ps5_vgprs;

    // Old dword offset -> instruction index (plus the end).
    let mut index = std::collections::HashMap::new();
    for (k, (o, _)) in insts.iter().enumerate() {
        index.insert(*o, k);
    }
    index.insert(end, insts.len());

    // PC-relative pairs: (getpc index, add index).
    let mut relocs = Vec::new();
    for (k, (_, i)) in insts.iter().enumerate() {
        if i.format == Format::Sop1 && i.op == S_GETPC_B64 {
            let sd = i.get("sdst");
            let add = insts[k + 1..].iter().take(4).position(|(_, a)| {
                a.format == Format::Sop2 && a.op == S_ADD_U32 && a.get("sdst") == sd && a.get("ssrc1") == sd && a.get("ssrc0") == SRC_LITERAL
            });
            match add {
                Some(p) => relocs.push((k, k + 1 + p)),
                None => return Err(format!("s_getpc_b64 at {:#x} without a matching s_add_u32", insts[k].0 * 4)),
            }
        }
    }

    // New instruction sequence per old instruction.
    let mut pieces: Vec<Vec<Inst>> = Vec::with_capacity(insts.len());
    let mut mads = 0;
    for (_, i) in &insts {
        match lower_mad(i, tmp)? {
            Some(pair) => {
                mads += 1;
                pieces.push(pair.to_vec());
            }
            None => pieces.push(vec![i.clone()]),
        }
    }
    if mads > 0 && tmp >= 256 {
        return Err("no spare VGPR".into());
    }

    // Layout, with branch islands where the grown program puts a target out of simm16 reach:
    // an island is `s_branch +1` (fall-through skips it) followed by `s_branch target`, placed
    // before an instruction part-way; the far branch goes to the island instead. Islands are
    // added until every branch reaches, so a hop may itself be relayed by another island.
    #[derive(Clone, Copy)]
    enum Target {
        Old(usize),
        Island(usize),
    }
    const REACH: isize = 30000; // dwords; simm16 allows 32767, the margin absorbs later islands
    let mut branch_target: Vec<Option<Target>> = insts
        .iter()
        .map(|(old, i)| is_branch(i).then(|| Target::Old((*old as isize + 1 + i.get("simm16") as u16 as i16 as isize) as usize)))
        .collect();
    let mut islands: Vec<(usize, Target)> = Vec::new(); // (before old instruction index, target)
    let s_branch = |simm: isize| Inst { format: Format::Sopp, op: 2, w: [0xBF82_0000 | (simm as i16 as u16 as u32), 0], ext: Ext::None, literal: None, nsa: vec![] };
    let (new_off, island_off, new_end, new_tail) = loop {
        let mut by_pos: Vec<Vec<usize>> = vec![vec![]; insts.len() + 1];
        for (id, (k, _)) in islands.iter().enumerate() {
            by_pos[*k].push(id);
        }
        let mut new_off = Vec::with_capacity(insts.len() + 1);
        let mut island_off = vec![0usize; islands.len()];
        let mut o = 0;
        for (k, p) in pieces.iter().enumerate() {
            for &id in &by_pos[k] {
                island_off[id] = o;
                o += 2;
            }
            new_off.push(o);
            o += p.iter().map(|i| i.len_dwords()).sum::<usize>();
        }
        let new_end = o;
        new_off.push(new_end);
        // The data keeps its alignment modulo 256 bytes (64 dwords); s_code_end fills the gap.
        let new_tail = new_end + (end as isize - new_end as isize).rem_euclid(64) as usize;
        let resolve = |t: Target| -> Result<usize, String> {
            match t {
                Target::Island(id) => Ok(island_off[id] + 1),
                Target::Old(old) if old >= end => Ok(new_tail + (old - end)),
                Target::Old(old) => index.get(&old).map(|&k| new_off[k]).ok_or(format!("target {:#x} is not an instruction boundary", old * 4)),
            }
        };
        // (pc after the branch, target, which branch)
        let mut far = None;
        let sources = branch_target.iter().enumerate().filter_map(|(k, t)| t.map(|t| (new_off[k] + 1, t, Ok(k))));
        let relays = islands.iter().enumerate().map(|(id, (_, t))| (island_off[id] + 2, *t, Err(id)));
        for (pc, t, who) in sources.chain(relays) {
            let d = resolve(t)? as isize - pc as isize;
            if !(-32768..=32767).contains(&d) {
                far = Some((pc, d, t, who));
                break;
            }
        }
        let Some((pc, d, t, who)) = far else { break (new_off, island_off, new_end, new_tail) };
        // The instruction boundary furthest toward the target that is still within reach.
        let want = pc as isize + d.signum() * REACH;
        let m = new_off.partition_point(|&o| (o as isize) < want);
        let m = if d > 0 { m.saturating_sub(1) } else { m }.min(insts.len());
        let id = islands.len();
        islands.push((m, t));
        match who {
            Ok(k) => branch_target[k] = Some(Target::Island(id)),
            Err(i) => islands[i].1 = Target::Island(id),
        }
        if islands.len() > 4096 {
            return Err("branch islands do not converge".into());
        }
    };
    let resolve = |t: Target| -> usize {
        match t {
            Target::Island(id) => island_off[id] + 1,
            Target::Old(old) if old >= end => new_tail + (old - end),
            Target::Old(old) => new_off[index[&old]],
        }
    };
    let map = |old: usize| -> Result<usize, String> {
        if old >= end {
            Ok(new_tail + (old - end))
        } else {
            index.get(&old).map(|&k| new_off[k]).ok_or(format!("target {:#x} is not an instruction boundary", old * 4))
        }
    };
    let mut branches = 0;
    for (k, t) in branch_target.iter().enumerate() {
        if let Some(t) = t {
            let ns = resolve(*t) as isize - (new_off[k] as isize + 1);
            pieces[k][0].set("simm16", ns as i16 as u16 as u32);
            branches += 1;
        }
    }
    for &(g, a) in &relocs {
        let pc_old = insts[g].0 + 1;
        let lit = insts[a].1.literal.unwrap();
        let target = (pc_old * 4) as i64 + lit as i32 as i64;
        if target % 4 != 0 || target < 0 {
            return Err(format!("unaligned PC-relative target {target:#x}"));
        }
        let nt = map(target as usize / 4)?;
        let pc_new = new_off[g] + 1;
        pieces[a][0].literal = Some(((nt as i64 - pc_new as i64) * 4) as i32 as u32);
    }

    let mut out = Vec::with_capacity(new_tail + tail.len() + 16);
    let mut by_pos: Vec<Vec<usize>> = vec![vec![]; insts.len() + 1];
    for (id, (k, _)) in islands.iter().enumerate() {
        by_pos[*k].push(id);
    }
    for (k, p) in pieces.iter().enumerate() {
        for &id in &by_pos[k] {
            debug_assert_eq!(out.len(), island_off[id]);
            s_branch(1).encode(&mut out);
            s_branch(resolve(islands[id].1) as isize - (island_off[id] as isize + 2)).encode(&mut out);
        }
        for i in p {
            i.encode(&mut out);
        }
    }
    debug_assert_eq!(out.len(), new_end);
    out.resize(new_tail, S_CODE_END);
    out.extend_from_slice(tail);
    // Instruction prefetch past the end reads s_code_end, as LLVM pads.
    out.extend(std::iter::repeat_n(S_CODE_END, 16));
    let mut island_offs = island_off.clone();
    island_offs.sort();
    Ok(Lowered { code: out, vgprs: ps5_vgprs + (mads > 0) as u32, mads, branches, pc_relocs: relocs.len(), islands: island_offs })
}

/// Structural check of a lowering: re-decoding the output gives the input's instructions in
/// order (each mad as its mul + add), every branch and PC-relative address lands on the image of
/// its old target, and the tail data is intact.
pub fn verify(code: &[u32], l: &Lowered) -> Result<(), String> {
    let (old, _) = program_insts(code);
    let (new, _) = decode(&l.code);
    let mut j = 0;
    let mut image = std::collections::HashMap::new();
    let end_old = old.last().map(|(o, i)| o + i.len_dwords()).unwrap();
    for (o, i) in &old {
        while l.islands.contains(&new.get(j).map(|n| n.0).ok_or("output too short")?) {
            if new[j].1.w[0] != 0xBF82_0001 || new[j + 1].1.w[0] >> 16 != 0xBF82 {
                return Err(format!("malformed branch island at {:#x}", new[j].0 * 4));
            }
            j += 2;
        }
        image.insert(*o, new[j].0);
        let expect: Vec<Inst> = match lower_mad(i, 0)? {
            Some(_) => {
                let (a, b) = (&new[j].1, &new[j + 1].1);
                if (a.format, a.op as u32, b.format, b.op as u32) != (Format::Vop3, V_MUL_F32_E64, Format::Vop3, V_ADD_F32_E64) {
                    return Err(format!("mad at {:#x} not lowered to mul+add", o * 4));
                }
                j += 2;
                continue;
            }
            None => vec![i.clone()],
        };
        let n = &new[j].1;
        let same_shape = n.format == expect[0].format && n.op == expect[0].op && n.len_dwords() == expect[0].len_dwords();
        if !same_shape {
            return Err(format!("instruction at {:#x} changed shape", o * 4));
        }
        let mut n_cmp = n.clone();
        if n.format == Format::Sop2 && n.op == S_ADD_U32 {
            n_cmp.literal = expect[0].literal; // PC-relative literals are checked below
        }
        if !is_branch(i) && n_cmp != expect[0] {
            return Err(format!("instruction at {:#x} changed", o * 4));
        }
        j += 1;
    }
    let tail_old = &code[end_old..];
    let end_new = new.get(j - 1).map(|(o, i)| o + i.len_dwords()).unwrap();
    let tail_at = (end_new..l.code.len()).find(|&k| l.code[k..].starts_with(tail_old) && (k as isize - end_old as isize) % 64 == 0);
    let tail_new = tail_at.ok_or("tail data missing")?;
    let map = |t: usize| if t >= end_old { Some(tail_new + t - end_old) } else { image.get(&t).copied() };
    for (k, (o, i)) in old.iter().enumerate() {
        if is_branch(i) {
            let t_old = (*o as isize + 1 + i.get("simm16") as u16 as i16 as isize) as usize;
            let no = image[o];
            let ni = decode(&l.code[no..]).0.into_iter().next().unwrap().1;
            let mut t_new = (no as isize + 1 + ni.get("simm16") as u16 as i16 as isize) as usize;
            // Follow island relays to the final target.
            while t_new > 0 && l.islands.contains(&(t_new - 1)) {
                t_new = (t_new as isize + 1 + l.code[t_new] as u16 as i16 as isize) as usize;
            }
            if map(t_old) != Some(t_new) {
                return Err(format!("branch at {:#x} lands wrong", o * 4));
            }
        }
        if i.format == Format::Sop1 && i.op == S_GETPC_B64 {
            let (ao, a) = old[k + 1..].iter().find(|(_, a)| a.format == Format::Sop2 && a.op == S_ADD_U32).unwrap();
            let t_old = ((o + 1) as i64 * 4 + a.literal.unwrap() as i32 as i64) as usize / 4;
            let na = decode(&l.code[image[ao]..]).0.into_iter().next().unwrap().1;
            let t_new = ((image[o] + 1) as i64 * 4 + na.literal.unwrap() as i32 as i64) as usize / 4;
            if map(t_old) != Some(t_new) {
                return Err(format!("PC-relative address at {:#x} lands wrong", o * 4));
            }
        }
    }
    Ok(())
}

/// Lowers the whole corpus, verifies each result, and writes out/rdna2/<hash>.bin plus
/// out/rdna2/split/<hash>.hex (marker-separated, for LLVM's gfx1036 decoder).
pub fn lower_all() -> Result<(), String> {
    std::fs::create_dir_all("out/rdna2/split").map_err(|e| e.to_string())?;
    let (mut ok, mut mads, mut progs_mad, mut br, mut rel, mut isl) = (0, 0, 0, 0, 0, 0);
    let mut errs = Vec::new();
    for (h, code) in super::check::programs() {
        let l = match lower(&code).and_then(|l| verify(&code, &l).map(|_| l)) {
            Ok(l) => l,
            Err(e) => {
                errs.push(format!("{h}: {e}"));
                continue;
            }
        };
        ok += 1;
        mads += l.mads;
        progs_mad += (l.mads > 0) as usize;
        br += l.branches;
        rel += l.pc_relocs;
        isl += l.islands.len();
        let bytes: Vec<u8> = l.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(format!("out/rdna2/{h}.bin"), &bytes).map_err(|e| e.to_string())?;
        let (insts, _) = program_insts(&l.code);
        let mut line = String::new();
        for (_, i) in insts {
            let mut w = Vec::new();
            i.encode(&mut w);
            w.push(0xBF80_03FE);
            for d in w {
                for b in d.to_le_bytes() {
                    line += &format!("0x{b:02x} ");
                }
            }
        }
        std::fs::write(format!("out/rdna2/split/{h}.hex"), line.trim_end()).map_err(|e| e.to_string())?;
    }
    println!("lowered and verified {ok} programs: {mads} multiply-adds split in {progs_mad} programs, {br} branches and {rel} PC-relative addresses re-targeted, {isl} branch islands");
    for e in errs.iter().take(10) {
        println!("  {e}");
    }
    if errs.is_empty() { Ok(()) } else { Err(format!("{} programs failed", errs.len())) }
}
