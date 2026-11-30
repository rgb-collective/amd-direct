//! Lays out a lowered program: each source instruction has become a piece of target dwords of a
//! possibly different length, so everything position-dependent is re-targeted:
//! - Branches (SOPP simm16, the low 16 bits of a one-dword piece in every generation).
//! - PC-relative addresses (s_getpc_b64 sN; s_add_u32 sN, literal, sN): GTA's compute programs
//!   keep a constant table after s_endpgm and address it this way. The literal is the last dword
//!   of the add's piece.
//! - Branches whose target moved out of simm16 reach go through islands: `s_branch +1` (the
//!   fall-through skips it) followed by `s_branch target`, placed before an instruction part-way.
//!   Islands are added until every hop reaches, so a relay may itself be relayed.
//! The data after the last s_endpgm is kept and keeps its alignment modulo 256 bytes.

use super::{Format, Inst, SRC_LITERAL};

const S_GETPC_B64: u16 = 0x1F; // SOP1 (source numbering)
const S_ADD_U32: u16 = 0x0; // SOP2

pub struct Target {
    /// `s_branch 0` in the target's encoding.
    pub s_branch: u32,
    /// The word LLVM pads code with (s_code_end).
    pub code_end: u32,
}

pub struct Layout {
    pub code: Vec<u32>,
    pub branches: usize,
    pub pc_relocs: usize,
    /// Dword offsets of the branch islands.
    pub islands: Vec<usize>,
    /// Dword offset of each source instruction's piece, then the end of the code.
    pub offsets: Vec<usize>,
    /// Dword offset of the data that followed the source's s_endpgm.
    pub tail: usize,
}

pub fn is_branch(i: &Inst) -> bool {
    i.format == Format::Sopp && (i.name().starts_with("s_branch") || i.name().starts_with("s_cbranch"))
}

/// (s_getpc_b64 index, matching s_add_u32 index) pairs of a source program.
pub fn pc_relocs(insts: &[(usize, Inst)]) -> Result<Vec<(usize, usize)>, String> {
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
    Ok(relocs)
}

#[derive(Clone, Copy)]
enum To {
    Old(usize),
    Island(usize),
}

/// `insts`: the source program up to its last s_endpgm; `end`: its length in dwords; `tail`: the
/// data after it; `pieces[k]`: the target dwords for source instruction k (a branch must be one
/// dword, a PC-relative add must end with its literal).
pub fn lay_out(insts: &[(usize, Inst)], end: usize, tail: &[u32], mut pieces: Vec<Vec<u32>>, t: &Target) -> Result<Layout, String> {
    let mut index = std::collections::HashMap::new();
    for (k, (o, _)) in insts.iter().enumerate() {
        index.insert(*o, k);
    }
    index.insert(end, insts.len());
    let relocs = pc_relocs(insts)?;

    const REACH: isize = 30000; // dwords; simm16 allows 32767, the margin absorbs later islands
    let mut branch_target: Vec<Option<To>> = insts
        .iter()
        .map(|(old, i)| is_branch(i).then(|| To::Old((*old as isize + 1 + i.get("simm16") as u16 as i16 as isize) as usize)))
        .collect();
    for (k, b) in branch_target.iter().enumerate() {
        if b.is_some() && pieces[k].len() != 1 {
            return Err("a branch must stay one dword".into());
        }
    }
    let mut islands: Vec<(usize, To)> = Vec::new(); // (before source instruction index, target)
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
            o += p.len();
        }
        let new_end = o;
        new_off.push(new_end);
        // The data keeps its alignment modulo 256 bytes (64 dwords); s_code_end fills the gap.
        let new_tail = new_end + (end as isize - new_end as isize).rem_euclid(64) as usize;
        let resolve = |t: To| -> Result<usize, String> {
            match t {
                To::Island(id) => Ok(island_off[id] + 1),
                To::Old(old) if old >= end => Ok(new_tail + (old - end)),
                To::Old(old) => index.get(&old).map(|&k| new_off[k]).ok_or(format!("target {:#x} is not an instruction boundary", old * 4)),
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
        let Some((pc, d, to, who)) = far else { break (new_off, island_off, new_end, new_tail) };
        // The instruction boundary furthest toward the target that is still within reach.
        let want = pc as isize + d.signum() * REACH;
        let m = new_off.partition_point(|&o| (o as isize) < want);
        let m = if d > 0 { m.saturating_sub(1) } else { m }.min(insts.len());
        let id = islands.len();
        islands.push((m, to));
        match who {
            Ok(k) => branch_target[k] = Some(To::Island(id)),
            Err(i) => islands[i].1 = To::Island(id),
        }
        if islands.len() > 4096 {
            return Err("branch islands do not converge".into());
        }
    };
    let map = |old: usize| -> Result<usize, String> {
        if old >= end {
            Ok(new_tail + (old - end))
        } else {
            index.get(&old).map(|&k| new_off[k]).ok_or(format!("target {:#x} is not an instruction boundary", old * 4))
        }
    };
    let resolve = |t: To| -> usize {
        match t {
            To::Island(id) => island_off[id] + 1,
            To::Old(old) if old >= end => new_tail + (old - end),
            To::Old(old) => new_off[index[&old]],
        }
    };
    let simm = |d: isize| d as i16 as u16 as u32;
    let mut branches = 0;
    for (k, to) in branch_target.iter().enumerate() {
        if let Some(to) = to {
            let d = resolve(*to) as isize - (new_off[k] as isize + 1);
            pieces[k][0] = pieces[k][0] & 0xFFFF_0000 | simm(d);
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
        // The PC is the address after the last dword of the getpc piece.
        let pc_new = new_off[g] + pieces[g].len();
        *pieces[a].last_mut().unwrap() = ((nt as i64 - pc_new as i64) * 4) as i32 as u32;
    }

    let mut out = Vec::with_capacity(new_tail + tail.len() + 16);
    let mut by_pos: Vec<Vec<usize>> = vec![vec![]; insts.len() + 1];
    for (id, (k, _)) in islands.iter().enumerate() {
        by_pos[*k].push(id);
    }
    for (k, p) in pieces.iter().enumerate() {
        for &id in &by_pos[k] {
            debug_assert_eq!(out.len(), island_off[id]);
            out.push(t.s_branch | 1);
            out.push(t.s_branch | simm(resolve(islands[id].1) as isize - (island_off[id] as isize + 2)));
        }
        out.extend_from_slice(p);
    }
    debug_assert_eq!(out.len(), new_end);
    out.resize(new_tail, t.code_end);
    out.extend_from_slice(tail);
    // Instruction prefetch past the end reads s_code_end, as LLVM pads.
    out.extend(std::iter::repeat_n(t.code_end, 16));
    let mut island_offs = island_off;
    island_offs.sort();
    Ok(Layout { code: out, branches, pc_relocs: relocs.len(), islands: island_offs, offsets: new_off, tail: new_tail })
}

/// Re-derives every position-dependent value from the laid-out bytes: each branch (followed
/// through its islands) lands on the piece of its source target, each PC-relative literal
/// reaches the image of its source address, and the tail data is intact.
pub fn verify(insts: &[(usize, Inst)], end: usize, tail: &[u32], l: &Layout, t: &Target) -> Result<(), String> {
    let mut index = std::collections::HashMap::new();
    for (k, (o, _)) in insts.iter().enumerate() {
        index.insert(*o, k);
    }
    index.insert(end, insts.len());
    let map = |old: usize| -> Option<usize> {
        if old >= end { Some(l.tail + old - end) } else { index.get(&old).map(|&k| l.offsets[k]) }
    };
    if l.code[l.tail..l.tail + tail.len()] != *tail || (l.tail as isize - end as isize).rem_euclid(64) != 0 {
        return Err("tail data moved or changed".into());
    }
    for &isl in &l.islands {
        if l.code[isl] != t.s_branch | 1 || l.code[isl + 1] & 0xFFFF_0000 != t.s_branch {
            return Err(format!("malformed branch island at {:#x}", isl * 4));
        }
    }
    let simm = |w: u32| w as u16 as i16 as isize;
    for (k, (old, i)) in insts.iter().enumerate() {
        if is_branch(i) {
            let want = map((*old as isize + 1 + simm(i.w[0])) as usize);
            let mut at = (l.offsets[k] as isize + 1 + simm(l.code[l.offsets[k]])) as usize;
            let mut hops = 0;
            while at > 0 && l.islands.binary_search(&(at - 1)).is_ok() {
                at = (at as isize + 1 + simm(l.code[at])) as usize;
                hops += 1;
                if hops > 64 {
                    return Err("island loop".into());
                }
            }
            if want != Some(at) {
                return Err(format!("branch at {:#x} lands wrong", old * 4));
            }
        }
    }
    for (g, a) in pc_relocs(insts)? {
        let want = map((((insts[g].0 + 1) * 4) as i64 + insts[a].1.literal.unwrap() as i32 as i64) as usize / 4);
        // The PC is the address after the getpc piece; the literal is the last dword of the add's piece.
        let lit = l.code[l.offsets[a + 1] - 1 - island_dwords_before(l, a + 1, l.offsets[a + 1])];
        let pc = l.offsets[g + 1] - island_dwords_before(l, g + 1, l.offsets[g + 1]);
        let got = ((pc * 4) as i64 + lit as i32 as i64) as usize / 4;
        if want != Some(got) {
            return Err(format!("PC-relative address at {:#x} lands wrong", insts[g].0 * 4));
        }
    }
    Ok(())
}

/// Islands sit immediately before a piece; the dwords between the previous piece's end and
/// `next_off` (the next piece's start) are island dwords.
fn island_dwords_before(l: &Layout, _k: usize, next_off: usize) -> usize {
    let mut n = 0;
    while next_off >= n + 2 && l.islands.binary_search(&(next_off - n - 2)).is_ok() {
        n += 2;
    }
    n
}
