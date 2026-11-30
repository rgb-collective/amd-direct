//! RDNA 4 lowering: MIMG (image_*) to the GFX12 VIMAGE/VSAMPLE encodings, target dwords.
//!
//! GFX12 splits MIMG in two 96-bit formats: VSAMPLE (0x39) for everything that takes a sampler,
//! VIMAGE (0x34) for loads, stores, atomics, resinfo and the BVH lookups.
//!
//! ```text
//! dword 0   [2:0] dim  [3] tfe (VSAMPLE)  [4] r128  [5] d16  [6] a16  [13] unorm (VSAMPLE)
//!           [21:14] op  [25:22] dmask  [31:26] 0x34 / 0x39
//! dword 1   [7:0] vdata  [8] lwe (VSAMPLE)  [17:9] rsrc  [19:18] scope  [22:20] th
//!           VSAMPLE: [31:23] samp      VIMAGE: [23] tfe  [31:24] vaddr4
//! dword 2   vaddr0, vaddr1, vaddr2, vaddr3 (8 bits each)
//! ```
//!
//! What changes against the GFX10 layout:
//! - Every address component names its own register (GFX10 needs the NSA dwords for that; without
//!   them the components are consecutive from `vaddr`). VIMAGE has five slots. VSAMPLE has four:
//!   with more components the fourth slot is the first of consecutive registers holding the rest
//!   (no opcode lowered here has more than four). Component order and count per (opcode, dim,
//!   a16) are the same as on GFX10.
//! - BVH lookups take five operands instead of 11/12 components: node pointer (two consecutive
//!   registers for bvh64), ray extent, and origin, direction and inverse direction as three
//!   consecutive registers each. Vectors the program holds in scattered registers are copied to
//!   scratch registers first.
//! - `rsrc` and `samp` are register numbers, not register / 4.
//! - VIMAGE has neither `unorm` nor `lwe`. Unorm only affects how a sampler scales coordinates.
//! - glc/slc/dlc are gone: a scope (which cache levels may serve the access) and a temporal hint
//!   replace them. An atomic returns the previous value when bit 0 of its hint is set, which is
//!   what glc meant on an atomic.
//! - Opcodes are renumbered. image_gather4_l_o has no GFX12 opcode.

use super::{alu, sgpr, Cx, Todo, SPARE_VGPRS};
use crate::isa::{Ext, Format, Inst};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Store,
    ResInfo,
    Atomic,
    Sample,
    Bvh,
}

struct Op {
    /// GFX12 opcode.
    op: u32,
    kind: Kind,
    /// Address words in front of the coordinates (offset, compare value), one register each.
    extra: u32,
    /// Whether a LOD or mip level follows the coordinates. BVH: the node pointer is 64-bit.
    lod: bool,
}

/// The opcodes lowered here, by GFX10 number.
fn op_info(op: u16) -> Result<Op, Todo> {
    use Kind::*;
    let (op, kind, extra, lod) = match op {
        0x00 => (0x00, Load, 0, false),   // image_load
        0x01 => (0x01, Load, 0, true),    // image_load_mip
        0x08 => (0x06, Store, 0, false),  // image_store
        0x09 => (0x07, Store, 0, true),   // image_store_mip
        0x0e => (0x17, ResInfo, 0, true), // image_get_resinfo
        0x0f => (0x0a, Atomic, 0, false), // image_atomic_swap
        0x10 => (0x0b, Atomic, 0, false), // image_atomic_cmpswap
        0x11 => (0x0c, Atomic, 0, false), // image_atomic_add
        0x12 => (0x0d, Atomic, 0, false), // image_atomic_sub
        0x14 => (0x0e, Atomic, 0, false), // image_atomic_smin
        0x15 => (0x0f, Atomic, 0, false), // image_atomic_umin
        0x16 => (0x10, Atomic, 0, false), // image_atomic_smax
        0x17 => (0x11, Atomic, 0, false), // image_atomic_umax
        0x18 => (0x12, Atomic, 0, false), // image_atomic_and
        0x19 => (0x13, Atomic, 0, false), // image_atomic_or
        0x1a => (0x14, Atomic, 0, false), // image_atomic_xor
        0x1b => (0x15, Atomic, 0, false), // image_atomic_inc
        0x1c => (0x16, Atomic, 0, false), // image_atomic_dec
        0x20 => (0x1b, Sample, 0, false), // image_sample
        0x24 => (0x1d, Sample, 0, true),  // image_sample_l
        0x27 => (0x1f, Sample, 0, false), // image_sample_lz
        0x2f => (0x24, Sample, 1, false), // image_sample_c_lz
        0x44 => (0x30, Sample, 0, true),  // image_gather4_l
        0x47 => (0x32, Sample, 0, false), // image_gather4_lz
        0x57 => (0x36, Sample, 1, false), // image_gather4_lz_o
        0xe6 => (0x19, Bvh, 0, false),    // image_bvh_intersect_ray
        0xe7 => (0x1a, Bvh, 0, true),     // image_bvh64_intersect_ray
        // GFX11 dropped every gather4 with an offset except _o, _lz_o and _c_lz_o. The offset
        // cannot be folded into the coordinates exactly: it is added in texels of the mip level
        // the sampler selects, after the coordinates are scaled.
        0x54 => return Err("image_gather4_l_o: no GFX12 opcode"),
        _ => return Err("MIMG opcode outside the corpus"),
    };
    Ok(Op { op, kind, extra, lod })
}

/// Number of address registers: the extra words, then coordinates and LOD/mip, which a16 packs
/// two to a register.
fn addr_words(o: &Op, dim: u32, a16: bool) -> u32 {
    if o.kind == Kind::ResInfo {
        return 1; // the mip level only
    }
    let coords = [1, 2, 3, 3, 2, 3, 3, 4][dim as usize] + o.lod as u32;
    o.extra + if a16 { coords.div_ceil(2) } else { coords }
}

/// The address registers the instruction names, in component order.
fn addr_regs(i: &Inst, n: usize) -> Result<Vec<u32>, Todo> {
    let first = i.get("vaddr");
    if i.nsa.is_empty() {
        return Ok((0..n as u32).map(|k| first + k).collect());
    }
    let mut v = vec![first];
    for d in &i.nsa {
        v.extend(d.to_le_bytes().iter().map(|&b| b as u32));
    }
    if v.len() < n {
        return Err("NSA list shorter than the address");
    }
    v.truncate(n);
    Ok(v)
}

fn consecutive(r: &[u32]) -> bool {
    r.windows(2).all(|p| p[1] == p[0] + 1)
}

/// Hands out scratch registers and collects the copies into them.
struct Scratch {
    next: u32,
    end: u32,
    code: Vec<u32>,
}

impl Scratch {
    fn new(cx: &Cx) -> Scratch {
        // A register field is 8 bits: the scratch registers end at v255 even if the program
        // leaves fewer than SPARE_VGPRS above its own.
        Scratch { next: cx.tmp, end: (cx.tmp + SPARE_VGPRS).min(256), code: Vec::new() }
    }

    /// The first of `regs.len()` consecutive registers holding the values of `regs`: `regs[0]`
    /// itself when they already are consecutive, else scratch registers filled by v_mov_b32.
    fn run(&mut self, regs: &[u32]) -> Result<u32, Todo> {
        if consecutive(regs) {
            return Ok(regs[0]);
        }
        let base = self.next;
        if base + regs.len() as u32 > self.end {
            return Err("more scattered address registers than scratch VGPRs");
        }
        for (k, &r) in regs.iter().enumerate() {
            // v_mov_b32_e32 (VOP1 opcode 1 in source numbering)
            let w0 = 0x7E00_0000 | (base + k as u32) << 17 | 1 << 9 | (256 + r);
            let mov = Inst { format: Format::Vop1, op: 1, w: [w0, 0], ext: Ext::None, literal: None, nsa: vec![] };
            alu(&mov)?.encode(&mut self.code);
        }
        self.next += regs.len() as u32;
        Ok(base)
    }
}

const SCOPE_DEV: u32 = 2;
const TH_ATOMIC_RETURN: u32 = 1;

pub fn lower(i: &Inst, cx: &Cx) -> Result<Vec<u32>, Todo> {
    let o = op_info(i.op)?;
    let f = |name: &str| i.get(name);
    if f("slc") == 1 || f("dlc") == 1 {
        return Err("MIMG with slc or dlc");
    }
    let vsample = o.kind == Kind::Sample;
    let mut scratch = Scratch::new(cx);
    let mut vaddr = [0u32; 5];
    let (dim, dmask, r128);
    if o.kind == Kind::Bvh {
        // The fields LLVM fixes for a BVH lookup on either generation.
        if f("dmask") != 0xF || f("r128") != 1 || f("d16") == 1 || f("tfe") == 1 || f("lwe") == 1 || f("glc") == 1 {
            return Err("BVH lookup with unexpected modifiers");
        }
        if f("a16") == 1 {
            // GFX10 packs the halves as (dir.x, dir.y) (dir.z, inv.x) (inv.y, inv.z); GFX12 wants
            // (dir.x, inv.x) (dir.y, inv.y) (dir.z, inv.z).
            return Err("BVH lookup with a16: direction halves are packed differently");
        }
        // node pointer, ray extent, origin xyz, direction xyz, inverse direction xyz
        let node = 1 + o.lod as usize;
        let regs = addr_regs(i, node + 10)?;
        let mut at = 0;
        for (slot, len) in [node, 1, 3, 3, 3].into_iter().enumerate() {
            vaddr[slot] = scratch.run(&regs[at..at + len])?;
            at += len;
        }
        (dim, dmask, r128) = (0, 0xF, 1);
    } else {
        (dim, dmask, r128) = (f("dim"), f("dmask"), f("r128"));
        if dim >= 6 {
            return Err("MSAA image");
        }
        if !vsample && f("lwe") == 1 {
            return Err("lwe on a VIMAGE instruction");
        }
        let regs = addr_regs(i, addr_words(&o, dim, f("a16") == 1) as usize)?;
        if regs.len() > if vsample { 4 } else { 5 } {
            return Err("more address registers than slots");
        }
        vaddr[..regs.len()].copy_from_slice(&regs);
    }
    // Cache policy. On GFX10 an atomic always has device scope and glc only asks for the previous
    // value; a store with glc has device scope; a load with glc is coherent within its shader
    // array. GFX12 states the scope outright, and device scope covers all three.
    let glc = f("glc");
    let (scope, th) = match o.kind {
        Kind::Atomic => (SCOPE_DEV, if glc == 1 { TH_ATOMIC_RETURN } else { 0 }),
        _ => (if glc == 1 { SCOPE_DEV } else { 0 }, 0),
    };
    let mut w0 = (if vsample { 0x39 } else { 0x34 }) << 26 | dmask << 22 | o.op << 14 | f("a16") << 6 | f("d16") << 5 | r128 << 4 | dim;
    let mut w1 = f("vdata") | sgpr(f("srsrc") * 4) << 9 | scope << 18 | th << 20;
    if vsample {
        w0 |= f("unorm") << 13 | f("tfe") << 3;
        w1 |= f("lwe") << 8 | sgpr(f("ssamp") * 4) << 23;
    } else {
        w1 |= f("tfe") << 23 | vaddr[4] << 24;
    }
    let w2 = vaddr[0] | vaddr[1] << 8 | vaddr[2] << 16 | vaddr[3] << 24;
    let mut w = scratch.code;
    w.extend([w0, w1, w2]);
    Ok(w)
}
