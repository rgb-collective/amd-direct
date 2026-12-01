//! RDNA 4 lowering: FLAT (flat_*, global_*, scratch_*) to the GFX12 VFLAT / VGLOBAL / VSCRATCH
//! encodings, and s_getreg / s_setreg; target dwords.
//!
//! GFX12 encodes all three segments in one 96-bit format (LLVM's VFLAT_Real):
//!   dword 0: saddr [6:0], opcode [21:14], segment [25:24] (0 flat, 1 scratch, 2 global), 0x3B [31:26]
//!   dword 1: vdst [7:0], sve [17] (scratch: vaddr is used), scope [19:18], temporal hint [22:20],
//!            vdata [30:23]
//!   dword 2: vaddr [7:0], offset [31:8], 24 bits signed
//! against GFX10's 64-bit one with a 12-bit offset (signed for global and scratch), the segment in
//! bits 14-15 and glc/slc/dlc cache bits. "No saddr" is the null register in both: 125 on GFX10,
//! 124 on GFX11+. The opcodes are renumbered (and dwordx3 / dwordx4 change places).
//!
//! Addresses are formed the same way on both generations: global with saddr is the 64-bit SGPR
//! pair plus the 32-bit VGPR, zero-extended, plus the offset; without saddr the VGPR pair holds a
//! 64-bit address. Scratch with a VGPR is the wave's scratch base plus the 32-bit VGPR plus the
//! offset. Global and scratch loads count on vmcnt on GFX10 and on loadcnt on GFX12; a flat
//! store counts on both the store and the LDS counter in both (vscnt + lgkmcnt, storecnt + dscnt).
//!
//! Global stores and atomics (not in the game's programs; other producers of GFX10 code use
//! them) are one VGLOBAL instruction each, with the address formed as for the loads. A store
//! takes vdata; an atomic takes vdata and, when it returns the previous value, vdst. A store and
//! an atomic that returns nothing count on vscnt / storecnt, a returning atomic on vmcnt /
//! loadcnt, which is the split mod.rs already translates waits by.
//!
//! Cache policy. GFX10 has the glc, slc and dlc bits, GFX12 a coherence scope (CU 0, SE 1,
//! device 2, system 3; dword 1 bits 19:18) and a temporal hint (bits 22:20). On an atomic glc
//! does not select a cache level: it asks for the value the memory held before the operation,
//! which on GFX12 is bit 0 of the temporal hint (TH_ATOMIC_RETURN; LLVM refuses a returning
//! atomic without it). A GFX10 atomic always has device scope, so every atomic is given
//! SCOPE_DEV, as vbuffer.rs and vimage.rs do for theirs. Loads and stores are lowered only with
//! all three bits clear (scope CU, regular hint), and atomics only without slc and dlc.
//!
//! Flat-segment accesses pick LDS, scratch or global memory by address: the 4 GB shared (LDS) and
//! private (scratch) apertures start at the two 16-bit bases in SH_MEM_BASES, shifted left 48
//! (readable in a program as src_shared_base / src_private_base). The PS5 has private = 0x7000
//! and shared = 0x8000, and its programs build such addresses from literals (the ray-traversal
//! stack: high dword = v_med3_u32 0x80000000, 0x70000000, stack pointer). The amdgpu kernel
//! driver programs private = 0x1000 and shared = 0x2000 for user contexts and user space cannot
//! change them, so flat_store_dword moves the address into the target's apertures first (see
//! `flat_store`). The `ds-flat-probe` command (src/vflat_probe.rs) reads the bases back and runs that move on the RDNA 2 iGPU.
//!
//! Scratch: on GFX10 the program itself sets the scratch base (s_setreg_b32 FLAT_SCR_LO/HI, from
//! the scratch buffer address in a descriptor plus the per-wave offset the hardware passes in the
//! SGPR after the user data). GFX11+ has no writable FLAT_SCR: the base is architected, set per
//! wave by the hardware from COMPUTE_DISPATCH_SCRATCH_BASE_LO/HI and the wave's slot in the ring
//! sized by COMPUTE_TMPRING_SIZE (with SCRATCH_EN in COMPUTE_PGM_RSRC2). The two s_setreg_b32
//! are therefore dropped, and the dispatch has to provide a scratch ring whose per-wave size is
//! at least the PS5 program's.


use super::{alu, sgpr, Cx, Todo};
use crate::isa::{Ext, Format, Inst, SRC_LITERAL};

const SEG_FLAT: u32 = 0;
const SEG_SCRATCH: u32 = 1;
const SEG_GLOBAL: u32 = 2;
/// The null register in GFX10 numbering: "no saddr".
const SADDR_NONE: u32 = 0x7D;
const VCC_LO: u32 = 106;

/// High dword of the aperture bases: what the PS5 programs assume and what the amdgpu kernel
/// driver sets for user contexts (gmc.private_aperture_start / shared_aperture_start).
const PS5_PRIVATE_HI: u32 = 0x7000_0000;
const PS5_SHARED_HI: u32 = 0x8000_0000;
const TARGET_PRIVATE_HI: u32 = 0x1000_0000;
const TARGET_SHARED_HI: u32 = 0x2000_0000;

const HWREG_FLAT_SCR_LO: u32 = 20;
const HWREG_FLAT_SCR_HI: u32 = 21;

/// Coherence scope of the whole device, and temporal-hint bit 0 on an atomic: return the value
/// the memory held before the operation.
const SCOPE_DEV: u32 = 2;
const TH_ATOMIC_RETURN: u32 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Store,
    Atomic,
}

/// The GFX12 opcode and the kind of the GFX10 opcodes this file has checked against the
/// reference assembler (the 7-bit opcode, the same in all three segments).
fn op12(op: u32) -> Option<(u32, Kind)> {
    use Kind::*;
    Some(match op {
        0x0C => (0x14, Load),   // *_load_dword   -> *_load_b32
        0x0D => (0x15, Load),   // *_load_dwordx2 -> *_load_b64
        0x0F => (0x16, Load),   // *_load_dwordx3 -> *_load_b96
        0x0E => (0x17, Load),   // *_load_dwordx4 -> *_load_b128
        0x18 => (0x18, Store),  // *_store_byte   -> *_store_b8
        0x1C => (0x1A, Store),  // *_store_dword  -> *_store_b32
        0x30 => (0x33, Atomic), // *_atomic_swap  -> *_atomic_swap_b32
        0x32 => (0x35, Atomic), // *_atomic_add   -> *_atomic_add_u32
        0x33 => (0x36, Atomic), // *_atomic_sub   -> *_atomic_sub_u32
        0x35 => (0x38, Atomic), // *_atomic_smin  -> *_atomic_min_i32
        0x36 => (0x39, Atomic), // *_atomic_umin  -> *_atomic_min_u32
        0x37 => (0x3A, Atomic), // *_atomic_smax  -> *_atomic_max_i32
        0x38 => (0x3B, Atomic), // *_atomic_umax  -> *_atomic_max_u32
        0x39 => (0x3C, Atomic), // *_atomic_and   -> *_atomic_and_b32
        0x3A => (0x3D, Atomic), // *_atomic_or    -> *_atomic_or_b32
        0x3B => (0x3E, Atomic), // *_atomic_xor   -> *_atomic_xor_b32
        _ => return None,
    })
}

/// One VFLAT / VSCRATCH / VGLOBAL instruction. `saddr` is in target numbering; `cpol` is the
/// scope in bits 1:0 and the temporal hint in bits 4:2 (0: CU scope, regular hint).
fn vflat(seg: u32, op: u32, saddr: u32, vdst: u32, sve: bool, cpol: u32, vdata: u32, vaddr: u32, offset: i32) -> [u32; 3] {
    [0x3B << 26 | seg << 24 | op << 14 | saddr, vdst | (sve as u32) << 17 | cpol << 18 | vdata << 23, vaddr | (offset as u32 & 0xFF_FFFF) << 8]
}

/// A VOP2 instruction in source numbering; `src0` is a 9-bit operand (0xFF: `literal`).
fn vop2(op: u16, vdst: u32, src0: u32, vsrc1: u32, literal: Option<u32>) -> Inst {
    let mut i = Inst { format: Format::Vop2, op, w: [0, 0], ext: Ext::None, literal, nsa: vec![] };
    i.set("op", op as u32);
    i.set("vdst", vdst);
    i.set("src0", src0);
    i.set("vsrc1", vsrc1);
    i
}

/// v_mov_b32 vdst, vsrc in source numbering.
fn vmov(vdst: u32, vsrc: u32) -> Inst {
    let mut i = Inst { format: Format::Vop1, op: V_MOV_B32, w: [0x3F << 25, 0], ext: Ext::None, literal: None, nsa: vec![] };
    i.set("op", V_MOV_B32 as u32);
    i.set("vdst", vdst);
    i.set("src0", 256 + vsrc);
    i
}

const V_MOV_B32: u16 = 0x01; // VOP1
const V_ASHRREV_I32: u16 = 0x18; // VOP2
const V_AND_B32: u16 = 0x1B;
const V_ADD_NC_U32: u16 = 0x25;
const V_SUB_NC_U32: u16 = 0x26;

/// flat_store_dword v[a:a+1], vd with the address moved from the PS5's apertures to the target's.
/// Both PS5 apertures are the same distance above the target's, and no other address has a high
/// dword of 0x70000000 or more (GPU virtual addresses are 48 bits), so
///   hi' = hi - (((hi + 0x10000000) >>s 31) & 0x60000000)
/// takes 0x70000000 to 0x10000000 and 0x80000000 to 0x20000000 and leaves a global address as it
/// is. The moved address is built in two spare VGPRs; no flag or scalar register is touched.
fn flat_store(op: u32, a: u32, d: u32, cx: &Cx) -> Result<Vec<u32>, Todo> {
    const DOWN: u32 = PS5_PRIVATE_HI - TARGET_PRIVATE_HI;
    const _: () = assert!(PS5_SHARED_HI - TARGET_SHARED_HI == DOWN && PS5_PRIVATE_HI < PS5_SHARED_HI);
    // Added to the high dword, this sets the sign bit from the private base upwards.
    const TO_SIGN: u32 = 0x8000_0000 - PS5_PRIVATE_HI;
    let (lo, hi) = (cx.tmp, cx.tmp + 1);
    let seq = [
        vmov(lo, a),
        vop2(V_ADD_NC_U32, hi, SRC_LITERAL, a + 1, Some(TO_SIGN)),
        vop2(V_ASHRREV_I32, hi, 128 + 31, hi, None),
        vop2(V_AND_B32, hi, SRC_LITERAL, hi, Some(DOWN)),
        vop2(V_SUB_NC_U32, hi, 256 + a + 1, hi, None),
    ];
    let mut w = Vec::new();
    for i in &seq {
        alu(i)?.encode(&mut w);
    }
    w.extend(vflat(SEG_FLAT, op, sgpr(SADDR_NONE), 0, false, 0, d, lo, 0));
    Ok(w)
}

pub fn lower(i: &Inst, cx: &Cx) -> Result<Vec<u32>, Todo> {
    if i.stray_bits().0 != 0 {
        return Err("FLAT with reserved bits set");
    }
    let (op, kind) = op12(i.get("op")).ok_or("FLAT opcode outside the checked set")?;
    // glc/slc/dlc select a cache policy; GFX12 has scope and temporal-hint fields instead. Loads
    // and stores are only lowered with the default (all clear -> scope CU, regular temporal
    // hint: all clear). On an atomic glc means "return the previous value" (see the file comment).
    let glc = i.get("glc") != 0;
    let cpol = match kind {
        Kind::Atomic if i.get("slc") | i.get("dlc") == 0 => SCOPE_DEV | if glc { TH_ATOMIC_RETURN << 2 } else { 0 },
        _ if i.get("glc") | i.get("slc") | i.get("dlc") == 0 => 0,
        _ => return Err("FLAT with glc/slc/dlc"),
    };
    if i.get("lds") | i.get("nv") != 0 {
        return Err("FLAT with lds or nv");
    }
    let (seg, saddr) = (i.get("seg"), i.get("saddr"));
    let store_dword = i.get("op") == 0x1C;
    // 12 bits, signed for global and scratch.
    let offset = (i.get("offset") as i32) << 20 >> 20;
    let (addr, data, vdst) = (i.get("addr"), i.get("data"), i.get("vdst"));
    match seg {
        SEG_GLOBAL => {
            // An SGPR pair or vcc as the 64-bit base; anything else in the field (m0, exec, ttmp)
            // is not something the checked programs do.
            let saddr12 = match saddr {
                SADDR_NONE => sgpr(SADDR_NONE),
                s if s <= VCC_LO => s,
                _ => return Err("global_* with an unusual saddr register"),
            };
            // GFX10 reads vdst only where a value comes back and vdata only where one goes in;
            // the other field is left zero, as the reference assemblers leave it.
            let (vdst, data) = match kind {
                Kind::Load => (vdst, 0),
                Kind::Store => (0, data),
                Kind::Atomic => (if glc { vdst } else { 0 }, data),
            };
            Ok(vflat(SEG_GLOBAL, op, saddr12, vdst, false, cpol, data, addr, offset).to_vec())
        }
        SEG_SCRATCH if kind == Kind::Load => {
            // Only "vaddr, off": base + VGPR + offset, which GFX12 selects with sve.
            if saddr != SADDR_NONE {
                return Err("scratch_* with saddr");
            }
            Ok(vflat(SEG_SCRATCH, op, sgpr(SADDR_NONE), vdst, true, cpol, 0, addr, offset).to_vec())
        }
        SEG_FLAT if store_dword => {
            if saddr != SADDR_NONE {
                return Err("flat_* with saddr");
            }
            // GFX10.1 ignores the offset of a flat-segment access to global memory; the corpus
            // has none.
            if offset != 0 {
                return Err("flat_* with an offset");
            }
            flat_store(op, addr, data, cx)
        }
        _ => Err("FLAT segment/opcode combination outside the checked set"),
    }
}

/// s_getreg_b32 / s_setreg_b32 / s_setreg_imm32_b32 (SOPK 0x12, 0x13, 0x15). simm16 is the
/// register id in bits 0-5, the bit offset in 6-10 and the width minus one in 11-15.
pub fn lower_setreg(i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    let id = i.get("simm16") & 0x3F;
    if id != HWREG_FLAT_SCR_LO && id != HWREG_FLAT_SCR_HI {
        return Err("s_getreg/s_setreg of a register other than FLAT_SCR");
    }
    match i.op {
        // Writing the scratch base: the hardware sets it on GFX12 (see the file comment).
        0x13 => Ok(vec![]),
        // Reading it back would return the hardware's base, not the value the program wrote;
        // the immediate form would be a base that does not come from the dispatch at all.
        _ => Err("s_getreg / s_setreg_imm32 of FLAT_SCR"),
    }
}
