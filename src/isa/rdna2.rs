//! Lowering of a PS5 program to desktop RDNA 2 (gfx1036, the 7900X iGPU; also gfx1030-1035).
//!
//! The PS5 instruction set is GFX10.1 plus the unfused f32 multiply-adds, which desktop RDNA 2
//! dropped, and some PS5 texture instructions have console-specific sampler controls:
//! - v_mad_f32, v_mac_f32 (e32/e64), v_madmk_f32, v_madak_f32 become v_mul_f32 into a spare VGPR
//!   followed by v_add_f32: two roundings, as on the PS5 (and as Kyty's OpFMul + OpFAdd with
//!   NoContraction), so results are bit-exact. FMA would differ by up to 69 ulp in GTA's code.
//! - Checked 2D image_sample_a forms become image_sample with the proven sampler
//!   unchanged. The proof allows a zero fourth word or the audited opaque-white red sample.
//! - Full-dword SDWA v_mov_b32 negation of a VGPR or VCC_LO becomes a sign-bit XOR.
//! For the direct-drive executor only (`lower_permissive`):
//! - 128-bit and 96-bit accesses to shader-local memory become 64-bit and 32-bit accesses.
//! - Flat accesses get their address moved from the PS5's scratch and shader-local memory windows
//!   to the ones the Linux driver sets up.
//! - With `Quirks::spread_local_memory`, every access to shader-local memory goes to the first
//!   half of a 128-byte row, away from the words a hot gfx1036 returns wrongly.
//! Positions change when MADs split, so layout.rs re-targets branches and PC-relative addresses.

use super::layout::{Target, is_branch, lay_out};
use super::{Ext, Format, Inst, SRC_LITERAL, check::program_insts, decode};

#[path = "rdna2_sampler.rs"]
mod sampler;
pub use sampler::{MESH_MATERIAL_FLAG_MASK, MESH_MAX_MATERIAL_RECORDS, MeshSamplerInputs};
use sampler::{MeshSamplerProof, checked_sample_a_sites};

const V_ADD_F32_E64: u32 = 0x103;
const V_MUL_F32_E64: u32 = 0x108;
const V_MIN_U32_E64: u32 = 0x113;
const V_ASHRREV_I32_E64: u32 = 0x118;
const V_AND_B32_E64: u32 = 0x11b;
const V_ADD_NC_U32_E64: u32 = 0x125;
const V_LSHRREV_B32_E64: u32 = 0x116;
const V_LSHLREV_B32_E64: u32 = 0x11a;
const V_MBCNT_LO_U32_B32: u32 = 0x365;
const V_MBCNT_HI_U32_B32: u32 = 0x366;
const V_XOR_B32_E64: u32 = 0x11d;
const V_SUB_NC_U32_E64: u32 = 0x126;
const V_MUL_LO_U32: u32 = 0x169;
const V_MOV_B32_E64: u32 = 0x181;
const V_MAC_F32_E64: u16 = 0x11F;
const V_MAD_F32: u16 = 0x141;
const VOP2_MAC_F32: u16 = 0x1F;
const VOP2_MADMK_F32: u16 = 0x20;
const VOP2_MADAK_F32: u16 = 0x21;
const VOP1_MOV_B32: u16 = 0x01;
const VOP2_XOR_B32: u16 = 0x1d;
// Full-dword source and destination selectors, with only source negation enabled.
const SDWA_DWORD_NEGATE: u32 = (6 << 16) | (6 << 8) | (1 << 20);
const SDWA_SCALAR_SOURCE: u32 = 1 << 23;
const SRC_VCC_LO: u32 = 106;
const TARGET: Target = Target {
    s_branch: 0xBF82_0000,
    code_end: 0xBF9F_0000,
};
const S_GETPC_B64: u16 = 0x1F; // SOP1
const S_ADD_U32: u16 = 0x0; // SOP2
const IMAGE_SAMPLE: u16 = 0x20;
const IMAGE_SAMPLE_A: u16 = 0xa0;
const SAMPLE_2D_RGBA: u32 = 0xf000_0000 | (IMAGE_SAMPLE as u32) << 18 | 0xf << 8 | 1 << 3;
const SAMPLE_2D: u32 = SAMPLE_2D_RGBA & !(0xf << 8);
#[cfg(test)]
const SAMPLE_2D_RED: u32 = SAMPLE_2D | (1 << 8);

pub struct Lowered {
    pub code: Vec<u32>,
    /// VGPRs the lowered program needs (the PS5 count, plus one if a multiply-add was split or
    /// two if a flat address was moved).
    pub vgprs: u32,
    pub mads: usize,
    pub branches: usize,
    pub pc_relocs: usize,
    /// Adjusted image samples with proven canonical sampler controls. No descriptor rewrite is
    /// required for these sites. Lowering fails when the sampler cannot be proven canonical.
    pub image_sample_adjustments: usize,
    /// Dword offsets of the branch islands inserted for out-of-reach branches.
    pub islands: Vec<usize>,
    /// The program's shader-local memory was spread over twice the bytes (see
    /// `Quirks::spread_local_memory`), so it needs twice the size the guest asked for.
    pub local_memory_spread: bool,
}

/// What the GPU a program is lowered for needs beyond the instruction set.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Quirks {
    /// Keep guest programs to the first 64 bytes of every 128-byte row of shader-local memory.
    /// On a gfx1036 whose CPU cores run hot, words 29 and 30 of a row come back with flipped
    /// bits from any kind of access (the `lds_atomic_adds` and `lds_memory` probes in
    /// `direct.rs` show it), which silently breaks counting and sorting programs. Byte `a` of
    /// the guest's memory goes to `a + (a & !63)`.
    pub spread_local_memory: bool,
}

/// A VOP3 instruction from its parts: `abs`/`neg` are 3-bit per-source masks.
fn vop3(
    op: u32,
    vdst: u32,
    src: [u32; 3],
    abs: u32,
    neg: u32,
    clamp: u32,
    omod: u32,
    literal: Option<u32>,
) -> Inst {
    let mut i = Inst {
        format: Format::Vop3,
        op: op as u16,
        w: [0b110101 << 26, 0],
        ext: Ext::None,
        literal: None,
        nsa: vec![],
    };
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
fn split_mad(
    d: u32,
    [a, b, c]: [u32; 3],
    abs: u32,
    neg: u32,
    clamp: u32,
    omod: u32,
    lit: Option<u32>,
    tmp: u32,
) -> [Inst; 2] {
    let t = 256 + tmp;
    [
        vop3(V_MUL_F32_E64, tmp, [a, b, 0], abs & 3, neg & 3, 0, 0, lit),
        vop3(
            V_ADD_F32_E64,
            d,
            [t, c, 0],
            (abs >> 2 & 1) << 1,
            (neg >> 2 & 1) << 1,
            clamp,
            omod,
            lit,
        ),
    ]
}

pub(crate) fn lower_mad(i: &Inst, tmp: u32) -> Result<Option<[Inst; 2]>, String> {
    let v = |r: u32| 256 + r;
    Ok(Some(match (i.format, i.op) {
        (Format::Vop3, V_MAD_F32) => {
            if i.get("op_sel") != 0 {
                return Err("v_mad_f32 with op_sel".into());
            }
            split_mad(
                i.get("vdst"),
                [i.get("src0"), i.get("src1"), i.get("src2")],
                i.get("abs"),
                i.get("neg"),
                i.get("clamp"),
                i.get("omod"),
                i.literal,
                tmp,
            )
        }
        (Format::Vop3, V_MAC_F32_E64) => {
            let d = i.get("vdst");
            split_mad(
                d,
                [i.get("src0"), i.get("src1"), v(d)],
                i.get("abs") & 3,
                i.get("neg") & 3,
                i.get("clamp"),
                i.get("omod"),
                i.literal,
                tmp,
            )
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

fn is_sample_a(inst: &Inst) -> bool {
    inst.format == Format::Mimg && inst.op == IMAGE_SAMPLE_A
}

fn normalized_sample(inst: &Inst) -> Inst {
    let mut native = inst.clone();
    native.op = IMAGE_SAMPLE;
    native.set("opm", 0);
    native
}

fn normalize_single(inst: &Inst, mesh: bool, gs9302: bool) -> Option<Inst> {
    if is_sample_a(inst) {
        return Some(normalized_sample(inst));
    }
    if (inst.format, inst.op) != (Format::Vop1, VOP1_MOV_B32) {
        return None;
    }
    let Ext::Sdwa(extension) = inst.ext else {
        return None;
    };
    let source = extension & 0xff;
    if extension & !0xff == SDWA_DWORD_NEGATE | SDWA_SCALAR_SOURCE
        && (source == SRC_VCC_LO || (mesh && source < 104) || (gs9302 && matches!(source, 12..=14)))
    {
        // The blur kernels read VCC_LO. The checked world shaders also use ordinary SGPRs.
        // VOP3 XOR preserves the payload and changes neither EXEC nor VCC.
        return Some(vop3(
            V_XOR_B32_E64,
            inst.get("vdst"),
            [source, SRC_LITERAL, 0],
            0,
            0,
            0,
            0,
            Some(0x8000_0000),
        ));
    }
    if extension & !0xff != SDWA_DWORD_NEGATE {
        return None;
    }

    // SDWA neg flips the sign bit even for NaNs and signed zero. The e32 opcode and
    // its literal need no temporary and use the same two dwords.
    let mut xor = Inst {
        format: Format::Vop2,
        op: VOP2_XOR_B32,
        w: [0; 2],
        ext: Ext::None,
        literal: Some(0x8000_0000),
        nsa: vec![],
    };
    xor.set("op", u32::from(VOP2_XOR_B32));
    xor.set("vdst", inst.get("vdst"));
    xor.set("vsrc1", source);
    xor.set("src0", SRC_LITERAL);
    Some(xor)
}

const DS_WRITE2_B64: u16 = 0x4e;
const DS_READ2_B64: u16 = 0x77;
const DS_WRITE_B128: u16 = 0xdf;
const DS_READ_B128: u16 = 0xff;

/// A 128-bit access to shader-local memory as the pair of 64-bit accesses that desktop compilers
/// emit for it: the same bytes at the same addresses in the same instruction size. The 128-bit
/// forms return flipped bits in the last 16 bytes of a 128-byte row on a hot gfx1036 (the
/// `lds_memory` probe in `direct.rs` shows it), the paired forms do not.
fn paired_local_access(inst: &Inst) -> Option<Inst> {
    if inst.format != Format::Ds || inst.get("gds") != 0 {
        return None;
    }
    let paired = match inst.op {
        DS_WRITE_B128 => DS_WRITE2_B64,
        DS_READ_B128 => DS_READ2_B64,
        _ => return None,
    };
    // The pair's offsets count 8-byte units in 8 bits each.
    let offset = inst.get("offset0") | inst.get("offset1") << 8;
    if offset % 8 != 0 || offset / 8 >= 255 {
        return None;
    }
    let mut native = inst.clone();
    native.op = paired;
    native.set("op", u32::from(paired));
    native.set("offset0", offset / 8);
    native.set("offset1", offset / 8 + 1);
    if inst.op == DS_WRITE_B128 {
        native.set("data1", inst.get("data0") + 2);
    }
    Some(native)
}

/// A 96-bit access to shader-local memory, or a 128-bit one whose offset has no paired form, as
/// two narrower accesses to the same bytes. A read fills the half that holds the address
/// register last, because the second access still reads that register.
fn split_local_access(inst: &Inst) -> Option<[Inst; 2]> {
    const DS_WRITE_B32: u16 = 0x0d;
    const DS_READ_B32: u16 = 0x36;
    const DS_WRITE_B64: u16 = 0x4d;
    const DS_READ_B64: u16 = 0x76;
    const DS_WRITE_B96: u16 = 0xde;
    const DS_READ_B96: u16 = 0xfe;
    if inst.format != Format::Ds || inst.get("gds") != 0 {
        return None;
    }
    let (read, upper) = match inst.op {
        DS_WRITE_B128 => (false, DS_WRITE_B64),
        DS_WRITE_B96 => (false, DS_WRITE_B32),
        DS_READ_B128 => (true, DS_READ_B64),
        DS_READ_B96 => (true, DS_READ_B32),
        _ => return None,
    };
    let offset = inst.get("offset0") | inst.get("offset1") << 8;
    if offset + 8 > 0xffff {
        return None;
    }
    let part = |op: u16, at: u32, register: u32| {
        let mut part = inst.clone();
        part.op = op;
        part.set("op", u32::from(op));
        part.set("offset0", at & 0xff);
        part.set("offset1", at >> 8);
        part.set(if read { "vdst" } else { "data0" }, register);
        part
    };
    let first = inst.get(if read { "vdst" } else { "data0" });
    let low = part(if read { DS_READ_B64 } else { DS_WRITE_B64 }, offset, first);
    let high = part(upper, offset + 8, first + 2);
    let address = inst.get("addr");
    Some(if read && (address == first || address == first + 1) { [high, low] } else { [low, high] })
}

/// The instructions that leave the spread address of guest shader-local byte `source + offset`
/// in `out` (`source` is an operand code). `scratch` is a second spare VGPR, used when there is
/// an offset to add first.
fn spread_address(source: u32, offset: u32, out: u32, scratch: u32) -> Vec<Inst> {
    const ROW_HALF: u32 = !63;
    if offset == 0 {
        return vec![
            vop3(V_AND_B32_E64, out, [source, SRC_LITERAL, 0], 0, 0, 0, 0, Some(ROW_HALF)),
            vop3(V_ADD_NC_U32_E64, out, [256 + out, source, 0], 0, 0, 0, 0, None),
        ];
    }
    vec![
        vop3(V_ADD_NC_U32_E64, out, [source, SRC_LITERAL, 0], 0, 0, 0, 0, Some(offset)),
        vop3(V_AND_B32_E64, scratch, [256 + out, SRC_LITERAL, 0], 0, 0, 0, 0, Some(ROW_HALF)),
        vop3(V_ADD_NC_U32_E64, out, [256 + out, 256 + scratch, 0], 0, 0, 0, 0, None),
    ]
}

/// An access to shader-local memory moved to where `Quirks::spread_local_memory` keeps the
/// guest's bytes, with its address built in the three spare VGPRs from `tmp` on. `Ok(None)` is
/// an instruction that touches no shader-local memory. Wide accesses are taken as aligned to
/// their size, as compilers lay them out, so that their bytes stay in one half row.
fn spread_local_access(inst: &Inst, tmp: u32) -> Result<Option<Vec<Inst>>, String> {
    const DS_NOP: u16 = 0x14;
    const DS_SWIZZLE_B32: u16 = 0x35;
    const DS_BPERMUTE_B32: u16 = 0xb3;
    if inst.format != Format::Ds || inst.get("gds") != 0 || matches!(inst.op, DS_NOP | DS_SWIZZLE_B32 | DS_BPERMUTE_B32) {
        return Ok(None);
    }
    let source = 256 + inst.get("addr");
    let single = |op: u16, address: u32, offset: u32, field: &str, register: u32| {
        let mut part = inst.clone();
        part.op = op;
        part.set("op", u32::from(op));
        part.set("addr", address);
        part.set("offset0", offset);
        part.set("offset1", 0);
        part.set(field, register);
        part
    };
    // Accesses with two addresses, as (single access, unit of the offsets, register step, read).
    let two = match inst.op {
        0x0e => Some((0x0du16, 4, 1, false)),
        0x0f => Some((0x0d, 256, 1, false)),
        0x37 => Some((0x36, 4, 1, true)),
        0x38 => Some((0x36, 256, 1, true)),
        0x4e => Some((0x4d, 8, 2, false)),
        0x4f => Some((0x4d, 512, 2, false)),
        0x77 => Some((0x76, 8, 2, true)),
        0x78 => Some((0x76, 512, 2, true)),
        0x2e | 0x2f | 0x6e | 0x6f => return Err(format!("shader-local access {:#x} cannot be spread", inst.op)),
        _ => None,
    };
    // Accesses whose address is the offset plus the low half of M0 plus four times the thread's
    // place in its wave (the `lds_addtid` probe in `direct.rs` shows that this is what the
    // hardware adds up): the same sum, built in a register, serves a plain access.
    const DS_WRITE_ADDTID_B32: u16 = 0xb0;
    const DS_READ_ADDTID_B32: u16 = 0xb1;
    if matches!(inst.op, DS_WRITE_ADDTID_B32 | DS_READ_ADDTID_B32) {
        const ALL_LANES: u32 = 193;
        const ZERO: u32 = 128;
        const TWO: u32 = 130;
        const M0: u32 = 124;
        let (place, base) = (tmp, tmp + 1);
        let mut out = vec![
            vop3(V_MBCNT_LO_U32_B32, place, [ALL_LANES, ZERO, 0], 0, 0, 0, 0, None),
            vop3(V_MBCNT_HI_U32_B32, place, [ALL_LANES, 256 + place, 0], 0, 0, 0, 0, None),
            vop3(V_LSHLREV_B32_E64, place, [TWO, 256 + place, 0], 0, 0, 0, 0, None),
            vop3(V_AND_B32_E64, base, [M0, SRC_LITERAL, 0], 0, 0, 0, 0, Some(0xffff)),
            vop3(V_ADD_NC_U32_E64, place, [256 + place, 256 + base, 0], 0, 0, 0, 0, None),
        ];
        out.extend(spread_address(256 + place, inst.get("offset0") | inst.get("offset1") << 8, place, base));
        out.push(if inst.op == DS_WRITE_ADDTID_B32 {
            single(0x0d, place, 0, "data0", inst.get("data0"))
        } else {
            single(0x36, place, 0, "vdst", inst.get("vdst"))
        });
        return Ok(Some(out));
    }
    if let Some((op, unit, step, read)) = two {
        // Both addresses first: a read may overwrite the register they come from.
        let mut out = spread_address(source, inst.get("offset0") * unit, tmp, tmp + 2);
        out.extend(spread_address(source, inst.get("offset1") * unit, tmp + 1, tmp + 2));
        if read {
            let first = inst.get("vdst");
            out.push(single(op, tmp, 0, "vdst", first));
            out.push(single(op, tmp + 1, 0, "vdst", first + step));
        } else {
            out.push(single(op, tmp, 0, "data0", inst.get("data0")));
            out.push(single(op, tmp + 1, 0, "data0", inst.get("data1")));
        }
        return Ok(Some(out));
    }
    let mut out = spread_address(source, inst.get("offset0") | inst.get("offset1") << 8, tmp, tmp + 1);
    let mut moved = inst.clone();
    moved.set("addr", tmp);
    moved.set("offset0", 0);
    moved.set("offset1", 0);
    match paired_local_access(&moved) {
        Some(paired) => out.push(paired),
        None => match split_local_access(&moved) {
            Some(parts) => out.extend(parts),
            None => out.push(moved),
        },
    }
    Ok(Some(out))
}

/// A flat access with its address moved between memory windows. A flat address whose high dword
/// is 0x7000_0000 names the wave's scratch on the PS5 and one whose high dword is 0x8000_0000
/// names shader-local memory. The Linux driver puts those windows at 0x1000_0000 and 0x2000_0000
/// (SH_MEM_BASES, which only the kernel can write), and an access through the PS5's hangs the
/// GPU (the `flat_windows` probe in `direct.rs` shows both). The address is rebuilt in the two
/// spare VGPRs from `tmp` on: its high dword less 0x6000_0000 when it is in either PS5 window,
/// which no address of guest memory is, and unchanged otherwise.
fn windowed_flat_access(inst: &Inst, tmp: u32, quirks: Quirks) -> Option<Vec<Inst>> {
    if inst.format != Format::Flat || inst.get("seg") != 0 {
        return None;
    }
    let (low, high) = (256 + inst.get("addr"), 256 + inst.get("addr") + 1);
    let (new_low, new_high) = (tmp, tmp + 1);
    let mut access = inst.clone();
    access.set("addr", new_low);
    let mut out = Vec::new();
    if quirks.spread_local_memory {
        // The low dword of an address in the shader-local window moves as `spread_address`
        // moves it, with the instruction's own offset counted in: a mask of the row bits that
        // is zero for every other address, then the low dword plus its masked self.
        out.push(vop3(V_ASHRREV_I32_E64, new_high, [128 + 31, high, 0], 0, 0, 0, 0, None));
        out.push(vop3(V_AND_B32_E64, new_high, [256 + new_high, SRC_LITERAL, 0], 0, 0, 0, 0, Some(!63)));
        match inst.get("offset") {
            0 => out.push(vop3(V_AND_B32_E64, new_low, [low, 256 + new_high, 0], 0, 0, 0, 0, None)),
            offset => {
                out.push(vop3(V_ADD_NC_U32_E64, new_low, [low, SRC_LITERAL, 0], 0, 0, 0, 0, Some(offset)));
                out.push(vop3(V_AND_B32_E64, new_low, [256 + new_low, 256 + new_high, 0], 0, 0, 0, 0, None));
            }
        }
        out.push(vop3(V_ADD_NC_U32_E64, new_low, [256 + new_low, low, 0], 0, 0, 0, 0, None));
    } else {
        out.push(vop3(V_MOV_B32_E64, new_low, [low, 0, 0], 0, 0, 0, 0, None));
    }
    out.extend([
        // 0 for memory, 1 or 2 for the windows.
        vop3(V_LSHRREV_B32_E64, new_high, [128 + 30, high, 0], 0, 0, 0, 0, None),
        vop3(V_MIN_U32_E64, new_high, [128 + 1, 256 + new_high, 0], 0, 0, 0, 0, None),
        vop3(V_MUL_LO_U32, new_high, [256 + new_high, SRC_LITERAL, 0], 0, 0, 0, 0, Some(0x6000_0000)),
        vop3(V_SUB_NC_U32_E64, new_high, [high, 256 + new_high, 0], 0, 0, 0, 0, None),
        access,
    ]);
    Some(out)
}

/// Lowers one PS5 program (the raw code blob, including any data after s_endpgm).
pub fn lower(code: &[u32]) -> Result<Lowered, String> {
    lower_with_sampler_proof(code, None, false)
}

/// Lowers the audited material mesh pixel shader using its captured sampler resources.
/// Submitting the result requires binding the same checked frame, material and sampler bytes.
pub fn lower_mesh_pixel(code: &[u32], inputs: &MeshSamplerInputs<'_>) -> Result<Lowered, String> {
    let proof = MeshSamplerProof::new(code, inputs)?;
    lower_with_sampler_proof(code, Some(&proof), false)
}

/// Lowers PSFE36 with the matching captured sampler table.
pub(crate) fn lower_fe36(code: &[u32], samplers: &[u8]) -> Result<Lowered, String> {
    let proof = MeshSamplerProof::fe36(code, samplers)?;
    let lowered = lower_with_sampler_proof(code, Some(&proof), false)?;
    verify_with_sampler_proof(code, &lowered, Some(&proof), false)?;
    Ok(lowered)
}

/// Lowers C939 after proving both original sampler descriptors.
pub(crate) fn lower_c939(code: &[u32], samplers: &[u8]) -> Result<Lowered, String> {
    let proof = MeshSamplerProof::c939(samplers)?;
    let lowered = lower_with_sampler_proof(code, Some(&proof), false)?;
    verify_with_sampler_proof(code, &lowered, Some(&proof), false)?;
    Ok(lowered)
}

/// Lowers and checks the authenticated GS9302 retail program, including its
/// three full-DWORD SDWA negations from s12 through s14.
pub(crate) fn lower_gs9302(code: &[u32]) -> Result<Lowered, String> {
    let lowered = lower_with_sampler_proof(code, None, true)?;
    verify_with_sampler_proof(code, &lowered, None, true)?;
    Ok(lowered)
}

/// Lowers any PS5 program for the direct-drive executor. Adjusted samples become plain samples
/// without a sampler proof and scalar-source SDWA negations use the general XOR form, so the
/// result is not audited against a captured sampler table.
pub fn lower_permissive(code: &[u32]) -> Result<Lowered, String> {
    lower_inner(code, None, true, true, Quirks::default())
}

/// `lower_permissive` for a GPU with the given quirks.
pub fn lower_permissive_for(code: &[u32], quirks: Quirks) -> Result<Lowered, String> {
    lower_inner(code, None, true, true, quirks)
}

fn lower_with_sampler_proof(
    code: &[u32],
    proof: Option<&MeshSamplerProof>,
    gs9302: bool,
) -> Result<Lowered, String> {
    lower_inner(code, proof, gs9302, false, Quirks::default())
}

fn lower_inner(
    code: &[u32],
    proof: Option<&MeshSamplerProof>,
    gs9302: bool,
    permissive: bool,
    quirks: Quirks,
) -> Result<Lowered, String> {
    let (insts, complete) = program_insts(code);
    if !complete {
        return Err("no s_endpgm".into());
    }
    let image_sample_adjustments = if permissive {
        insts.iter().filter(|(_, inst)| is_sample_a(inst)).count()
    } else {
        checked_sample_a_sites(&insts, proof)?
    };
    let end = insts.last().map(|(o, i)| o + i.len_dwords()).unwrap();
    let tail = &code[end..];
    let ps5_vgprs = super::regs::vgpr_count(&insts);
    let tmp = ps5_vgprs;

    let mut pieces: Vec<Vec<u32>> = Vec::with_capacity(insts.len());
    let mut mads = 0;
    let mut windowed = 0;
    let mut spread = 0;
    let spreading = permissive && quirks.spread_local_memory;
    for (_, i) in &insts {
        let mut w = Vec::new();
        if let Some(sequence) = if spreading { spread_local_access(i, tmp)? } else { None } {
            spread += 1;
            sequence.iter().for_each(|p| p.encode(&mut w));
            pieces.push(w);
            continue;
        }
        match lower_mad(i, tmp)? {
            Some(pair) => {
                mads += 1;
                pair.iter().for_each(|p| p.encode(&mut w));
            }
            None => match permissive.then(|| windowed_flat_access(i, tmp, quirks)).flatten() {
                Some(sequence) => {
                    windowed += 1;
                    sequence.iter().for_each(|p| p.encode(&mut w));
                }
                None => match normalize_single(i, proof.is_some() || permissive, gs9302)
                    .or_else(|| permissive.then(|| paired_local_access(i)).flatten())
                {
                    Some(single) => single.encode(&mut w),
                    None => match permissive.then(|| split_local_access(i)).flatten() {
                        Some(parts) => parts.iter().for_each(|p| p.encode(&mut w)),
                        None => i.encode(&mut w),
                    },
                },
            },
        }
        pieces.push(w);
    }
    // A split multiply-add takes one spare VGPR, a moved flat address two and a spread
    // shader-local address up to three.
    let spare = if spread > 0 {
        3
    } else if windowed > 0 {
        2
    } else {
        u32::from(mads > 0)
    };
    if tmp + spare > 256 {
        return Err("no spare VGPR".into());
    }
    let l = lay_out(&insts, end, tail, pieces, &TARGET)?;
    super::layout::verify(&insts, end, tail, &l, &TARGET)?;
    Ok(Lowered {
        code: l.code,
        vgprs: ps5_vgprs + spare,
        mads,
        branches: l.branches,
        pc_relocs: l.pc_relocs,
        image_sample_adjustments,
        islands: l.islands,
        // A flat access may reach shader-local memory too, and then moves the same way.
        local_memory_spread: spreading && (spread > 0 || windowed > 0),
    })
}

/// Structural check of a lowering: re-decoding the output gives the input's instructions in
/// order (each mad as its mul + add), every branch and PC-relative address lands on the image of
/// its old target, and the tail data is intact.
pub fn verify(code: &[u32], l: &Lowered) -> Result<(), String> {
    verify_with_sampler_proof(code, l, None, false)
}

/// Checks both the captured mesh sampler proof and the structural lowering.
pub fn verify_mesh_pixel(
    code: &[u32],
    lowered: &Lowered,
    inputs: &MeshSamplerInputs<'_>,
) -> Result<(), String> {
    let proof = MeshSamplerProof::new(code, inputs)?;
    verify_with_sampler_proof(code, lowered, Some(&proof), false)
}

fn verify_with_sampler_proof(
    code: &[u32],
    l: &Lowered,
    proof: Option<&MeshSamplerProof>,
    gs9302: bool,
) -> Result<(), String> {
    let (old, _) = program_insts(code);
    if checked_sample_a_sites(&old, proof)? != l.image_sample_adjustments {
        return Err("image_sample_a normalization count differs".into());
    }
    let (new, _) = decode(&l.code);
    let mut j = 0;
    let mut image = std::collections::HashMap::new();
    let end_old = old.last().map(|(o, i)| o + i.len_dwords()).unwrap();
    for (o, i) in &old {
        while l
            .islands
            .contains(&new.get(j).map(|n| n.0).ok_or("output too short")?)
        {
            if new[j].1.w[0] != 0xBF82_0001 || new[j + 1].1.w[0] >> 16 != 0xBF82 {
                return Err(format!("malformed branch island at {:#x}", new[j].0 * 4));
            }
            j += 2;
        }
        image.insert(*o, new[j].0);
        let expect = match lower_mad(i, 0)? {
            Some(_) => {
                let (a, b) = (&new[j].1, &new[j + 1].1);
                if (a.format, a.op as u32, b.format, b.op as u32)
                    != (Format::Vop3, V_MUL_F32_E64, Format::Vop3, V_ADD_F32_E64)
                {
                    return Err(format!("mad at {:#x} not lowered to mul+add", o * 4));
                }
                j += 2;
                continue;
            }
            None => normalize_single(i, proof.is_some(), gs9302),
        };
        let expect = expect.as_ref().unwrap_or(i);
        let n = &new[j].1;
        let same_shape =
            n.format == expect.format && n.op == expect.op && n.len_dwords() == expect.len_dwords();
        if !same_shape {
            return Err(format!("instruction at {:#x} changed shape", o * 4));
        }
        let mut n_cmp = n.clone();
        if n.format == Format::Sop2 && n.op == S_ADD_U32 {
            n_cmp.literal = expect.literal; // PC-relative literals are checked below
        }
        if !is_branch(i) && &n_cmp != expect {
            return Err(format!("instruction at {:#x} changed", o * 4));
        }
        j += 1;
    }
    let tail_old = &code[end_old..];
    let end_new = new.get(j - 1).map(|(o, i)| o + i.len_dwords()).unwrap();
    let tail_at = (end_new..l.code.len())
        .find(|&k| l.code[k..].starts_with(tail_old) && (k as isize - end_old as isize) % 64 == 0);
    let tail_new = tail_at.ok_or("tail data missing")?;
    let map = |t: usize| {
        if t >= end_old {
            Some(tail_new + t - end_old)
        } else {
            image.get(&t).copied()
        }
    };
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
            let (ao, a) = old[k + 1..]
                .iter()
                .find(|(_, a)| a.format == Format::Sop2 && a.op == S_ADD_U32)
                .unwrap();
            let t_old = ((o + 1) as i64 * 4 + a.literal.unwrap() as i32 as i64) as usize / 4;
            let na = decode(&l.code[image[ao]..]).0.into_iter().next().unwrap().1;
            let t_new =
                ((image[o] + 1) as i64 * 4 + na.literal.unwrap() as i32 as i64) as usize / 4;
            if map(t_old) != Some(t_new) {
                return Err(format!("PC-relative address at {:#x} lands wrong", o * 4));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOVE_SAMPLER_HIGH_PAIR: [u32; 2] = [0xbe8a_04ff, 0x0400_0000];
    // Authored fixture: image_sample_a v[4:7], v[0:1], s[0:7], s[8:11], 2D, dmask 0xf.
    const SAMPLE: [u32; 2] = [SAMPLE_2D_RGBA | 1, 0x0040_0400];
    const END: u32 = 0xbf81_0000;

    /// The lowered program up to its s_endpgm.
    fn permissive(code: &[u32]) -> Vec<u32> {
        let lowered = lower_permissive(code).unwrap().code;
        let end = lowered.iter().position(|&w| w == END).unwrap();
        lowered[..end].to_vec()
    }

    #[test]
    fn pairs_wide_local_accesses() {
        // ds_write_b128 v7, v[1:4] becomes ds_write2_b64 v7, v[1:2], v[3:4] offset1:1.
        assert_eq!(permissive(&[0xdb7c_0000, 0x0000_0107, END]), [0xd938_0100, 0x0003_0107]);
        // ds_read_b128 v[10:13], v7 becomes ds_read2_b64 v[10:13], v7 offset1:1.
        assert_eq!(permissive(&[0xdbfc_0000, 0x0a00_0007, END]), [0xd9dc_0100, 0x0a00_0007]);
    }

    #[test]
    fn splits_wide_local_accesses_without_a_paired_form() {
        // ds_read_b96 v[10:12], v7 offset:4 becomes ds_read_b64 v[10:11] and ds_read_b32 v12.
        assert_eq!(
            permissive(&[0xdbf8_0004, 0x0a00_0007, END]),
            [0xd9d8_0004, 0x0a00_0007, 0xd8d8_000c, 0x0c00_0007]
        );
        // ds_read_b128 v[10:13], v10 offset:4 reads v[12:13] first, as v10 is the address.
        assert_eq!(
            permissive(&[0xdbfc_0004, 0x0a00_000a, END]),
            [0xd9d8_000c, 0x0c00_000a, 0xd9d8_0004, 0x0a00_000a]
        );
    }

    #[test]
    fn moves_flat_addresses_between_windows() {
        // flat_store_dword v[4:5], v3 stores through v[6:7], built from v[4:5].
        assert_eq!(
            permissive(&[0xdc70_0000, 0x007d_0304, END]),
            [
                0xd581_0006, 0x0000_0104, // v_mov_b32 v6, v4
                0xd516_0007, 0x0002_0a9e, // v_lshrrev_b32 v7, 30, v5
                0xd513_0007, 0x0002_0e81, // v_min_u32 v7, 1, v7
                0xd569_0007, 0x0001_ff07, 0x6000_0000, // v_mul_lo_u32 v7, v7, 0x60000000
                0xd526_0007, 0x0002_0f05, // v_sub_nc_u32 v7, v5, v7
                0xdc70_0000, 0x007d_0306, // flat_store_dword v[6:7], v3
            ]
        );
        assert_eq!(lower_permissive(&[0xdc70_0000, 0x007d_0304, END]).unwrap().vgprs, 8);
    }

    #[test]
    fn spreads_local_memory_over_half_rows() {
        let spread = |code: &[u32]| {
            let lowered = lower_permissive_for(code, Quirks { spread_local_memory: true }).unwrap();
            assert!(lowered.local_memory_spread);
            let end = lowered.code.iter().position(|&w| w == END).unwrap();
            (lowered.vgprs, lowered.code[..end].to_vec())
        };
        // ds_read_b32 v5, v5: v_and_b32 v6, v5, 0xffffffc0; v_add_nc_u32 v6, v6, v5; ds_read_b32 v5, v6.
        assert_eq!(spread(&[0xd8d8_0000, 0x0500_0005, END]), (9, vec![0xd51b_0006, 0x0001_ff05, 0xffff_ffc0, 0xd525_0006, 0x0002_0b06, 0xd8d8_0000, 0x0500_0006]));
        // ds_add_rtn_u32 v1, v4, v1 offset:1024: v_add_nc_u32 v5, v4, 0x400; v_and_b32 v6, v5, 0xffffffc0;
        // v_add_nc_u32 v5, v5, v6; ds_add_rtn_u32 v1, v5, v1.
        assert_eq!(spread(&[0xd880_0400, 0x0100_0104, END]), (8, vec![0xd525_0005, 0x0001_ff04, 0x0000_0400, 0xd51b_0006, 0x0001_ff05, 0xffff_ffc0, 0xd525_0005, 0x0002_0d05, 0xd880_0000, 0x0100_0105]));
        // ds_read_b128 v[9:12], v9 offset:1040 ends in ds_read2_b64 v[9:12], v13 offset1:1.
        assert_eq!(spread(&[0xdbfc_0410, 0x0900_0009, END]), (16, vec![0xd525_000d, 0x0001_ff09, 0x0000_0410, 0xd51b_000e, 0x0001_ff0d, 0xffff_ffc0, 0xd525_000d, 0x0002_1d0d, 0xd9dc_0100, 0x0900_000d]));
        // ds_read2_b32 v[10:11], v7 offset0:1 offset1:2 builds both addresses, then reads each.
        assert_eq!(spread(&[0xd8dc_0201, 0x0a00_0007, END]), (15, vec![0xd525_000c, 0x0001_ff07, 0x0000_0004, 0xd51b_000e, 0x0001_ff0c, 0xffff_ffc0, 0xd525_000c, 0x0002_1d0c, 0xd525_000d, 0x0001_ff07, 0x0000_0008, 0xd51b_000e, 0x0001_ff0d, 0xffff_ffc0, 0xd525_000d, 0x0002_1d0d, 0xd8d8_0000, 0x0a00_000c, 0xd8d8_0000, 0x0b00_000d]));
        // flat_store_dword v[4:5], v3: the low dword moves only in the shader-local window.
        assert_eq!(spread(&[0xdc70_0000, 0x007d_0304, END]), (8, vec![0xd518_0007, 0x0002_0a9f, 0xd51b_0007, 0x0001_ff07, 0xffff_ffc0, 0xd51b_0006, 0x0002_0f04, 0xd525_0006, 0x0002_0906, 0xd516_0007, 0x0002_0a9e, 0xd513_0007, 0x0002_0e81, 0xd569_0007, 0x0001_ff07, 0x6000_0000, 0xd526_0007, 0x0002_0f05, 0xdc70_0000, 0x007d_0306]));
        // ds_write_addtid_b32 v3 offset:16 becomes a plain write at offset + M0's low half + four
        // times the thread's place in its wave.
        assert_eq!(spread(&[0xdac0_0010, 0x0000_0300, END]), (7, vec![0xd765_0004, 0x0001_00c1, 0xd766_0004, 0x0002_08c1, 0xd51a_0004, 0x0002_0882, 0xd51b_0005, 0x0001_fe7c, 0x0000_ffff, 0xd525_0004, 0x0002_0b04, 0xd525_0004, 0x0001_ff04, 0x0000_0010, 0xd51b_0005, 0x0001_ff04, 0xffff_ffc0, 0xd525_0004, 0x0002_0b04, 0xd834_0000, 0x0000_0304]));
        // ds_bpermute_b32 v1, v2, v3 touches no memory and stays as it is.
        let lowered = lower_permissive_for(&[0xdacc_0000, 0x0100_0302, END], Quirks { spread_local_memory: true }).unwrap();
        assert_eq!(&lowered.code[..2], &[0xdacc_0000, 0x0100_0302]);
        assert!(!lowered.local_memory_spread);
    }

    #[test]
    fn normalizes_in_place_full_dword_sdwa_negate() {
        // v_mov_b32_sdwa v171, -v171, with full-dword selectors.
        let code = [0x7f56_02f9, 0x0016_06ab, END];
        let mut native = lower(&code).unwrap();
        // v_xor_b32_e32 v171, 0x80000000, v171.
        assert_eq!(&native.code[..3], &[0x3b57_56ff, 0x8000_0000, END]);
        assert_eq!(native.vgprs, 172);
        verify(&code, &native).unwrap();

        native.code[1] = 0;
        assert!(verify(&code, &native).is_err());
    }

    #[test]
    fn normalizes_full_dword_sdwa_negate_with_distinct_source() {
        // v_mov_b32_sdwa v171, -v173, with full-dword selectors.
        let code = [0x7f56_02f9, 0x0016_06ad, END];
        let mut native = lower(&code).unwrap();
        // v_xor_b32_e32 v171, 0x80000000, v173.
        let xor = 0x3b57_5aff;
        assert_eq!(&native.code[..3], &[xor, 0x8000_0000, END]);
        assert_eq!(native.vgprs, 174);
        verify(&code, &native).unwrap();

        for field in [1 << 9, 1 << 17] {
            native.code[0] = xor ^ field;
            assert!(verify(&code, &native).is_err());
        }
    }

    #[test]
    fn leaves_other_sdwa_moves_unchanged() {
        let extensions = [
            0x0006_06ab, // no negation
            0x0015_06ab, // a sub-dword source selector
            0x0036_06ab, // absolute modifier
            0x0056_06ab, // reserved bit
            0x0096_06ab, // scalar source
        ];
        for extension in extensions {
            let code = [0x7f56_02f9, extension, END];
            let native = lower(&code).unwrap();
            assert_eq!(&native.code[..3], &code);
            verify(&code, &native).unwrap();
        }
    }

    #[test]
    fn vcc_lo_sdwa_negate_expands_and_relocates_following_branch_target() {
        // s_branch over v_mov_b32_sdwa v9, -vcc_lo to s_endpgm.
        let code = [0xbf82_0002, 0x7e12_02f9, 0x0096_066a, END];
        let mut native = lower(&code).unwrap();
        assert_eq!(
            &native.code[..5],
            &[0xbf82_0003, 0xd51d_0009, 0x0001_fe6a, 0x8000_0000, END]
        );
        assert_eq!(native.branches, 1);
        assert_eq!(native.vgprs, 10);
        verify(&code, &native).unwrap();

        native.code[3] = 0;
        assert!(verify(&code, &native).is_err());
    }

    #[test]
    fn mesh_scalar_sdwa_negate_reencodes_as_literal_sign_xor() {
        // PS5 v_mov_b32_sdwa v17, -s0, full dword. The expected e64 XOR was
        // assembled independently using LLVM's gfx1036 backend.
        let words = [0x7e22_02f9, 0x0096_0600];
        let inst = super::super::decode_one(&words, 0).unwrap();
        assert!(normalize_single(&inst, false, false).is_none());
        let mut encoded = Vec::new();
        normalize_single(&inst, true, false)
            .unwrap()
            .encode(&mut encoded);

        assert_eq!(encoded, [0xd51d_0011, 0x0001_fe00, 0x8000_0000]);
    }

    #[test]
    fn normalizes_only_the_opcode_of_a_proven_adjusted_sample() {
        let code = [MOVE_SAMPLER_HIGH_PAIR.as_slice(), &SAMPLE, &[END]].concat();
        let decoded = super::super::decode_one(&code, 2).unwrap();
        assert_eq!(decoded.name(), "image_sample_a");
        let mut native = lower(&code).unwrap();
        assert_eq!(native.image_sample_adjustments, 1);
        assert_eq!(&native.code[2..4], &[SAMPLE_2D_RGBA, SAMPLE[1]]);
        verify(&code, &native).unwrap();
        native.code[2] |= 1;
        assert!(verify(&code, &native).is_err());
    }

    #[test]
    fn proves_red_sampling_with_scalar_loads_and_a_forward_tail_branch() {
        // s_load_dwordx16 s[4:19], s[0:1], 0x18 overwrites s11. The
        // following move re-establishes the zero sampler word before use.
        let scalar_load = [0xf410_0100, 0xfa00_0018, 0xbf8c_c07f];
        let red_sample = [SAMPLE_2D_RED | 1, SAMPLE[1]];
        let tail = [0xbf82_0001, 0xbf80_0000, END];
        let code = [
            &scalar_load[..],
            &MOVE_SAMPLER_HIGH_PAIR,
            &red_sample,
            &tail,
        ]
        .concat();
        let native = lower(&code).unwrap();
        assert_eq!(&native.code[5..7], &[SAMPLE_2D_RED, SAMPLE[1]]);
        verify(&code, &native).unwrap();

        let code = [
            &MOVE_SAMPLER_HIGH_PAIR[..],
            &scalar_load,
            &red_sample,
            &tail,
        ]
        .concat();
        assert!(lower(&code).err().unwrap().contains("proven zero"));
    }

    #[test]
    fn rejects_unproven_sampler_word_through_scalar_load_or_branch() {
        let uninitialized = [SAMPLE.as_slice(), &[END]].concat();
        assert!(lower(&uninitialized).err().unwrap().contains("proven zero"));

        // s_load_dwordx4 s[8:11], s[0:1], 0 overwrites the proven s11.
        let overwritten = [
            MOVE_SAMPLER_HIGH_PAIR.as_slice(),
            &[0xf408_0200, 0xfa00_0000],
            &SAMPLE,
            &[END],
        ]
        .concat();
        assert!(lower(&overwritten).err().unwrap().contains("proven zero"));

        let branching = [
            MOVE_SAMPLER_HIGH_PAIR.as_slice(),
            &SAMPLE,
            &[0xbe8b_0381, 0xbf84_fffc, END], // s11 = 1, then branch back to the sample.
        ]
        .concat();
        assert!(lower(&branching).err().unwrap().contains("proven zero"));
    }

    #[test]
    fn proves_computed_alpha_sample_through_both_branch_paths() {
        // s_lshl_b32 s11, 0, s0 is deliberately unknown. Both control paths
        // next establish zero via distinct scalar operations.
        let mut code = [
            &[
                0x8f0b_0080,
                0xbf84_0002,
                0x870b_8080,
                0xbf82_0001,
                0x8f0b_8180,
            ][..],
            &[SAMPLE_2D | (8 << 8) | 1, SAMPLE[1]],
            &[END],
        ]
        .concat();
        let lowered = lower(&code).unwrap();
        assert_eq!(lowered.code[5], SAMPLE_2D | (8 << 8));
        verify(&code, &lowered).unwrap();

        // One path now produces a different sampler word.
        code[4] = 0x8f0b_8181;
        assert!(lower(&code).err().unwrap().contains("proven zero"));
    }

    #[test]
    fn sampler_constant_cannot_override_a_pending_scalar_load() {
        // s_buffer_load_dwordx4 s[8:11], s[0:3], 0
        let load = [0xf428_0200, 0xfa00_0000];
        let mut code = [
            &load[..],
            &[0xbf8c_c07f], // s_waitcnt lgkmcnt(0)
            &MOVE_SAMPLER_HIGH_PAIR,
            &SAMPLE,
            &[END],
        ]
        .concat();
        let lowered = lower(&code).unwrap();
        verify(&code, &lowered).unwrap();
        code[2] = 0xbf8c_3f70; // Only vmcnt is drained.
        assert!(lower(&code).err().unwrap().contains("proven zero"));
    }

    #[test]
    #[ignore = "requires the existing private 4937508ca7e6a749 shader and mesh sampler capture"]
    fn captured_mesh_requires_checked_sampler_resources() {
        use std::{ffi::OsStr, fs, path::PathBuf};

        let root = PathBuf::from(std::env::var_os("AMD_DIRECT_MESH_CAPTURE_DIR").unwrap());
        let mut verified = 0;
        for entry in fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if !path
                .file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|name| name.starts_with("draw-0"))
                || !path.join("point-frame.bin").is_file()
            {
                continue;
            }
            let raw = fs::read(path.join("PS_4937508ca7e6a749.bin")).unwrap();
            let words: Vec<_> = raw
                .chunks_exact(4)
                .map(|raw| u32::from_le_bytes(raw.try_into().unwrap()))
                .collect();
            let frame = fs::read(path.join("point-frame.bin")).unwrap();
            let mut materials = fs::read(path.join("point-material-before.storage.bin")).unwrap();
            let mut sampler_table =
                fs::read(path.join("point-global-samplers-before.storage.bin")).unwrap();
            let inputs = MeshSamplerInputs {
                frame: &frame,
                materials: &materials,
                sampler_table: &sampler_table,
            };
            let lowered = lower_mesh_pixel(&words, &inputs).unwrap();
            assert_eq!(lowered.image_sample_adjustments, 4);
            verify_mesh_pixel(&words, &lowered, &inputs).unwrap();
            assert!(lower(&words).err().unwrap().contains("0x318"));

            materials[0x58] = 9;
            let invalid_material = MeshSamplerInputs {
                frame: &frame,
                materials: &materials,
                sampler_table: &sampler_table,
            };
            assert!(
                lower_mesh_pixel(&words, &invalid_material)
                    .err()
                    .unwrap()
                    .contains("slot 11")
            );
            materials[0x58] = 11;
            sampler_table[11 * 16 + 15] = 0x40;
            let invalid_sampler = MeshSamplerInputs {
                frame: &frame,
                materials: &materials,
                sampler_table: &sampler_table,
            };
            assert!(
                lower_mesh_pixel(&words, &invalid_sampler)
                    .err()
                    .unwrap()
                    .contains("verified descriptor")
            );
            verified += 1;
        }
        assert_eq!(verified, 3);
    }
}

/// Lowers the whole corpus, verifies each result, and writes out/rdna2/<hash>.bin plus
/// out/rdna2/split/<hash>.hex (marker-separated, for LLVM's gfx1036 decoder).
pub fn lower_all() -> Result<(), String> {
    std::fs::create_dir_all("out/rdna2/split").map_err(|e| e.to_string())?;
    let (mut ok, mut mads, mut progs_mad, mut br, mut rel, mut isl, mut progs_rel, mut progs_isl) =
        (0, 0, 0, 0, 0, 0, 0, 0);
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
        progs_rel += (l.pc_relocs > 0) as usize;
        progs_isl += !l.islands.is_empty() as usize;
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
        std::fs::write(format!("out/rdna2/split/{h}.hex"), line.trim_end())
            .map_err(|e| e.to_string())?;
    }
    println!(
        "lowered and verified {ok} programs: {mads} multiply-adds split in {progs_mad} programs, {br} branches and {rel} PC-relative addresses re-targeted, {isl} branch islands"
    );
    println!(
        "programs: {} unchanged apart from layout, {progs_mad} with multiply-adds, {progs_rel} with a constant table, {progs_isl} with branch islands",
        ok - progs_mad
    );
    for e in errs.iter().take(10) {
        println!("  {e}");
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!("{} programs failed", errs.len()))
    }
}
