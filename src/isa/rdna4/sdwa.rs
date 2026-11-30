//! RDNA 4 lowering: SDWA forms of VOP1/VOP2/VOPC (RDNA 4 has no SDWA). Returns plain ALU
//! instructions in SOURCE (GFX10) numbering; mod.rs re-encodes them.
//!
//! An SDWA instruction is its base operation with three additions, each of which has a plain
//! equivalent:
//! - operands: the 8-bit source fields plus the s0/s1 flags address the scalar-register and
//!   constant space as well as VGPRs, and carry neg/abs; the result can carry clamp and omod.
//!   The VOP3 (e64) form of the same operation has all of that: VOP2 opcode n is VOP3 0x100 + n,
//!   VOP1 n is 0x180 + n, VOPC n is n. Operands that are implicit in the short form are explicit
//!   in VOP3: the mask of v_cndmask_b32 (VCC) is src2, the carry of v_add_co_ci_u32 is the VOP3b
//!   sdst and src2 (both VCC), a compare writes vdst = VCC or the SDWA sdst, v_cmpx writes EXEC.
//! - source selectors: a byte or word of the source, zero- or sign-extended. v_bfe_u32/v_bfe_i32
//!   extract it into a spare VGPR first.
//! - destination selector with UNUSED_PRESERVE: only a byte or word of the destination is
//!   written. The result goes to a spare VGPR and v_bfi_b32 inserts it.
//!
//! `sdwa-hw` (src/sdwa_hw.rs) runs every SDWA instruction shape of the corpus next to its lowering
//! on RDNA 2, where both are valid code, and compares all outputs bit for bit. What it settled:
//! - v_mov_b32 with neg/abs is a sign-bit operation on any bit pattern: neg flips bit 31, abs
//!   clears it, both set it. VOP3 has no modifiers on an integer move, so this becomes
//!   v_xor_b32 / v_and_b32 / v_or_b32 with a literal. v_cndmask_b32 takes the modifiers in VOP3
//!   with the same result.
//! - A source selector applies to a scalar register as it does to a VGPR. It applies to an
//!   inline constant as the operation sees it: a float constant in a 16-bit operation is the
//!   16-bit value (1.0 is 0x3C00), which a 32-bit extraction cannot reproduce, so that
//!   combination is refused.
//! - With a DWORD destination selector the whole register is written; a 16-bit result arrives
//!   zero-extended. A plain 16-bit VOP3 instruction instead leaves the upper half of its
//!   destination alone on RDNA 2. So 16-bit operations always compute into a spare VGPR and a
//!   32-bit instruction builds the destination from its low 16 bits; that is right whatever the
//!   target does with the other half.
//! - With a sub-dword destination the field receives the low bits of the 32-bit result (the
//!   carry of v_add_co_ci_u32 is still the 32-bit carry).
//!
//! Spare VGPRs: tmp+0 / tmp+1 hold the extracted src0 / src1, tmp+2 the result before insertion.
//! Every source is read before the destination is written, so the destination may alias them.
//!
//! Every shape of the corpus has been compared with hardware. So has one shape per opcode and
//! operand kind with each other selector, sign extension, neg/abs, clamp and output multiplier
//! this file accepts, one at a time and in random combinations (`sdwa-hw --synthetic`). What
//! that run cannot reach (other opcodes' implicit operands, unused-bit modes the corpus lacks,
//! modifiers that VOP3 does not have) is not lowered (`Err`).

use super::{Cx, Todo};
use crate::isa::{Ext, Format, Inst, SRC_LITERAL};

const VCC: u32 = 106;
const EXEC: u32 = 126;
const V_BFE_U32: u32 = 0x148;
const V_BFE_I32: u32 = 0x149;
const V_BFI_B32: u32 = 0x14A;
const V_LSHLREV_B32: u32 = 0x100 + 0x1A;
const V_AND_B32: u32 = 0x100 + 0x1B;
const V_OR_B32: u32 = 0x100 + 0x1C;
const V_XOR_B32: u32 = 0x100 + 0x1D;
const V_MOV_B32: u32 = 0x180 + 0x01;
const SEL_DWORD: u32 = 6;
const UNUSED_PAD: u32 = 0;
const UNUSED_PRESERVE: u32 = 2;

/// A VOP3a instruction. `abs`/`neg` are per-source bit masks (bit 0 = src0).
struct V3 {
    op: u32,
    vdst: u32,
    src: [u32; 3],
    abs: u32,
    neg: u32,
    clamp: u32,
    omod: u32,
    literal: Option<u32>,
}

impl V3 {
    fn new(op: u32, vdst: u32, src: [u32; 3]) -> V3 {
        V3 { op, vdst, src, abs: 0, neg: 0, clamp: 0, omod: 0, literal: None }
    }

    fn inst(&self) -> Inst {
        let mut i = Inst { format: Format::Vop3, op: self.op as u16, w: [0b110101 << 26, 0], ext: Ext::None, literal: None, nsa: vec![] };
        i.set("op", self.op);
        i.set("vdst", self.vdst);
        i.set("abs", self.abs);
        i.set("clamp", self.clamp);
        i.set("src0", self.src[0]);
        i.set("src1", self.src[1]);
        i.set("src2", self.src[2]);
        i.set("omod", self.omod);
        i.set("neg", self.neg);
        if self.src.contains(&SRC_LITERAL) {
            i.literal = self.literal;
        }
        i
    }

    /// The VOP3b form: bits 8-14 hold an SGPR destination instead of abs/op_sel.
    fn inst_b(&self, sdst: u32) -> Inst {
        let mut i = self.inst();
        i.w[0] = i.w[0] & !(0x7F << 8) | sdst << 8;
        i
    }
}

/// An inline integer constant 0..=64 as a source operand.
fn imm(n: u32) -> u32 {
    debug_assert!(n <= 64);
    128 + n
}

fn vgpr(n: u32) -> u32 {
    256 + n
}

/// (first bit, width) of a sub-dword selector: BYTE_0..BYTE_3, WORD_0, WORD_1.
fn field(sel: u32) -> (u32, u32) {
    match sel {
        0..=3 => (8 * sel, 8),
        4 => (0, 16),
        _ => (16, 16),
    }
}

/// The type an opcode name ends in (`f32` of v_add_f32, of v_cvt_i32_f32).
fn last_type(name: &str) -> &str {
    name.rsplit('_').next().unwrap_or("")
}

/// The result type: for conversions the first type in the name, otherwise the last.
fn result_type(name: &str) -> &str {
    if name.starts_with("v_cvt_") {
        let is_type = |t: &&str| t.len() >= 2 && matches!(t.as_bytes()[0], b'f' | b'i' | b'u') && t[1..].bytes().all(|c| c.is_ascii_digit());
        name.split('_').skip(2).find(is_type).unwrap_or("")
    } else {
        last_type(name)
    }
}

/// Operations whose result is 16 bits wide.
fn narrow_result(name: &str) -> bool {
    result_type(name).ends_with("16")
}

/// Whether source `k` is a floating-point operand, the only kind VOP3 gives neg/abs (the mask
/// operand of v_cmp_class and the exponent of v_ldexp are integers). v_cndmask_b32 takes the
/// modifiers on both values in VOP3 as well.
fn takes_modifiers(name: &str, k: usize) -> bool {
    if name == "v_cndmask_b32" {
        return true;
    }
    last_type(name).starts_with('f') && (k == 0 || !(name.contains("class") || name.contains("ldexp")))
}

/// VOP1/VOP2 opcodes this lowering covers: one 32- or 16-bit result register computed from the
/// encoded sources (plus VCC for the two special cases). Excludes everything with other implicit
/// operands (v_mac/v_fmac read the destination, v_readfirstlane writes an SGPR, the *mk/*ak forms
/// carry a literal, ...), 64-bit operations, and the packing conversions, whose 32-bit result has
/// a 16-bit type name.
fn plain(name: &str) -> bool {
    const PREFIXES: [&str; 33] = [
        "v_add_f", "v_sub_f", "v_subrev_f", "v_mul_f", "v_min_f", "v_max_f", "v_min_i32", "v_max_i32", "v_min_u32", "v_max_u32", "v_mul_i32_i24",
        "v_mul_u32_u24", "v_lshrrev_b32", "v_ashrrev_i32", "v_lshlrev_b32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_xnor_b32", "v_add_nc_u32",
        "v_sub_nc_u32", "v_subrev_nc_u32", "v_cvt_", "v_trunc_f", "v_ceil_f", "v_rndne_f", "v_floor_f", "v_fract_f", "v_exp_f", "v_log_f",
        "v_rcp_f", "v_rsq_f", "v_sqrt_f",
    ];
    if name.contains("_pk") || name.contains("64") {
        return false;
    }
    PREFIXES.iter().any(|p| name.starts_with(p))
        || matches!(name, "v_not_b32" | "v_sin_f32" | "v_cos_f32" | "v_sin_f16" | "v_cos_f16" | "v_cndmask_b32" | "v_add_co_ci_u32")
}

/// GFX12 opcodes of the operations the corpus has only in SDWA form (the generated table in
/// ops_gfx12.rs is built from the plain forms), as LLVM encodes their e32 forms for gfx1013 and
/// gfx1200. The VOP3 numbers follow from these as for every other VOP2/VOPC opcode.
pub fn op12(f: Format, op: u16) -> Option<u16> {
    Some(match (f, op) {
        (Format::Vopc, 0x09) => 0x19, // v_cmp_nge_f32
        (Format::Vopc, 0x0C) => 0x1C, // v_cmp_nle_f32
        (Format::Vopc, 0x88) => 0x7E, // v_cmp_class_f32
        (Format::Vopc, 0x96) => 0xC6, // v_cmpx_ge_i32
        (Format::Vopc, 0x98) => 0xFE, // v_cmpx_class_f32
        (Format::Vopc, 0x99) => 0xB1, // v_cmpx_lt_i16
        (Format::Vopc, 0xCC) => 0x04, // v_cmp_gt_f16
        (Format::Vopc, 0xEC) => 0x0C, // v_cmp_nle_f16
        (Format::Vopc, 0xEE) => 0x0E, // v_cmp_nlt_f16
        (Format::Vopc, 0xFD) => 0x8D, // v_cmpx_neq_f16
        (Format::Vop2, 0x3A) => 0x30, // v_min_f16 -> v_min_num_f16
        _ => return None,
    })
}

pub fn lower(i: &Inst, cx: &Cx) -> Result<Vec<Inst>, Todo> {
    if !matches!(i.ext, Ext::Sdwa(_)) {
        return Err("not SDWA");
    }
    let name = i.name();
    let x = |f: &str| i.ext_get(f);
    let nsrc = if i.format == Format::Vop1 { 1 } else { 2 };
    let mut out = Vec::new();
    // Spare VGPR k, if the register file has room for it.
    let spare = |k: u32| if cx.tmp + k < 256 { Ok(cx.tmp + k) } else { Err("no spare VGPR") };

    // Sources: scalar/constant space or VGPR, a sub-dword field extracted into a spare VGPR.
    let mut src = [0u32; 3];
    let (mut neg, mut abs) = (0, 0);
    let mut extracted = [false; 2];
    for k in 0..nsrc {
        let (reg, scalar, sel, sext, n, a) = if k == 0 {
            (x("src0"), x("s0"), x("src0_sel"), x("src0_sext"), x("src0_neg"), x("src0_abs"))
        } else {
            (i.get("vsrc1"), x("s1"), x("src1_sel"), x("src1_sext"), x("src1_neg"), x("src1_abs"))
        };
        let mut code = if scalar == 1 { reg } else { vgpr(reg) };
        if sel > SEL_DWORD {
            return Err("SDWA source selector 7");
        }
        if sel == SEL_DWORD && sext == 1 {
            return Err("SDWA sign extension of a DWORD source");
        }
        // An inline float constant has the format of the operand it stands for: in a 16-bit
        // operation it is the 16-bit value, and a selector takes its field from that. The
        // extraction below is a 32-bit instruction and would see the 32-bit value.
        if sel != SEL_DWORD && scalar == 1 && (240..=248).contains(&reg) && last_type(name).ends_with("16") {
            return Err("SDWA sub-dword selector on a float constant of a 16-bit operation");
        }
        if sel != SEL_DWORD {
            let (first, width) = field(sel);
            let t = spare(k as u32)?;
            out.push(V3::new(if sext == 1 { V_BFE_I32 } else { V_BFE_U32 }, t, [code, imm(first), imm(width)]).inst());
            code = vgpr(t);
            extracted[k] = true;
        }
        if (n | a) != 0 && name != "v_mov_b32" && !takes_modifiers(name, k) {
            return Err("SDWA neg/abs on an integer operand");
        }
        src[k] = code;
        neg |= n << k;
        abs |= a << k;
    }

    if i.format == Format::Vopc {
        let cmpx = name.starts_with("v_cmpx_");
        if !name.starts_with("v_cmp") {
            return Err("SDWA VOPC opcode that is not a compare");
        }
        let vdst = match (cmpx, x("sd")) {
            (true, 0) => EXEC,
            (true, _) => return Err("SDWA v_cmpx with an SGPR destination"),
            (false, 0) => VCC,
            // m0 and null swap numbers on the target; the re-encoder renames by opcode name,
            // which the name table may lack for this e64 form.
            (false, _) if matches!(x("sdst"), 124 | 125) => return Err("SDWA compare into m0/null"),
            (false, _) => x("sdst"),
        };
        out.push(V3 { abs, neg, ..V3::new(i.op as u32, vdst, src) }.inst());
        return Ok(out);
    }

    let vdst = i.get("vdst");
    let (dsel, unused, clamp, omod) = (x("dst_sel"), x("dst_unused"), x("clamp"), x("omod"));
    if dsel > SEL_DWORD {
        return Err("SDWA destination selector 7");
    }
    if dsel == SEL_DWORD && unused != UNUSED_PAD {
        return Err("SDWA DWORD destination with UNUSED_SEXT/PRESERVE");
    }
    if dsel != SEL_DWORD && unused != UNUSED_PRESERVE {
        return Err("SDWA sub-dword destination with UNUSED_PAD/SEXT");
    }
    // What the destination field receives: `value` is a source operand code.
    let value;
    if name == "v_mov_b32" {
        if clamp != 0 || omod != 0 {
            return Err("SDWA v_mov_b32 with clamp/omod");
        }
        if (neg | abs) != 0 {
            if extracted[0] || dsel != SEL_DWORD {
                return Err("SDWA v_mov_b32 with neg/abs and a sub-dword selector");
            }
            let (op, lit) = match (neg, abs) {
                (1, 0) => (V_XOR_B32, 0x8000_0000),
                (0, 1) => (V_AND_B32, 0x7FFF_FFFF),
                _ => (V_OR_B32, 0x8000_0000),
            };
            out.push(V3 { literal: Some(lit), ..V3::new(op, vdst, [src[0], SRC_LITERAL, 0]) }.inst());
            return Ok(out);
        }
        if dsel == SEL_DWORD {
            if extracted[0] {
                // The extraction is the whole instruction: do it straight into the destination.
                let mut e = out.pop().unwrap();
                e.set("vdst", vdst);
                out.push(e);
            } else {
                out.push(V3::new(V_MOV_B32, vdst, [src[0], 0, 0]).inst());
            }
            return Ok(out);
        }
        value = src[0];
    } else {
        if !plain(name) {
            return Err("SDWA opcode outside the verified set");
        }
        let float_result = result_type(name).starts_with('f');
        if (clamp != 0 || omod != 0) && !float_result {
            return Err("SDWA clamp/omod on an integer result");
        }
        let op = i.op as u32 + if i.format == Format::Vop1 { 0x180 } else { 0x100 };
        let direct = dsel == SEL_DWORD && !narrow_result(name);
        let to = if direct { vdst } else { spare(2)? };
        let mut v = V3 { abs, neg, clamp, omod, ..V3::new(op, to, src) };
        match name {
            "v_cndmask_b32" => {
                v.src[2] = VCC;
                out.push(v.inst());
            }
            "v_add_co_ci_u32" => {
                v.src[2] = VCC;
                out.push(v.inst_b(VCC));
            }
            _ => out.push(v.inst()),
        }
        if direct {
            return Ok(out);
        }
        if dsel == SEL_DWORD {
            // A 16-bit result, zero-extended into the whole register.
            out.push(V3::new(V_BFE_U32, vdst, [vgpr(to), imm(0), imm(16)]).inst());
            return Ok(out);
        }
        value = vgpr(to);
    }

    // UNUSED_PRESERVE: the low bits of `value` replace one field of the destination.
    let (first, width) = field(dsel);
    let mask = ((1u64 << width) - 1) as u32;
    let mut at = value;
    if first != 0 {
        let result = spare(2)?;
        out.push(V3::new(V_LSHLREV_B32, result, [imm(first), value, 0]).inst());
        at = vgpr(result);
    }
    out.push(V3 { literal: Some(mask << first), ..V3::new(V_BFI_B32, vdst, [SRC_LITERAL, at, vgpr(vdst)]) }.inst());
    Ok(out)
}
