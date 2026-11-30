//! RDNA 4 lowering: DPP16/DPP8 forms of VOP1/VOP2 (target dwords).
//!
//! GFX12 keeps data-parallel primitives in the form the PS5 has them (LLVM: VOP_DPPe and
//! VOP_DPP8e are shared by every generation; Mesa: emit_dpp16_instruction / emit_dpp8_instruction
//! have no generation switch):
//! - the marker in src0 is still 0xFA for DPP16 and 0xE9 / 0xEA (fetch-inactive) for DPP8;
//! - the control dword is laid out the same: src0 in bits 7:0, dpp_ctrl 16:8, fi 18,
//!   bound_ctrl 19, src0 neg/abs 20/21, src1 neg/abs 22/23, bank_mask 27:24, row_mask 31:28
//!   (DPP8: src0 and eight 3-bit lane selectors);
//! - dpp_ctrl values mean the same (one DppCtrl enum in LLVM for all generations): quad_perm
//!   0x00-0xFF, row_shl/shr/ror 0x101-0x12F, row_mirror 0x140, row_half_mirror 0x141,
//!   row_share 0x150-0x15F and row_xmask 0x160-0x16F, the last two new in GFX10.
//! So only the opcode number changes.
//!
//! The exception is a 16-bit opcode (the corpus has v_add_f16): its e32 DPP form follows the
//! GFX11+ register-halves rule like the plain e32 form, also for the source register in the
//! control dword (Mesa: `dpp.opsel[0] && !instr->isVOP3() ? 128 : 0`), so only v0-v127 can be
//! named there. With all registers below v128 the encoding still means "low halves", which is
//! what the PS5 instruction does (it writes bits 15:0 of the lanes it writes and keeps bits
//! 31:16, measured on RDNA 2). Otherwise the instruction takes the VOP3 DPP form GFX11 added: a
//! VOP3 instruction with 0xFA as src0, followed by the control dword; the source modifiers move
//! from the control dword to the VOP3 abs/neg fields.

use super::{is_16bit, op12, valu_sdst, Cx, Todo};
use crate::isa::{Ext, Format, Inst, SRC_DPP16};

/// dpp_ctrl values that exist on GFX10 and later.
fn ctrl_valid(c: u32) -> bool {
    matches!(c, 0x000..=0x0FF | 0x101..=0x10F | 0x111..=0x11F | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x16F)
}

pub fn lower(i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    let (x, dpp16) = match i.ext {
        Ext::Dpp16(x) => (x, true),
        Ext::Dpp8(x) => (x, false),
        _ => return Err("DPP: not a DPP instruction"),
    };
    if !matches!(i.format, Format::Vop1 | Format::Vop2) {
        return Err("DPP: not VOP1/VOP2");
    }
    let name = i.name();
    if valu_sdst(name) {
        return Err("DPP: scalar destination");
    }
    if name.contains("64") {
        // GFX10 has no DPP form of 64-bit operations; GFX12 has one with its own restrictions.
        return Err("DPP: 64-bit opcode");
    }
    let op = op12(i.format, i.op).ok_or("DPP: no GFX12 opcode")? as u32;
    if dpp16 && !ctrl_valid(i.ext_get("dpp_ctrl")) {
        return Err("DPP: control value outside the GFX10+ set");
    }
    let vop2 = i.format == Format::Vop2;
    let (vdst, vsrc1, src0) = (i.get("vdst"), if vop2 { i.get("vsrc1") } else { 0 }, x & 0xFF);
    if !is_16bit(name) || vdst.max(vsrc1).max(src0) < 128 {
        let mut o = i.clone();
        o.set("op", op);
        return Ok(vec![o.w[0], x]);
    }
    // VOP3 DPP: [vdst, abs, op_sel 0, clamp 0, op] [src0 = marker, src1, src2 0, omod 0, neg] [control].
    let marker = i.get("src0"); // 0xFA, or 0xE9 / 0xEA for DPP8
    let e64 = op + if vop2 { 0x100 } else { 0x180 };
    let (mut abs, mut neg, mut ctl) = (0, 0, x);
    if dpp16 {
        debug_assert_eq!(marker, SRC_DPP16);
        abs = i.ext_get("src0_abs") | i.ext_get("src1_abs") << 1;
        neg = i.ext_get("src0_neg") | i.ext_get("src1_neg") << 1;
        ctl &= !(0xF << 20); // bits 23:20 are ignored in this form; the modifiers live in the VOP3 dwords
    }
    let w0 = 0b110101 << 26 | e64 << 16 | abs << 8 | vdst;
    let w1 = neg << 29 | if vop2 { (256 + vsrc1) << 9 } else { 0 } | marker;
    Ok(vec![w0, w1, ctl])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::decode_one;

    /// PS5 dwords -> the gfx1200 dwords llvm-mc gives for the same assembly text.
    fn check(ps5: &[u32], want: &[u32]) {
        let i = decode_one(ps5, 0).unwrap();
        assert_eq!(lower(&i, &Cx { tmp: 0 }).unwrap(), want, "{}", i.name());
    }

    #[test]
    fn same_form_new_opcode() {
        // v_or_b32_dpp v1, v2, v3 row_shr:8 row_mask:0xf bank_mask:0xf
        check(&[0x380206FA, 0xFF011802], &[0x380206FA, 0xFF011802]);
        // v_add_f16_dpp v1, v2, v3 row_shr:8 row_mask:0xf bank_mask:0xf: low halves on GFX12
        check(&[0x640206FA, 0xFF011802], &[0x640206FA, 0xFF011802]);
        // v_add_f16_dpp v100, v2, v3 dpp8:[7,6,5,4,3,2,1,0]
        check(&[0x64C806E9, 0x05397702], &[0x64C806E9, 0x05397702]);
    }

    #[test]
    fn sixteen_bit_above_v127_takes_the_vop3_form() {
        // v_add_f16_dpp v200, -v2, |v3| quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1
        check(&[0x659006FA, 0xFF9CB102], &[0xD53202C8, 0x200206FA, 0xFF0CB102]);
        // v_rcp_f16_dpp v200, v130 quad_perm:[1,0,3,2] row_mask:0x3 bank_mask:0xf
        check(&[0x7F90A8FA, 0x3F00B182], &[0xD5D400C8, 0x000000FA, 0x3F00B182]);
        // v_add_f16_dpp v200, v2, v3 dpp8:[7,6,5,4,3,2,1,0] fi:1
        check(&[0x659006EA, 0x05397702], &[0xD53200C8, 0x000206EA, 0x05397702]);
        // v_max_f16_dpp v200, v2, v3 row_shr:8 row_mask:0xf bank_mask:0xf -> v_max_num_f16_e64_dpp
        check(&[0x739006FA, 0xFF011802], &[0xD53100C8, 0x000206FA, 0xFF011802]);
    }
}
