//! RDNA 4 lowering: 16-bit operations in the e32 encodings of VOP1/VOP2/VOPC. Returns plain ALU
//! instructions in SOURCE (GFX10) numbering; mod.rs re-encodes them.
//!
//! From GFX11 on, the e32 encodings of 16-bit operations address register halves: bit 7 of a
//! VGPR field selects the high half, so v128-v255 cannot be named and a PS5 "v130" would read as
//! "v2.h" (LLVM: VGPR_16_Lo128 operands; Mesa: `opsel[..] ? 128 : 0` in the VOP1/VOP2/VOPC
//! emitters). The VOP3 (e64) encoding of the same opcode keeps 8-bit register numbers and picks
//! halves with op_sel instead; op_sel 0 is the low half of every 16-bit source and of a 16-bit
//! destination. So each instruction becomes its e64 form with op_sel 0 and no modifiers.
//!
//! What the PS5 instruction does, measured on RDNA 2 (`amd-direct half16-probe`, every shape
//! in the corpus, 1,024 threads, with and without IEEE_MODE / DX10_CLAMP):
//! - a 16-bit source is bits 15:0 of a VGPR, an SGPR or a literal; bits 31:16 are ignored;
//! - a 16-bit result goes to bits 15:0 of the destination and bits 31:16 keep their old value
//!   (v_cvt_f16_f32, v_add/sub/mul/max_f16, v_rcp/rsq/sqrt/sin/cos/exp_f16);
//! - v_cvt_f32_f16 writes all 32 bits; compares write VCC, v_cmpx writes EXEC only;
//! - the e64 form with op_sel 0 gives the same 32 destination bits and the same VCC and EXEC
//!   as the e32 form on all threads, also with part of the wave inactive (an inactive thread
//!   keeps its register, reads as 0 in a compare's VCC and stays out of EXEC);
//! - the destination field of v_cmpx in e64 form is ignored (EXEC is written whatever it
//!   holds), so the hardware run does not check that field; it is set as LLVM encodes it.
//! GFX12 treats the destination of the e64 form the same way: op_sel[3] names the half that is
//! written and the other half is not touched. LLVM models the halves as separate registers
//! (VOP3a_t16: "16-bit select fields which can be interpreted as OpSel or hi/lo suffix",
//! VGPR_16 with lo16/hi16 subregisters) and Mesa depends on it when it moves a value into one
//! half of a register whose other half is live (emit_v_mov_b16, which uses v_add_f16 in e64
//! form with opsel[3] for float constants). The PS5 and the target agreeing on that, no
//! scratch register or explicit merge is needed.
//!
//! The hardware run proves the e64 encoding equivalent on GFX10 only. There the e64 forms of
//! VOP1/VOP2 opcodes take no op_sel at all (setting op_sel[3] on v_add_f16_e64 changes
//! nothing on RDNA 2), so that op_sel 0 means "low halves" on GFX12 rests on the references.

use super::{Cx, Todo};
use crate::isa::{Ext, Format, Inst, SRC_LITERAL};

const VCC: u32 = 106;
const EXEC: u32 = 126;

/// The opcodes whose e32 -> e64 equivalence was run on hardware.
fn probed(name: &str) -> bool {
    matches!(
        name,
        "v_cvt_f32_f16" | "v_cvt_f16_f32" | "v_add_f16" | "v_sub_f16" | "v_mul_f16" | "v_max_f16" | "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16"
            | "v_sin_f16" | "v_cos_f16" | "v_exp_f16" | "v_cmp_lt_f16" | "v_cmp_le_f16" | "v_cmp_ge_f16" | "v_cmp_neq_f16" | "v_cmpx_lt_f16"
            | "v_cmpx_gt_f16"
    )
}

/// The e64 form of an e32 VOP1/VOP2/VOPC instruction: same operands, op_sel 0, no modifiers.
pub fn e64(i: &Inst) -> Inst {
    let (op, vdst, src1) = match i.format {
        Format::Vop2 => (0x100 + i.op as u32, i.get("vdst"), 256 + i.get("vsrc1")),
        Format::Vop1 => (0x180 + i.op as u32, i.get("vdst"), 0),
        // An e32 compare writes VCC; v_cmpx writes EXEC and nothing else on GFX10 and later.
        Format::Vopc => (i.op as u32, if i.name().starts_with("v_cmpx") { EXEC } else { VCC }, 256 + i.get("vsrc1")),
        _ => unreachable!(),
    };
    let mut o = Inst { format: Format::Vop3, op: op as u16, w: [0b110101 << 26, 0], ext: Ext::None, literal: None, nsa: vec![] };
    o.set("op", op);
    o.set("vdst", vdst);
    o.set("src0", i.get("src0"));
    o.set("src1", src1);
    if i.get("src0") == SRC_LITERAL {
        o.literal = i.literal;
    }
    o
}

pub fn lower(i: &Inst, _cx: &Cx) -> Result<Vec<Inst>, Todo> {
    if i.ext != Ext::None || !matches!(i.format, Format::Vop1 | Format::Vop2 | Format::Vopc) {
        return Err("16-bit e32: not a plain e32 instruction");
    }
    if !probed(i.name()) {
        return Err("16-bit e32: opcode not verified on hardware");
    }
    Ok(vec![e64(i)])
}

#[cfg(test)]
mod tests {
    use super::super::lower_inst;
    use super::*;
    use crate::isa::decode_one;

    /// PS5 dwords -> the gfx1200 dwords llvm-mc gives for the e64 form of the same operation.
    fn check(ps5: &[u32], want: &[u32]) {
        let i = decode_one(ps5, 0).unwrap();
        let got = lower_inst(&i, &Cx { tmp: 0 }).unwrap();
        assert_eq!(got, want, "{}", i.name());
        // No abs, op_sel or clamp in the first dword and no omod or neg in the second: op_sel 0
        // is what makes every 16-bit operand a low half. Neither the hardware run (RDNA 2
        // ignores op_sel on these opcodes) nor LLVM's default gfx1200 text shows a stray bit
        // here.
        assert_eq!(got[0] & 0xFF00, 0, "{}", i.name());
        assert_eq!(got[1] >> 27, 0, "{}", i.name());
    }

    #[test]
    fn e32_becomes_e64_with_full_register_numbers() {
        // v_cvt_f32_f16 v130, v131: registers the GFX12 e32 form cannot name
        check(&[0x7F041783], &[0xD58B0082, 0x00000183]);
        // v_cvt_f32_f16 v1, m0: m0 is 124 on the PS5 and 125 on GFX12
        check(&[0x7E02167C], &[0xD58B0001, 0x0000007D]);
        // v_cvt_f16_f32 v5, s3
        check(&[0x7E0A1403], &[0xD58A0005, 0x00000003]);
        // v_rcp_f16 v3, v1
        check(&[0x7E06A901], &[0xD5D40003, 0x00000101]);
    }

    #[test]
    fn two_sources_keep_their_order() {
        // v_sub_f16 v1, v2, v3
        check(&[0x66020702], &[0xD5330001, 0x00020702]);
        // v_add_f16 v200, 0x4500, v201: the literal follows the two VOP3 dwords
        check(&[0x659192FF, 0x00004500], &[0xD53200C8, 0x000392FF, 0x00004500]);
        // v_mul_f16 v1, 0.15915494, v2
        check(&[0x6A0204F8], &[0xD5350001, 0x000204F8]);
        // v_max_f16 v1, 0, v2 -> v_max_num_f16
        check(&[0x72020480], &[0xD5310001, 0x00020480]);
    }

    #[test]
    fn compares_name_their_implicit_destination() {
        // v_cmp_ge_f16 vcc, s4, v0
        check(&[0x7D9C0004], &[0xD406006A, 0x00020004]);
        // v_cmp_neq_f16 vcc, vcc_lo, v129
        check(&[0x7DDB026A], &[0xD40D006A, 0x0003026A]);
        // v_cmpx_gt_f16 0x68e, v5: EXEC in the destination field, as LLVM encodes it
        check(&[0x7DB80AFF, 0x0000068E], &[0xD484007E, 0x00020AFF, 0x0000068E]);
        // v_cmpx_lt_f16 0, v73
        check(&[0x7DB29280], &[0xD481007E, 0x00029280]);
    }

    #[test]
    fn unprobed_opcodes_stay_unlowered() {
        // v_min_f16 v1, v2, v3
        let i = decode_one(&[0x74020702], 0).unwrap();
        assert_eq!(lower_inst(&i, &Cx { tmp: 0 }), Err("16-bit e32: opcode not verified on hardware"));
        // v_sat_pk_u8_i16 v3, v1: is_16bit skips it for the "pk" in its name, but its destination
        // is a 16-bit half on GFX12 (LLVM: VOP1Inst_t16), so the e32 form must not pass through
        // unchanged. Today it stops at the opcode table, which has corpus opcodes only.
        let i = decode_one(&[0x7E06C501], 0).unwrap();
        assert!(lower_inst(&i, &Cx { tmp: 0 }).is_err());
    }
}
