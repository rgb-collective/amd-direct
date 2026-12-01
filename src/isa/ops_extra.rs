//! Instructions outside the GTA VI corpus that other producers of GFX10-style code emit.
//!
//! names_gfx10.rs and ops_gfx12.rs are generated from the corpus and rewritten whenever their
//! generators run, so they only know opcodes the game uses. What is needed beyond that is kept
//! here by hand. Every number is the one LLVM's assembler emits for the mnemonic: for gfx1013
//! (the key) and for gfx1200 (the value of `op12`). tools/gen_extra_vectors.py assembles each
//! instruction for both and the tests below lower the first into the second.
//!
//! The names matter beyond printing: `rdna4::vop3b` recognises by name the VOP3 opcodes that
//! have an SGPR destination in bits 8-14 (v_div_scale_f32), and `regs::vgprs` decides by name
//! which FLAT fields hold registers (the data of a store or atomic, the destination of a
//! returning atomic). An unnamed opcode would be lowered without the m0 / null renumbering and
//! would not count towards the program's VGPRs.
//!
//! The correctly rounded f32 division is v_div_scale_f32 (twice), v_rcp_f32, v_fma_f32 steps,
//! v_div_fmas_f32 and v_div_fixup_f32. The three v_div_* keep their operands on GFX12:
//! - v_div_scale_f32 is VOP3b: vdst, an SGPR destination for a per-lane mask (null where it is
//!   not wanted, vcc where v_div_fmas_f32 is to read it), three sources. No abs modifiers.
//! - v_div_fmas_f32 reads VCC implicitly on both generations: the lane's bit selects whether
//!   the fused multiply-add result is scaled. Nothing in the encoding names it, so the lowering
//!   has nothing to rewrite; it only must not put a VCC write between the instruction that
//!   sets the mask and the v_div_fmas_f32, and no lowering here writes VCC on its own.
//! - v_div_fixup_f32 is a plain three-source VOP3a.

use super::Format;

/// Mnemonic of an opcode names_gfx10.rs lacks ("" if this table lacks it too). FLAT opcodes carry
/// the segment above the 7-bit opcode, as in `Inst::op` (0x100: global).
pub fn name(f: Format, op: u16) -> &'static str {
    match (f, op) {
        (Format::Vop3, 0x15f) => "v_div_fixup_f32",
        (Format::Vop3, 0x16d) => "v_div_scale_f32",
        (Format::Vop3, 0x16f) => "v_div_fmas_f32",
        (Format::Flat, 0x118) => "global_store_byte",
        (Format::Flat, 0x11c) => "global_store_dword",
        (Format::Flat, 0x130) => "global_atomic_swap",
        (Format::Flat, 0x132) => "global_atomic_add",
        (Format::Flat, 0x133) => "global_atomic_sub",
        (Format::Flat, 0x135) => "global_atomic_smin",
        (Format::Flat, 0x136) => "global_atomic_umin",
        (Format::Flat, 0x137) => "global_atomic_smax",
        (Format::Flat, 0x138) => "global_atomic_umax",
        (Format::Flat, 0x139) => "global_atomic_and",
        (Format::Flat, 0x13a) => "global_atomic_or",
        (Format::Flat, 0x13b) => "global_atomic_xor",
        _ => "",
    }
}

/// GFX12 opcode of an ALU opcode ops_gfx12.rs lacks. (The FLAT opcodes are renumbered in
/// rdna4/vflat.rs together with the corpus ones.)
pub fn op12(f: Format, op: u16) -> Option<u16> {
    Some(match (f, op) {
        (Format::Vop3, 0x15f) => 0x227, // v_div_fixup_f32
        (Format::Vop3, 0x16d) => 0x2fc, // v_div_scale_f32
        (Format::Vop3, 0x16f) => 0x237, // v_div_fmas_f32
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::rdna4::{lower_inst, Cx, Todo};
    use crate::isa::{decode_one, names_gfx10, ops_gfx12, regs, Inst};

    fn dwords(bytes: &[u8]) -> Vec<u32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn decode(bytes: &[u8]) -> Inst {
        let w = dwords(bytes);
        let i = decode_one(&w, 0).unwrap();
        assert_eq!(i.len_dwords(), w.len(), "one whole instruction");
        i
    }

    fn low(bytes: &[u8]) -> Result<Vec<u32>, Todo> {
        lower_inst(&decode(bytes), &Cx { tmp: 100 })
    }

    /// Each entry is one instruction as LLVM's assembler encodes it for the PS5's generation
    /// and what it encodes for GFX12 from the text the rule modules expect the lowering to read
    /// as (tools/gen_extra_vectors.py writes the list). The decoder must also name it as LLVM does.
    #[test]
    fn matches_reference_assembler() {
        let vectors: &[(&str, &[u8], &[u8])] = &include!("ops_extra_vectors.in");
        assert!(vectors.len() > 200);
        for (text, src, want) in vectors {
            let i = decode(src);
            assert_eq!(i.name(), text.split(' ').next().unwrap(), "{text}");
            assert_eq!(lower_inst(&i, &Cx { tmp: 100 }), Ok(dwords(want)), "{text}");
        }
    }

    /// The three groups together through the whole-program entry point: a division of the shape
    /// compilers emit for a correctly rounded a / b, a global store and a returning global atomic.
    #[test]
    fn whole_program() {
        let (src, want): (&[u8], &[u8]) = include!("ops_extra_program.in");
        let l = crate::isa::rdna4::lower(&dwords(src)).unwrap();
        assert_eq!(l.code[..l.code_dwords], dwords(want)[..]);
        // v0-v8 are the program's; the spare registers start above the atomic's destination.
        assert_eq!(l.vgprs, 9 + crate::isa::rdna4::SPARE_VGPRS);
    }

    /// The hand tables only fill gaps: where a generated table has the opcode, both agree.
    #[test]
    fn agrees_with_generated_tables() {
        for f in [Format::Vop3, Format::Flat] {
            for op in 0..0x400 {
                let (n, g) = (name(f, op), names_gfx10::name(f, op));
                assert!(n.is_empty() || g.is_empty() || n == g, "{f:?} {op:#x}: {n} / {g}");
                if let (Some(a), Some(b)) = (op12(f, op), ops_gfx12::op(f, op)) {
                    assert_eq!(a, b, "{f:?} {op:#x}");
                }
                assert!(op12(f, op).is_none() || !n.is_empty(), "{f:?} {op:#x} has an opcode but no name");
            }
        }
    }

    #[test]
    fn registers() {
        let count = |b: &[u8]| regs::vgpr_count(&[(0, decode(b))]);
        // v_div_scale_f32 v7, null, v3, v3, v6
        assert_eq!(count(&[0x07, 0x7d, 0x6d, 0xd5, 0x03, 0x07, 0x1a, 0x04]), 8);
        // v_div_fmas_f32 v1, v2, v3, v40
        assert_eq!(count(&[0x01, 0x00, 0x6f, 0xd5, 0x02, 0x07, 0xa2, 0x04]), 41);
        // global_store_dword v4, v30, s[6:7]: one address register, one data register
        assert_eq!(count(&[0x00, 0x80, 0x70, 0xdc, 0x04, 0x1e, 0x06, 0x00]), 31);
        // global_store_byte v[40:41], v3, off: the address is a register pair
        assert_eq!(count(&[0x00, 0x80, 0x60, 0xdc, 0x28, 0x03, 0x7d, 0x00]), 42);
        // global_atomic_add v80, v7, v6, s[6:7] offset:4 glc: the destination counts
        assert_eq!(count(&[0x04, 0x80, 0xc9, 0xdc, 0x07, 0x06, 0x06, 0x50]), 81);
        // global_atomic_add v7, v6, s[6:7] offset:4: without glc the vdst field is not a register
        assert_eq!(count(&[0x04, 0x80, 0xc8, 0xdc, 0x07, 0x06, 0x06, 0x50]), 8);
    }

    /// What stays unlowered, by the gfx1013 encoding of the text in each comment.
    #[test]
    fn refused() {
        // v_div_scale_f64 v[7:8], null, v[3:4], v[3:4], v[5:6]; v_div_fmas_f64; v_div_fixup_f64
        assert_eq!(low(&[0x07, 0x7d, 0x6e, 0xd5, 0x03, 0x07, 0x16, 0x04]), Err("no GFX12 opcode"));
        assert_eq!(low(&[0x01, 0x00, 0x70, 0xd5, 0x02, 0x09, 0x1a, 0x04]), Err("no GFX12 opcode"));
        assert_eq!(low(&[0x01, 0x00, 0x60, 0xd5, 0x02, 0x09, 0x1a, 0x04]), Err("no GFX12 opcode"));
        // global_store_dword v4, v3, s[6:7] with glc, slc, dlc: no cache flag has a checked meaning on a store
        assert_eq!(low(&[0x00, 0x80, 0x71, 0xdc, 0x04, 0x03, 0x06, 0x00]), Err("FLAT with glc/slc/dlc"));
        assert_eq!(low(&[0x00, 0x80, 0x72, 0xdc, 0x04, 0x03, 0x06, 0x00]), Err("FLAT with glc/slc/dlc"));
        assert_eq!(low(&[0x00, 0x90, 0x70, 0xdc, 0x04, 0x03, 0x06, 0x00]), Err("FLAT with glc/slc/dlc"));
        // global_load_dword v1, v2, s[6:7] glc
        assert_eq!(low(&[0x00, 0x80, 0x31, 0xdc, 0x02, 0x00, 0x06, 0x01]), Err("FLAT with glc/slc/dlc"));
        // global_atomic_add v8, v7, v6, s[6:7] glc slc; global_atomic_add v7, v6, s[6:7] slc; ... dlc
        assert_eq!(low(&[0x00, 0x80, 0xcb, 0xdc, 0x07, 0x06, 0x06, 0x08]), Err("FLAT with glc/slc/dlc"));
        assert_eq!(low(&[0x00, 0x80, 0xca, 0xdc, 0x07, 0x06, 0x06, 0x00]), Err("FLAT with glc/slc/dlc"));
        assert_eq!(low(&[0x00, 0x90, 0xc8, 0xdc, 0x07, 0x06, 0x06, 0x00]), Err("FLAT with glc/slc/dlc"));
        // global_atomic_inc / dec / cmpswap / add_x2 (returning forms), global_store_short
        assert_eq!(low(&[0x00, 0x80, 0xf1, 0xdc, 0x07, 0x06, 0x06, 0x08]), Err("FLAT opcode outside the checked set"));
        assert_eq!(low(&[0x00, 0x80, 0xf5, 0xdc, 0x07, 0x06, 0x06, 0x08]), Err("FLAT opcode outside the checked set"));
        assert_eq!(low(&[0x00, 0x80, 0xc5, 0xdc, 0x07, 0x06, 0x06, 0x08]), Err("FLAT opcode outside the checked set"));
        assert_eq!(low(&[0x00, 0x80, 0x49, 0xdd, 0x07, 0x06, 0x06, 0x08]), Err("FLAT opcode outside the checked set"));
        assert_eq!(low(&[0x00, 0x80, 0x68, 0xdc, 0x04, 0x03, 0x06, 0x00]), Err("FLAT opcode outside the checked set"));
        // flat_atomic_add v8, v[6:7], v6 glc; flat_store_byte v[4:5], v3; scratch_store_dword off, v3, s6
        let segment = Err("FLAT segment/opcode combination outside the checked set");
        assert_eq!(low(&[0x00, 0x00, 0xc9, 0xdc, 0x06, 0x06, 0x7d, 0x08]), segment);
        assert_eq!(low(&[0x00, 0x00, 0x60, 0xdc, 0x04, 0x03, 0x7d, 0x00]), segment);
        assert_eq!(low(&[0x00, 0x40, 0x70, 0xdc, 0x00, 0x03, 0x06, 0x00]), segment);
        // global_store_dword v4, v3, ttmp[14:15], and with m0 (124) or exec (126) in the saddr field
        for saddr in [0x7a, 0x7c, 0x7e] {
            assert_eq!(low(&[0x00, 0x80, 0x70, 0xdc, 0x04, 0x03, saddr, 0x00]), Err("global_* with an unusual saddr register"));
            // global_atomic_add v8, v7, v6, <saddr> glc
            assert_eq!(low(&[0x00, 0x80, 0xc9, 0xdc, 0x07, 0x06, saddr, 0x08]), Err("global_* with an unusual saddr register"));
        }
        // global_store_dword v4, v3, s[6:7] with the lds bit, with nv
        assert_eq!(low(&[0x00, 0xa0, 0x70, 0xdc, 0x04, 0x03, 0x06, 0x00]), Err("FLAT with lds or nv"));
        assert_eq!(low(&[0x00, 0x80, 0x70, 0xdc, 0x04, 0x03, 0x86, 0x00]), Err("FLAT with lds or nv"));
    }

    /// Fields GFX10 does not read must not leak into the GFX12 instruction.
    #[test]
    fn unused_fields_are_dropped() {
        // global_atomic_add v7, v6, s[6:7] offset:4 with 0x50 in the unused vdst field
        //   -> global_atomic_add_u32 v7, v6, s[6:7] offset:4 scope:SCOPE_DEV
        assert_eq!(low(&[0x04, 0x80, 0xc8, 0xdc, 0x07, 0x06, 0x06, 0x50]), Ok(dwords(&[0x06, 0x40, 0x0d, 0xee, 0x00, 0x00, 0x08, 0x03, 0x07, 0x04, 0x00, 0x00])));
        // global_store_dword v4, v3, s[6:7] with 0x50 in the unused vdst field -> global_store_b32 v4, v3, s[6:7]
        assert_eq!(low(&[0x00, 0x80, 0x70, 0xdc, 0x04, 0x03, 0x06, 0x50]), Ok(dwords(&[0x06, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x01, 0x04, 0x00, 0x00, 0x00])));
    }
}
