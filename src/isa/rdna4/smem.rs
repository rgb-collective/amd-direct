//! RDNA 4 lowering: SMEM (s_load_*, s_buffer_load_*), target dwords.
//!
//! Both generations use two dwords with the same roles, in different places:
//!
//! ```text
//!            GFX10 (PS5)                      GFX12
//! dword 0    sbase/2  [5:0]                   sbase/2  [5:0]
//!            sdata    [12:6]                  sdata    [12:6]
//!            dlc [14], glc [16]               scope [22:21], th [24:23]
//!            op       [25:18]  (8 bits)       op       [18:13]  (6 bits)
//!            0x3D     [31:26]                 0x3D     [31:26]
//! dword 1    offset   [20:0]                  offset   [23:0]
//!            soffset  [31:25]                 soffset  [31:25]
//! ```
//!
//! What differs besides the positions:
//!
//! - Opcodes: s_load_dword..x16 keep 0-4 (named s_load_b32..b512); s_buffer_load_dword..x16 move
//!   from 8-12 to 0x10-0x14.
//! - "No index register" is the null register in the soffset field on both, but null is 125 on
//!   GFX10 and 124 on GFX11+ (m0 the other way round), so soffset goes through `sgpr`.
//! - The immediate offset is a signed byte offset for s_load on both (21 bits on GFX10, 24 on
//!   GFX12), so it is sign-extended. For s_buffer_load the GFX10 offset is unsigned and only 20
//!   bits are defined; GFX12 defines 23 unsigned bits. A buffer offset with bit 20 set has no
//!   defined meaning to carry over and is refused.
//! - glc/dlc became the scope/th cache-policy fields. A plain load (neither bit) is scope 0, th 0;
//!   loads with glc or dlc are refused until their GFX12 policy is settled.
//! - The address is base + offset + index on both. What a dword load does with the two low
//!   address bits is not established for GFX12 (which also has byte and word loads), so an
//!   immediate offset that is not a multiple of 4 is refused. Base and index are run-time values
//!   and cannot be checked here.
//! - Completion is counted by kmcnt on GFX12 (lgkmcnt on GFX10); the s_waitcnt lowering in mod.rs
//!   waits on kmcnt wherever the PS5 code waited on lgkmcnt.
//!
//! Register numbers 0-123 (SGPRs, vcc, ttmp) and 126-127 (exec) mean the same on both.

use super::{sgpr, Cx, Todo};
use crate::isa::Inst;

const NULL_GFX10: u32 = 125;

pub fn lower(i: &Inst, _cx: &Cx) -> Result<Vec<u32>, Todo> {
    // (GFX12 opcode, dwords loaded, base is a buffer descriptor)
    let (op, dwords, buffer) = match i.op {
        0x00..=0x04 => (i.op as u32, 1u32 << i.op, false),
        0x08..=0x0C => (i.op as u32 + 8, 1u32 << (i.op - 8), true),
        _ => return Err("SMEM: not a load"),
    };
    if i.get("glc") != 0 || i.get("dlc") != 0 {
        return Err("SMEM: glc/dlc cache policy");
    }

    // Dword 0 bits 13, 15 and 17 and dword 1 bits 24:21 belong to no field of a GFX10 load (LLVM's
    // decoder skips over them, so the text comparison cannot see them). On the target some of
    // those positions are the opcode and the wider offset; a set bit has no meaning to carry over.
    if i.w[0] & (1 << 13 | 1 << 15 | 1 << 17) != 0 || i.w[1] & 0xF << 21 != 0 {
        return Err("SMEM: reserved bits set");
    }

    // sbase holds the number of the first register of the pair (or quad) divided by 2. Pair 62
    // is m0/null, whose numbers are swapped on the target; a descriptor quad starting at pair 61
    // (registers 122-125) ends in that pair.
    let sbase = i.get("sbase");
    if sbase == 62 || buffer && sbase == 61 {
        return Err("SMEM: base is m0/null");
    }

    // Destination: `dwords` consecutive registers from sdata. A load into null discards on both.
    let sdata = i.get("sdata");
    let sdata = if sdata + dwords <= 124 {
        sdata
    } else if sdata == NULL_GFX10 && dwords == 1 {
        sgpr(sdata)
    } else {
        return Err("SMEM: destination m0/null/exec");
    };

    let soffset = i.get("soffset");
    let indexed = soffset != NULL_GFX10;
    let offset = i.get("offset");
    if offset & 3 != 0 {
        return Err("SMEM: offset not dword-aligned");
    }
    let negative = offset & 1 << 20 != 0;
    let offset = match (negative, buffer) {
        (false, _) => offset,
        (true, true) => return Err("SMEM: buffer offset bit 20"),
        // A negative offset is only legal when the index register brings the sum back to >= 0.
        (true, false) if !indexed => return Err("SMEM: negative offset without index"),
        (true, false) => offset | 0xE0_0000,
    };

    Ok(vec![0xF400_0000 | op << 13 | sdata << 6 | sbase, sgpr(soffset) << 25 | offset])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::decode_one;

    fn low(w: [u32; 2]) -> Result<Vec<u32>, Todo> {
        lower(&decode_one(&w, 0).unwrap(), &Cx { tmp: 0 })
    }

    // Inputs are the dwords LLVM's gfx1013 assembler emits for the PS5 spelling in each comment,
    // expected outputs the dwords its gfx1200 assembler emits for the spelling after the arrow.
    #[test]
    fn forms() {
        // s_load_dword s5, s[2:3], 0x10  ->  s_load_b32 s5, s[2:3], 0x10
        assert_eq!(low([0xF400_0141, 0xFA00_0010]), Ok(vec![0xF400_0141, 0xF800_0010]));
        // s_load_dword ttmp4, s[2:3], null  ->  s_load_b32 ttmp4, s[2:3], 0x0
        assert_eq!(low([0xF400_1C01, 0xFA00_0000]), Ok(vec![0xF400_1C01, 0xF800_0000]));
        // s_load_dword s5, s[2:3], s7  ->  s_load_b32 s5, s[2:3], s7 offset:0x0
        assert_eq!(low([0xF400_0141, 0x0E00_0000]), Ok(vec![0xF400_0141, 0x0E00_0000]));
        // s_load_dword s5, s[2:3], m0  ->  s_load_b32 s5, s[2:3], m0 offset:0x0
        assert_eq!(low([0xF400_0141, 0xF800_0000]), Ok(vec![0xF400_0141, 0xFA00_0000]));
        // s_load_dword s5, s[2:3], s7 offset:-0x4  ->  s_load_b32 s5, s[2:3], s7 offset:-0x4
        assert_eq!(low([0xF400_0141, 0x0E1F_FFFC]), Ok(vec![0xF400_0141, 0x0EFF_FFFC]));
        // s_buffer_load_dwordx16 s[8:23], s[4:7], vcc_lo offset:0x10  ->  s_buffer_load_b512 (same operands)
        assert_eq!(low([0xF430_0202, 0xD400_0010]), Ok(vec![0xF402_8202, 0xD400_0010]));
        // s_load_dwordx2 vcc, vcc, vcc_hi offset:0x10  ->  s_load_b64 vcc, vcc, vcc_hi offset:0x10
        assert_eq!(low([0xF404_1AB5, 0xD600_0010]), Ok(vec![0xF400_3AB5, 0xD600_0010]));
        // s_load_dword null, s[2:3], 0x10  ->  s_load_b32 null, s[2:3], 0x10
        assert_eq!(low([0xF400_1F41, 0xFA00_0010]), Ok(vec![0xF400_1F01, 0xF800_0010]));
    }

    #[test]
    fn refused() {
        assert!(low([0xF401_0141, 0xFA00_0010]).is_err()); // glc
        assert!(low([0xF400_4141, 0xFA00_0010]).is_err()); // dlc
        assert!(low([0xF400_0141, 0xFA1F_FFFC]).is_err()); // s_load, negative offset, no index
        assert!(low([0xF420_0142, 0x0E1F_FFFC]).is_err()); // s_buffer_load, offset bit 20
        assert!(low([0xF400_0141, 0xFA00_0012]).is_err()); // offset 0x12
        assert!(low([0xF400_1F01, 0xFA00_0010]).is_err()); // destination m0
        assert!(low([0xF400_1F81, 0xFA00_0010]).is_err()); // destination exec_lo
        assert!(low([0xF404_1F41, 0xFA00_0010]).is_err()); // two dwords starting at null
        assert!(low([0xF400_017E, 0xFA00_0010]).is_err()); // base m0/null
        assert!(low([0xF47C_0000, 0x0000_0000]).is_err()); // s_gl1_inv
        // A descriptor in registers 122-125 ends in m0 and null, which swap numbers on the target.
        assert!(low([0xF420_01FD, 0xFA00_0010]).is_err());
        // Bits no GFX10 load defines (dword 0 bits 13, 15, 17; dword 1 bits 24:21).
        assert!(low([0xF400_2141, 0xFA00_0010]).is_err());
        assert!(low([0xF400_8141, 0xFA00_0010]).is_err());
        assert!(low([0xF402_0141, 0xFA00_0010]).is_err());
        assert!(low([0xF400_0141, 0xFA20_0010]).is_err());
        assert!(low([0xF400_0141, 0xFB00_0010]).is_err());
    }
}
