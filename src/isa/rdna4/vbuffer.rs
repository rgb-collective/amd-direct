//! RDNA 4 lowering: MUBUF and MTBUF (buffer_*, tbuffer_*) to the GFX12 VBUFFER encoding, target dwords.
//!
//! Every instruction becomes one VBUFFER instruction, except a format store that supplies fewer
//! than four components (see "Format stores" below).
//!
//! VBUFFER is one three-dword encoding for both formats:
//!
//! ```text
//! dword 0   [6:0] soffset   [21:14] opcode   [22] tfe   [31:26] 0b110001
//! dword 1   [7:0] vdata   [15:9] srsrc   [19:18] scope   [22:20] temporal hint
//!           [29:23] format   [30] offen   [31] idxen
//! dword 2   [7:0] vaddr   [31:8] offset
//! ```
//!
//! What changes against the GFX10 encodings, field by field:
//!
//! - opcode: renumbered. MTBUF opcodes keep their numbers and live at 0x80 + op.
//! - srsrc: the register number itself (GFX10 stores number / 4).
//! - soffset: seven bits, registers only. GFX10's inline constant 0 becomes the null register,
//!   which reads as zero; no other constant has a form. m0 and null have swapped numbers.
//! - offset: 24 bits, signed. A GFX10 offset (12 bits, unsigned) is always in range.
//! - vaddr: unchanged, including the both-enabled form (index in vaddr, offset in vaddr + 1).
//!   Zero when neither offen nor idxen is set.
//! - format: MTBUF's format numbers were compacted in GFX11 (the 10_11_11 and 11_11_10
//!   non-float formats and 10_10_10_2 scaled are gone). MUBUF has no format of its own; the field
//!   is written as 1, the value both reference assemblers emit.
//! - glc/slc/dlc are replaced by a coherence scope (CU, SE, device, system) and a temporal hint.
//!   On GFX10 a load is CU scope without flags, SE scope with glc and device scope with glc+dlc; a
//!   store is CU scope without flags and device scope with glc; an atomic is always device scope
//!   and glc asks for the value before the operation, which on GFX12 is bit 0 of the temporal
//!   hint. Flag combinations whose GFX10 meaning has no scope equivalent (slc, dlc alone, dlc on
//!   a store) are not lowered.
//! - lds (load into LDS) has no VBUFFER form.
//!
//! The d16 forms write (or read) one 16-bit half of a VGPR and leave the other half alone on
//! both generations, so they need nothing beyond the opcode.
//!
//! Format stores. buffer_store_format_* and tbuffer_store_format_* convert to the format of the
//! resource (or of the instruction), which may have more components than the instruction
//! supplies. The components it does not supply are written as zero up to GFX11 and as a copy of
//! the first component on GFX12. So a store of fewer than four components is widened: the data
//! is copied to the spare VGPRs, the missing components are set to zero there, and the xyzw
//! form of the store is issued from the copy. A format with fewer components ignores the rest,
//! as it does on the PS5. The copies run under the same EXEC mask as the store.

use super::{encode_alu, sgpr, Cx, Todo, SPARE_VGPRS};
use crate::isa::{decode_one, Format, Inst};

const SCOPE_CU: u32 = 0;
const SCOPE_SE: u32 = 1;
const SCOPE_DEV: u32 = 2;
/// Temporal-hint bit 0 on an atomic: return the value the memory held before the operation.
const TH_ATOMIC_RETURN: u32 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Store,
    Atomic,
}

/// GFX12 opcode and kind of a GFX10 MUBUF opcode.
fn mubuf(op: u16) -> Option<(u32, Kind)> {
    use Kind::*;
    let n = op as u32;
    Some(match op {
        // buffer_load_format_x/xy/xyz/xyzw, buffer_store_format_x/xy/xyz/xyzw
        0x00..=0x03 => (n, Load),
        0x04..=0x07 => (n, Store),
        // buffer_load_ubyte, sbyte, ushort, sshort, dword, dwordx2
        0x08..=0x0D => (n + 0x08, Load),
        0x0E => (0x17, Load),  // buffer_load_dwordx4
        0x0F => (0x16, Load),  // buffer_load_dwordx3
        0x18 => (0x18, Store), // buffer_store_byte
        0x19 => (0x24, Store), // buffer_store_byte_d16_hi
        0x1A => (0x19, Store), // buffer_store_short
        0x1B => (0x25, Store), // buffer_store_short_d16_hi
        0x1C => (0x1A, Store), // buffer_store_dword
        0x1D => (0x1B, Store), // buffer_store_dwordx2
        0x1E => (0x1D, Store), // buffer_store_dwordx4
        0x1F => (0x1C, Store), // buffer_store_dwordx3
        0x20 => (0x1E, Load),  // buffer_load_ubyte_d16
        0x21 => (0x21, Load),  // buffer_load_ubyte_d16_hi
        0x22 => (0x1F, Load),  // buffer_load_sbyte_d16
        0x23 => (0x22, Load),  // buffer_load_sbyte_d16_hi
        0x24 => (0x20, Load),  // buffer_load_short_d16
        0x25 => (0x23, Load),  // buffer_load_short_d16_hi
        0x26 => (0x26, Load),  // buffer_load_format_d16_hi_x
        0x27 => (0x27, Store), // buffer_store_format_d16_hi_x
        // buffer_atomic_swap, cmpswap, add, sub
        0x30..=0x33 => (n + 0x03, Atomic),
        // buffer_atomic_smin, umin, smax, umax, and, or, xor, inc, dec
        0x35..=0x3D => (n + 0x03, Atomic),
        0x3F => (0x51, Atomic), // buffer_atomic_fmin
        0x40 => (0x52, Atomic), // buffer_atomic_fmax
        // buffer_atomic_swap_x2, cmpswap_x2, add_x2, sub_x2
        0x50..=0x53 => (n - 0x0F, Atomic),
        // buffer_atomic_smin_x2, umin_x2, smax_x2, umax_x2, and_x2, or_x2, xor_x2, inc_x2, dec_x2
        0x55..=0x5D => (n - 0x10, Atomic),
        // buffer_load_format_d16_x/xy/xyz/xyzw, buffer_store_format_d16_x/xy/xyz/xyzw
        0x80..=0x83 => (n - 0x78, Load),
        0x84..=0x87 => (n - 0x78, Store),
        // buffer_atomic_fcmpswap (0x3E), the 64-bit float atomics (0x5E-0x60) and
        // buffer_gl0_inv/gl1_inv (0x71, 0x72) have no GFX12 instruction.
        _ => return None,
    })
}

/// GFX12 number of a GFX10 buffer format. The MTBUF `format` field and the FORMAT field of a
/// buffer resource (which is what buffer_load_format_* and buffer_store_format_* convert by) use
/// the same numbering, so a resource built for the PS5 needs this mapping too.
pub fn format12(f: u32) -> Option<u32> {
    Some(match f {
        // INVALID, 8_*, 16_*, 8_8_*, 32_*, 16_16_*
        0..=29 => f,
        36 => 30,          // 10_11_11_FLOAT
        43 => 31,          // 11_11_10_FLOAT
        44 | 45 => f - 12, // 10_10_10_2_UNORM, SNORM
        // 10_10_10_2_UINT/SINT, 2_10_10_10_*, 8_8_8_8_*, 32_32_*, 16_16_16_16_*, 32_32_32_*,
        // 32_32_32_32_*
        48..=77 => f - 14,
        _ => return None,
    })
}

/// How a format store lays its components out in vdata.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// One VGPR per component.
    Full,
    /// d16: two components per VGPR, the first in the low half.
    Half,
    /// d16_hi_x: one component in the high half of one VGPR.
    HalfHi,
}

/// Number of components and layout of a format store, by GFX12 opcode (MTBUF at 0x80 + op).
fn format_store(op: u32) -> Option<(u32, Layout)> {
    match op {
        0x04..=0x07 | 0x84..=0x87 => Some(((op & 3) + 1, Layout::Full)),
        0x0C..=0x0F | 0x8C..=0x8F => Some(((op & 3) + 1, Layout::Half)),
        0x27 => Some((1, Layout::HalfHi)),
        _ => None,
    }
}

/// Target dwords of one VALU instruction given as PS5 dwords.
fn valu(words: &[u32]) -> Result<Vec<u32>, Todo> {
    encode_alu(&[decode_one(words, 0).map_err(|_| "buffer store widening")?])
}

/// v_mov_b32 dst, src (a VGPR) or v_mov_b32 dst, 0.
fn mov(dst: u32, src: Option<u32>) -> Result<Vec<u32>, Todo> {
    valu(&[0x7E00_0200 | dst << 17 | src.map_or(0x80, |r| 0x100 | r)])
}

/// The instructions that copy the data of a format store with fewer than four components to
/// the spare VGPRs with the missing components zero, and the opcode of the xyzw form that then
/// stores from there.
fn widen_store(op: u32, vdata: u32, tmp: u32) -> Result<Option<(Vec<u32>, u32)>, Todo> {
    let Some((n, layout)) = format_store(op) else { return Ok(None) };
    if n == 4 {
        return Ok(None);
    }
    if SPARE_VGPRS < 4 || tmp + 3 > 255 || vdata + n > 256 {
        return Err("buffer store widening");
    }
    let mut w = Vec::new();
    // v_and_b32 dst, 0xffff, src: the low half alone, the high half (the next component) zero.
    let low_half = |dst: u32, src: u32| valu(&[0x1B << 25 | dst << 17 | src << 9 | 0xFF, 0xFFFF]);
    match layout {
        Layout::Full => {
            for k in 0..4 {
                w.extend(mov(tmp + k, (k < n).then_some(vdata + k))?);
            }
        }
        Layout::Half => match n {
            1 => {
                w.extend(low_half(tmp, vdata)?);
                w.extend(mov(tmp + 1, None)?);
            }
            2 => {
                w.extend(mov(tmp, Some(vdata))?);
                w.extend(mov(tmp + 1, None)?);
            }
            _ => {
                w.extend(mov(tmp, Some(vdata))?);
                w.extend(low_half(tmp + 1, vdata + 1)?);
            }
        },
        Layout::HalfHi => {
            // v_lshrrev_b32 dst, 16, src: the high half becomes the first component.
            w.extend(valu(&[0x16 << 25 | tmp << 17 | vdata << 9 | (0x80 + 16)])?);
            w.extend(mov(tmp + 1, None)?);
        }
    }
    Ok(Some((w, if layout == Layout::HalfHi { 0x0F } else { op | 3 })))
}

pub fn lower(i: &Inst, cx: &Cx) -> Result<Vec<u32>, Todo> {
    let (op, kind, format) = match i.format {
        Format::Mubuf => {
            if i.get("lds") != 0 {
                return Err("buffer load into LDS");
            }
            let (op, kind) = mubuf(i.op).ok_or("buffer opcode without a GFX12 form")?;
            (op, kind, 1)
        }
        Format::Mtbuf => {
            if i.get("tfe") != 0 {
                return Err("tbuffer tfe");
            }
            let kind = if i.op & 4 != 0 { Kind::Store } else { Kind::Load };
            (0x80 | i.op as u32, kind, format12(i.get("format")).ok_or("tbuffer format without a GFX12 number")?)
        }
        _ => unreachable!(),
    };
    let (glc, slc, dlc) = (i.get("glc") != 0, i.get("slc") != 0, i.get("dlc") != 0);
    if slc {
        return Err("buffer slc");
    }
    let (scope, th) = match (kind, glc, dlc) {
        (Kind::Load, false, false) | (Kind::Store, false, false) => (SCOPE_CU, 0),
        (Kind::Load, true, false) => (SCOPE_SE, 0),
        (Kind::Load, true, true) | (Kind::Store, true, false) => (SCOPE_DEV, 0),
        (Kind::Atomic, _, false) => (SCOPE_DEV, if glc { TH_ATOMIC_RETURN } else { 0 }),
        _ => return Err("buffer dlc without a GFX12 scope"),
    };
    let soffset = match i.get("soffset") {
        0x80 => sgpr(125),
        n @ 0..=0x7F => sgpr(n),
        _ => return Err("buffer soffset constant"),
    };
    let srsrc = i.get("srsrc") * 4;
    if srsrc >= 124 {
        return Err("buffer srsrc out of range");
    }
    let (offen, idxen) = (i.get("offen"), i.get("idxen"));
    let vaddr = if offen | idxen != 0 { i.get("vaddr") } else { 0 };
    let tfe = if i.format == Format::Mubuf { i.get("tfe") } else { 0 };
    let (mut w, op, vdata) = match widen_store(op, i.get("vdata"), cx.tmp)? {
        Some((w, op)) => (w, op, cx.tmp),
        None => (Vec::new(), op, i.get("vdata")),
    };
    w.extend([
        0b110001 << 26 | tfe << 22 | op << 14 | soffset,
        idxen << 31 | offen << 30 | format << 23 | th << 20 | scope << 18 | srsrc << 9 | vdata,
        i.get("offset") << 8 | vaddr,
    ]);
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dwords(bytes: &[u8]) -> Vec<u32> {
        bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// First spare VGPR of the test lowering (tools/gen_vbuffer_vectors.py uses the same).
    const TMP: u32 = 100;

    fn lower_bytes(b: &[u8]) -> Result<Vec<u32>, Todo> {
        lower(&decode_one(&dwords(b), 0).unwrap(), &Cx { tmp: TMP })
    }

    /// Each pair is one instruction as the reference assembler encodes it for the PS5's
    /// generation and for GFX12 (tools/gen_vbuffer_vectors.py writes the list).
    #[test]
    fn matches_reference_assembler() {
        let vectors: &[(&str, [u8; 8], &[u8])] = &include!("vbuffer_vectors.in");
        for (text, src, want) in vectors {
            assert_eq!(lower_bytes(src), Ok(dwords(want)), "{text}");
        }
    }

    #[test]
    fn refuses_what_has_no_form() {
        // buffer_load_dword v1, off, s[4:7], 7 (soffset is the constant 7)
        assert_eq!(lower_bytes(&[0x00, 0x00, 0x30, 0xe0, 0x00, 0x01, 0x01, 0x87]), Err("buffer soffset constant"));
        // buffer_atomic_fcmpswap v[1:2], off, s[4:7], 0
        assert_eq!(lower_bytes(&[0x00, 0x00, 0xf8, 0xe0, 0x00, 0x01, 0x01, 0x80]), Err("buffer opcode without a GFX12 form"));
        // buffer_gl0_inv
        assert_eq!(lower_bytes(&[0x00, 0x00, 0xc4, 0xe1, 0x00, 0x00, 0x00, 0x00]), Err("buffer opcode without a GFX12 form"));
        // buffer_load_dword v1, v3, s[4:7], 0 idxen with slc, with dlc alone, with lds
        assert_eq!(lower_bytes(&[0x00, 0x20, 0x30, 0xe0, 0x03, 0x01, 0x41, 0x80]), Err("buffer slc"));
        assert_eq!(lower_bytes(&[0x00, 0xa0, 0x30, 0xe0, 0x03, 0x01, 0x01, 0x80]), Err("buffer dlc without a GFX12 scope"));
        assert_eq!(lower_bytes(&[0x00, 0x20, 0x31, 0xe0, 0x03, 0x01, 0x01, 0x80]), Err("buffer load into LDS"));
        // buffer_store_dword v1, v3, s[4:7], 0 idxen glc dlc
        assert_eq!(lower_bytes(&[0x00, 0xe0, 0x70, 0xe0, 0x03, 0x01, 0x01, 0x80]), Err("buffer dlc without a GFX12 scope"));
        // tbuffer_load_format_x v1, off, s[4:7], 0 format:[BUF_FMT_10_11_11_UNORM]
        assert_eq!(lower_bytes(&[0x00, 0x00, 0xf0, 0xe8, 0x00, 0x01, 0x01, 0x80]), Err("tbuffer format without a GFX12 number"));
        // buffer_store_format_x v1, off, s[4:7], 0 with fewer than four spare VGPRs below v256
        let store_x = decode_one(&dwords(&[0x00, 0x00, 0x10, 0xe0, 0x00, 0x01, 0x01, 0x80]), 0).unwrap();
        assert_eq!(lower(&store_x, &Cx { tmp: 253 }), Err("buffer store widening"));
        assert_eq!(lower(&store_x, &Cx { tmp: 252 }).map(|w| w.len()), Ok(7));
    }
}
