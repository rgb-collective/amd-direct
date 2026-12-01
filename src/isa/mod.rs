//! PS5 (GFX10.1-class, "gfx1013" in LLVM terms) machine code decoder and internal form.
//!
//! Decoding is format-driven: the format and length of an instruction follow from its first dword
//! (plus literal-constant and SDWA/DPP markers in source fields, and NSA address dwords for
//! images), never from the opcode name. Every decoded instruction keeps its fields as bitfields
//! of its format, so encoding it back for the same target is exact; target encoders (rdna2, rdna4)
//! read the same fields.

pub mod access;
pub mod check;
pub mod fields;
pub mod layout;
pub mod names_gfx10;
pub mod ops_extra;
pub mod ops_gfx12;
pub mod rdna2;
pub mod rdna4;
pub mod regs;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Format {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Flat,
    Exp,
}

/// The extra dword some VALU encodings carry in place of src0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ext {
    None,
    Sdwa(u32),
    Dpp16(u32),
    Dpp8(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inst {
    pub format: Format,
    pub op: u16,
    /// The format's own dwords (1 or 2), unmodified.
    pub w: [u32; 2],
    pub ext: Ext,
    pub literal: Option<u32>,
    /// MIMG NSA address dwords (each holds up to four 8-bit VGPR numbers).
    pub nsa: Vec<u32>,
}

pub const SRC_LITERAL: u32 = 0xFF;
pub const SRC_SDWA: u32 = 0xF9;
pub const SRC_DPP16: u32 = 0xFA;
pub const SRC_DPP8: u32 = 0xE9;
pub const SRC_DPP8_FI: u32 = 0xEA;

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    Truncated(usize),
    Unknown(usize, u32),
}

fn bits(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1u64 << n) as u32).wrapping_sub(1)
}

impl Inst {
    pub fn name(&self) -> &'static str {
        match names_gfx10::name(self.format, self.op) {
            "" => ops_extra::name(self.format, self.op),
            n => n,
        }
    }

    pub fn len_dwords(&self) -> usize {
        let base = match self.format {
            Format::Sop2 | Format::Sopk | Format::Sop1 | Format::Sopc | Format::Sopp | Format::Vop2 | Format::Vop1 | Format::Vopc | Format::Vintrp => 1,
            _ => 2,
        };
        base + (self.ext != Ext::None) as usize + self.literal.is_some() as usize + self.nsa.len()
    }

    /// Scalar-source fields whose value 0xFF means "a literal dword follows".
    fn scalar_srcs(format: Format, w0: u32) -> Vec<u32> {
        match format {
            Format::Sop2 | Format::Sopc => vec![bits(w0, 0, 8), bits(w0, 8, 8)],
            Format::Sop1 => vec![bits(w0, 0, 8)],
            _ => vec![],
        }
    }

    pub fn encode(&self, out: &mut Vec<u32>) {
        let two = !matches!(
            self.format,
            Format::Sop2 | Format::Sopk | Format::Sop1 | Format::Sopc | Format::Sopp | Format::Vop2 | Format::Vop1 | Format::Vopc | Format::Vintrp
        );
        out.push(self.w[0]);
        match self.ext {
            Ext::None => {}
            Ext::Sdwa(x) | Ext::Dpp16(x) | Ext::Dpp8(x) => out.push(x),
        }
        if two {
            out.push(self.w[1]);
        }
        out.extend_from_slice(&self.nsa);
        if let Some(l) = self.literal {
            out.push(l);
        }
    }
}

/// Decodes one instruction at dword index `i`.
pub fn decode_one(code: &[u32], i: usize) -> Result<Inst, DecodeError> {
    let get = |k: usize| code.get(k).copied().ok_or(DecodeError::Truncated(i));
    let w0 = get(i)?;
    let top = |n: u32| w0 >> (32 - n);
    let (format, op) = if top(9) == 0b1011_1111_1 {
        (Format::Sopp, bits(w0, 16, 7))
    } else if top(9) == 0b1011_1111_0 {
        (Format::Sopc, bits(w0, 16, 7))
    } else if top(9) == 0b1011_1110_1 {
        (Format::Sop1, bits(w0, 8, 8))
    } else if top(4) == 0b1011 {
        (Format::Sopk, bits(w0, 23, 5))
    } else if top(2) == 0b10 {
        (Format::Sop2, bits(w0, 23, 7))
    } else if top(1) == 0 {
        if top(7) == 0b0111111 {
            (Format::Vop1, bits(w0, 9, 8))
        } else if top(7) == 0b0111110 {
            (Format::Vopc, bits(w0, 17, 8))
        } else {
            (Format::Vop2, bits(w0, 25, 6))
        }
    } else {
        match top(6) {
            0b111101 => (Format::Smem, bits(w0, 18, 8)),
            0b110101 => (Format::Vop3, bits(w0, 16, 10)),
            0b110011 => (Format::Vop3p, bits(w0, 16, 7)),
            0b110010 => (Format::Vintrp, bits(w0, 16, 2)),
            0b110110 => (Format::Ds, bits(w0, 18, 8)),
            0b111000 => (Format::Mubuf, bits(w0, 18, 7) | (bits(w0, 25, 1) << 7)),
            0b111010 => (Format::Mtbuf, bits(w0, 16, 3)),
            0b111100 => (Format::Mimg, bits(w0, 18, 7) | (bits(w0, 0, 1) << 7)),
            0b110111 => (Format::Flat, bits(w0, 18, 7) | (bits(w0, 14, 2) << 7)), // + SEG: flat, scratch, global
            0b111110 => (Format::Exp, 0),
            _ => return Err(DecodeError::Unknown(i, w0)),
        }
    };
    let mut inst = Inst { format, op: op as u16, w: [w0, 0], ext: Ext::None, literal: None, nsa: vec![] };
    let mut k = i + 1;
    // VALU src0 (9 bits; 0xFF literal, 0xF9 SDWA, 0xFA DPP16, 0xE9/0xEA DPP8).
    let valu_e32 = matches!(format, Format::Vop2 | Format::Vop1 | Format::Vopc);
    if valu_e32 {
        let src0 = bits(w0, 0, 9);
        match src0 {
            SRC_SDWA => inst.ext = Ext::Sdwa(get(k)?),
            SRC_DPP16 => inst.ext = Ext::Dpp16(get(k)?),
            SRC_DPP8 | SRC_DPP8_FI => inst.ext = Ext::Dpp8(get(k)?),
            _ => {}
        }
        if inst.ext != Ext::None {
            k += 1;
        }
    }
    let two = !matches!(format, Format::Sop2 | Format::Sopk | Format::Sop1 | Format::Sopc | Format::Sopp | Format::Vop2 | Format::Vop1 | Format::Vopc | Format::Vintrp);
    if two {
        inst.w[1] = get(k)?;
        k += 1;
    }
    if format == Format::Mtbuf {
        // MTBUF's opcode is bits [18:16] of dword 0 plus bit 53 (dword 1, bit 21).
        inst.op = (bits(w0, 16, 3) | (bits(inst.w[1], 21, 1) << 3)) as u16;
    }
    if format == Format::Mimg {
        // MIMG opcode: [24:18] plus bit 0 of dword 0 as bit 7 (OPM). NSA = dwords [2:1] of w0.
        let nsa = bits(w0, 1, 2) as usize;
        for _ in 0..nsa {
            inst.nsa.push(get(k)?);
            k += 1;
        }
    }
    // Literal constants.
    let mut needs_literal = false;
    for s in Inst::scalar_srcs(format, w0) {
        needs_literal |= s == SRC_LITERAL;
    }
    if valu_e32 && inst.ext == Ext::None && bits(w0, 0, 9) == SRC_LITERAL {
        needs_literal = true;
    }
    if format == Format::Vop2 {
        // v_madmk/v_madak/v_fmamk/v_fmaak (and their f16 forms) always carry a literal.
        // GFX10 opcodes: v_madmk_f32 0x20, v_madak_f32 0x21, v_fmamk_f32 0x2c, v_fmaak_f32 0x2d,
        // v_fmamk_f16 0x37, v_fmaak_f16 0x38.
        if matches!(inst.op, 0x20 | 0x21 | 0x2c | 0x2d | 0x37 | 0x38) {
            needs_literal = true;
        }
    }
    if matches!(format, Format::Vop3 | Format::Vop3p) {
        let w1 = inst.w[1];
        for s in [bits(w1, 0, 9), bits(w1, 9, 9), bits(w1, 18, 9)] {
            needs_literal |= s == SRC_LITERAL;
        }
    }
    if format == Format::Sopk && inst.op == 0x15 {
        // s_setreg_imm32_b32
        needs_literal = true;
    }
    if needs_literal {
        inst.literal = Some(get(k)?);
    }
    Ok(inst)
}

/// Decodes a whole program; stops at the first word that is not an instruction.
pub fn decode(code: &[u32]) -> (Vec<(usize, Inst)>, Option<DecodeError>) {
    let mut out = Vec::new();
    let mut i = 0;
    while i < code.len() {
        match decode_one(code, i) {
            Ok(inst) => {
                let n = inst.len_dwords();
                out.push((i, inst));
                i += n;
            }
            Err(e) => return (out, Some(e)),
        }
    }
    (out, None)
}
