//! Named bitfields of each GFX10 encoding (RDNA ISA reference layout). Bits 0-31 are dword 0,
//! 32-63 dword 1. Target encoders read instructions through these names; `isa-fields` checks on
//! the corpus that no instruction has a set bit outside its format's fields.

use super::{Ext, Format, Inst};

pub type Field = (&'static str, u8, u8); // name, low bit, width

pub fn fields(f: Format) -> &'static [Field] {
    match f {
        Format::Sop2 => &[("ssrc0", 0, 8), ("ssrc1", 8, 8), ("sdst", 16, 7), ("op", 23, 7), ("enc", 30, 2)],
        Format::Sopk => &[("simm16", 0, 16), ("sdst", 16, 7), ("op", 23, 5), ("enc", 28, 4)],
        Format::Sop1 => &[("ssrc0", 0, 8), ("op", 8, 8), ("sdst", 16, 7), ("enc", 23, 9)],
        Format::Sopc => &[("ssrc0", 0, 8), ("ssrc1", 8, 8), ("op", 16, 7), ("enc", 23, 9)],
        Format::Sopp => &[("simm16", 0, 16), ("op", 16, 7), ("enc", 23, 9)],
        Format::Smem => &[
            ("sbase", 0, 6), ("sdata", 6, 7), ("dlc", 14, 1), ("glc", 16, 1), ("op", 18, 8), ("enc", 26, 6),
            ("offset", 32, 21), ("soffset", 57, 7),
        ],
        Format::Vop2 => &[("src0", 0, 9), ("vsrc1", 9, 8), ("vdst", 17, 8), ("op", 25, 6), ("enc", 31, 1)],
        Format::Vop1 => &[("src0", 0, 9), ("op", 9, 8), ("vdst", 17, 8), ("enc", 25, 7)],
        Format::Vopc => &[("src0", 0, 9), ("vsrc1", 9, 8), ("op", 17, 8), ("enc", 25, 7)],
        // VOP3b puts sdst in bits 8-14 where VOP3a has abs and op_sel.
        Format::Vop3 => &[
            ("vdst", 0, 8), ("abs", 8, 3), ("op_sel", 11, 4), ("clamp", 15, 1), ("op", 16, 10), ("enc", 26, 6),
            ("src0", 32, 9), ("src1", 41, 9), ("src2", 50, 9), ("omod", 59, 2), ("neg", 61, 3),
        ],
        Format::Vop3p => &[
            ("vdst", 0, 8), ("neg_hi", 8, 3), ("op_sel", 11, 3), ("op_sel_hi2", 14, 1), ("clamp", 15, 1), ("op", 16, 7),
            ("enc_pad", 23, 3), ("enc", 26, 6),
            ("src0", 32, 9), ("src1", 41, 9), ("src2", 50, 9), ("op_sel_hi", 59, 2), ("neg", 61, 3),
        ],
        Format::Vintrp => &[("vsrc", 0, 8), ("attr_chan", 8, 2), ("attr", 10, 6), ("op", 16, 2), ("vdst", 18, 8), ("enc", 26, 6)],
        Format::Ds => &[
            ("offset0", 0, 8), ("offset1", 8, 8), ("gds", 17, 1), ("op", 18, 8), ("enc", 26, 6),
            ("addr", 32, 8), ("data0", 40, 8), ("data1", 48, 8), ("vdst", 56, 8),
        ],
        Format::Mubuf => &[
            ("offset", 0, 12), ("offen", 12, 1), ("idxen", 13, 1), ("glc", 14, 1), ("dlc", 15, 1), ("lds", 16, 1),
            ("op", 18, 7), ("op7", 25, 1), ("enc", 26, 6),
            ("vaddr", 32, 8), ("vdata", 40, 8), ("srsrc", 48, 5), ("slc", 54, 1), ("tfe", 55, 1), ("soffset", 56, 8),
        ],
        Format::Mtbuf => &[
            ("offset", 0, 12), ("offen", 12, 1), ("idxen", 13, 1), ("glc", 14, 1), ("dlc", 15, 1), ("op", 16, 3),
            ("format", 19, 7), ("enc", 26, 6),
            ("vaddr", 32, 8), ("vdata", 40, 8), ("srsrc", 48, 5), ("op3", 53, 1), ("slc", 54, 1), ("tfe", 55, 1),
            ("soffset", 56, 8),
        ],
        Format::Mimg => &[
            ("opm", 0, 1), ("nsa", 1, 2), ("dim", 3, 3), ("dlc", 7, 1), ("dmask", 8, 4), ("unorm", 12, 1), ("glc", 13, 1),
            ("r128", 15, 1), ("tfe", 16, 1), ("lwe", 17, 1), ("op", 18, 7), ("slc", 25, 1), ("enc", 26, 6),
            ("vaddr", 32, 8), ("vdata", 40, 8), ("srsrc", 48, 5), ("ssamp", 53, 5), ("a16", 62, 1), ("d16", 63, 1),
        ],
        Format::Flat => &[
            ("offset", 0, 12), ("dlc", 12, 1), ("lds", 13, 1), ("seg", 14, 2), ("glc", 16, 1), ("slc", 17, 1), ("op", 18, 7),
            ("enc", 26, 6),
            ("addr", 32, 8), ("data", 40, 8), ("saddr", 48, 7), ("nv", 55, 1), ("vdst", 56, 8),
        ],
        Format::Exp => &[
            ("en", 0, 4), ("target", 4, 6), ("compr", 10, 1), ("done", 11, 1), ("vm", 12, 1), ("enc", 26, 6),
            ("vsrc0", 32, 8), ("vsrc1", 40, 8), ("vsrc2", 48, 8), ("vsrc3", 56, 8),
        ],
    }
}

pub static SDWA: &[Field] = &[
    ("src0", 0, 8), ("dst_sel", 8, 3), ("dst_unused", 11, 2), ("clamp", 13, 1), ("omod", 14, 2),
    ("src0_sel", 16, 3), ("src0_sext", 19, 1), ("src0_neg", 20, 1), ("src0_abs", 21, 1), ("s0", 23, 1),
    ("src1_sel", 24, 3), ("src1_sext", 27, 1), ("src1_neg", 28, 1), ("src1_abs", 29, 1), ("s1", 31, 1),
];
/// VOPC in SDWA form: bits 8-15 hold sdst and its enable instead of dst_sel/dst_unused/clamp/omod.
pub static SDWA_VOPC: &[Field] = &[
    ("src0", 0, 8), ("sdst", 8, 7), ("sd", 15, 1),
    ("src0_sel", 16, 3), ("src0_sext", 19, 1), ("src0_neg", 20, 1), ("src0_abs", 21, 1), ("s0", 23, 1),
    ("src1_sel", 24, 3), ("src1_sext", 27, 1), ("src1_neg", 28, 1), ("src1_abs", 29, 1), ("s1", 31, 1),
];
pub static DPP16: &[Field] = &[
    ("src0", 0, 8), ("dpp_ctrl", 8, 9), ("fi", 18, 1), ("bc", 19, 1), ("src0_neg", 20, 1), ("src0_abs", 21, 1),
    ("src1_neg", 22, 1), ("src1_abs", 23, 1), ("bank_mask", 24, 4), ("row_mask", 28, 4),
];
pub static DPP8: &[Field] = &[("src0", 0, 8), ("sel", 8, 24)];

fn mask(fs: &[Field]) -> u64 {
    fs.iter().fold(0u64, |m, &(_, lo, w)| m | (((1u128 << w) - 1) as u64) << lo)
}

impl Inst {
    fn raw64(&self) -> u64 {
        self.w[0] as u64 | (self.w[1] as u64) << 32
    }

    /// Field `name` of the instruction's format; panics on a name the format lacks.
    pub fn get(&self, name: &str) -> u32 {
        let &(_, lo, w) = fields(self.format).iter().find(|f| f.0 == name).unwrap_or_else(|| panic!("{:?} has no field {name}", self.format));
        ((self.raw64() >> lo) & ((1u64 << w) - 1)) as u32
    }

    pub fn set(&mut self, name: &str, v: u32) {
        let &(_, lo, w) = fields(self.format).iter().find(|f| f.0 == name).unwrap();
        let m = ((1u64 << w) - 1) << lo;
        let r = (self.raw64() & !m) | ((v as u64) << lo & m);
        self.w = [r as u32, (r >> 32) as u32];
    }

    pub fn ext_fields(&self) -> &'static [Field] {
        match self.ext {
            Ext::Sdwa(_) if self.format == Format::Vopc => SDWA_VOPC,
            Ext::Sdwa(_) => SDWA,
            Ext::Dpp16(_) => DPP16,
            Ext::Dpp8(_) => DPP8,
            Ext::None => &[],
        }
    }

    pub fn ext_get(&self, name: &str) -> u32 {
        let x = match self.ext {
            Ext::Sdwa(x) | Ext::Dpp16(x) | Ext::Dpp8(x) => x,
            Ext::None => panic!("no ext"),
        };
        let &(_, lo, w) = self.ext_fields().iter().find(|f| f.0 == name).unwrap();
        ((x as u64 >> lo) & ((1u64 << w) - 1)) as u32
    }

    /// Bits set outside every named field (0 when the field model covers the instruction).
    pub fn stray_bits(&self) -> (u64, u32) {
        let base = if matches!(
            self.format,
            Format::Sop2 | Format::Sopk | Format::Sop1 | Format::Sopc | Format::Sopp | Format::Vop2 | Format::Vop1 | Format::Vopc | Format::Vintrp
        ) {
            self.raw64() & 0xFFFF_FFFF
        } else {
            self.raw64()
        };
        let ext = match self.ext {
            Ext::Sdwa(x) | Ext::Dpp16(x) | Ext::Dpp8(x) => x & !(mask(self.ext_fields()) as u32),
            Ext::None => 0,
        };
        (base & !mask(fields(self.format)), ext)
    }
}
