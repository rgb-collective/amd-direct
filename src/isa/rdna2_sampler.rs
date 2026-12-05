use super::{SAMPLE_2D, is_sample_a};
use crate::isa::{Ext, Format, Inst, SRC_LITERAL, layout::is_branch};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

const SGPRS: usize = 104;
const MATERIAL_STRIDE: usize = 0x130;
/// Largest material table measured for the mesh pixel program.
pub const MESH_MAX_MATERIAL_RECORDS: usize = 29;
/// Material flags supported by the captured mesh geometry and pixel pair.
/// Bit 4 is unused by both shaders. Bit 6 enables a checked geometry attribute.
/// Bits 26 and 27 select RGB blend formulas after the resource reads.
pub const MESH_MATERIAL_FLAG_MASK: u32 = 0x8c00_005c;
const CLAMPED_MATERIAL_FLAGS: u32 = 8;
const SAMPLER_SLOT: u32 = 11;
const SAMPLER_WORDS: [u32; 4] = [0x36, 0x00ff_f000, 0x0a50_0000, 0];
const CLAMPED_SAMPLER_SLOT: u32 = 12;
const CLAMPED_SAMPLER_WORDS: [u32; 4] = [0x30, 0x00ff_f000, 0x0a50_0000, 0];
const WRAPPING_SAMPLER_WORDS: [u32; 4] = [0, 0x00ff_f000, 0x0a50_0000, 0];
// Audited inline 2D red sample. X and Y clamp to the built-in opaque-white
// border. Word 3 has no adjustment bits or border table index.
const OPAQUE_WHITE_SAMPLER: [u32; 4] = [0xb6, 0x00ff_f000, 0x0a50_0000, 0x8000_0000];
const MESH_PIXEL_SHA: [u8; 32] = [
    0x55, 0x88, 0x08, 0x2f, 0xc1, 0x1b, 0xfe, 0xf2, 0xa3, 0xca, 0xb7, 0x6a, 0x9e, 0x72, 0xf1, 0x9e,
    0xe2, 0x10, 0xa3, 0xcb, 0x98, 0x15, 0x55, 0x36, 0xf2, 0xff, 0xb2, 0x2d, 0xa9, 0x8c, 0xe1, 0xf6,
];

/// Captured inputs for the audited mesh pixel shader. `frame`
/// is the 0x90-byte block selected by the pointer at PS SRT+0x40. `materials` holds
/// the 0x130-byte records selected by the V# at PS SRT+0. `sampler_table`
/// is the 128-entry, 16-byte-stride buffer selected by the V# at PS s[0:1]+0.
/// The caller must verify these guest bindings and submit the same bytes to the
/// native shader. Only the sampler entries can justify an adjusted-sample rewrite.
/// Callers submitting geometry must validate its alternate packed attribute reads
/// when a material row sets bit 6.
pub struct MeshSamplerInputs<'a> {
    pub frame: &'a [u8],
    pub materials: &'a [u8],
    pub sampler_table: &'a [u8],
}

pub(super) enum MeshSamplerProof {
    Mesh,
    C939,
    Fe36,
}

impl MeshSamplerProof {
    pub(super) fn fe36(code: &[u32], samplers: &[u8]) -> Result<Self, String> {
        const SHA: [u8; 32] = [
            0x28, 0xe0, 0x58, 0x39, 0x85, 0x99, 0x87, 0x51, 0x89, 0x38, 0xe9, 0x4e, 0x40, 0x33,
            0xcf, 0xe3, 0x0c, 0x01, 0x91, 0x0b, 0x5f, 0x03, 0x2d, 0xb6, 0x4b, 0x1a, 0x87, 0x19,
            0x7e, 0xcb, 0x76, 0x2b,
        ];
        let mut hash = Sha256::new();
        for word in code {
            hash.update(word.to_le_bytes());
        }
        if code.len() != 3348 || <[u8; 32]>::from(hash.finalize()) != SHA {
            return Err("unsupported PSFE36 identity".into());
        }
        if samplers.len() != 128 * 16 {
            return Err("PSFE36 sampler V# differs from the checked table extent".into());
        }
        for (slot, address_modes) in [(0x4b, 0x400), (0x50, 0x7b6), (0x52, 0x400)] {
            let expected = [address_modes, 0x00ff_f000, 0x0af0_0000, 0];
            let actual = std::array::from_fn(|i| word(samplers, slot * 16 + i * 4));
            if actual != expected {
                return Err(format!("PSFE36 sampler {slot:#x} differs from captured S#"));
            }
        }
        Ok(Self::Fe36)
    }

    pub(super) fn c939(samplers: &[u8]) -> Result<Self, String> {
        const MEASURED: [u8; 16] = [0, 4, 0, 0, 0, 0xf0, 0xff, 0, 0, 0, 0xf0, 0x0a, 0, 0, 0, 0];
        for slot in [0x4b, 0x52] {
            if samplers.get(slot * 16..slot * 16 + 16) != Some(&MEASURED) {
                return Err(format!("C939 sampler {slot:#x} differs from captured S#"));
            }
        }
        Ok(Self::C939)
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

impl MeshSamplerProof {
    pub(super) fn new(code: &[u32], inputs: &MeshSamplerInputs<'_>) -> Result<Self, String> {
        let mut digest = Sha256::new();
        for instruction in code {
            digest.update(instruction.to_le_bytes());
        }
        if code.len() != 772 || <[u8; 32]>::from(digest.finalize()) != MESH_PIXEL_SHA {
            return Err("unsupported mesh pixel shader for adjusted sampler proof".into());
        }
        if inputs.frame.len() != 0x90 || inputs.sampler_table.len() != 128 * 16 {
            return Err("incomplete frame, material or sampler table in mesh sampler proof".into());
        }
        let count = word(inputs.frame, 0) as usize;
        let start = word(inputs.frame, 0x78) as usize;
        let end = word(inputs.frame, 0x7c) as usize;
        if !(1..=MESH_MAX_MATERIAL_RECORDS).contains(&count)
            || inputs.materials.len() != count * MATERIAL_STRIDE
            || start >= end
            || end > count
        {
            return Err("mesh sampler material loop exceeds its captured rows".into());
        }
        // The exact program initializes s36/s37 from frame+0x78/+0x7c and checks s36 < s37
        // at +0xb8. s26 = s36 + 1 may replace s25 only after checking s26 < frame[0] at
        // +0x20c. The back edge advances s36 to s25 + 1. Every current and lookahead
        // record is therefore in the captured rows on both alpha and RGBA paths.
        let mut uses_clamped_sampler = false;
        let mut uses_wrapping_sampler = false;
        for row in inputs.materials.chunks_exact(MATERIAL_STRIDE) {
            let flags = word(row, 0x50);
            if flags & !MESH_MATERIAL_FLAG_MASK != 0 {
                return Err("mesh sampler material flags enable an unsupported shader path".into());
            }
            match (flags, word(row, 0x58)) {
                (flags, SAMPLER_SLOT) if flags & CLAMPED_MATERIAL_FLAGS == 0 => {}
                (CLAMPED_MATERIAL_FLAGS, CLAMPED_SAMPLER_SLOT) => uses_clamped_sampler = true,
                (0x1c, 0) => uses_wrapping_sampler = true,
                _ => {
                    return Err(
                        "mesh sampler material must select slot 11 or a captured slot 0 or 12 profile"
                            .into(),
                    );
                }
            }
        }
        let sampler = |slot| {
            let base = slot as usize * 16;
            std::array::from_fn(|i| word(inputs.sampler_table, base + i * 4))
        };
        if sampler(SAMPLER_SLOT) != SAMPLER_WORDS {
            return Err("mesh sampler slot 11 does not match the verified descriptor".into());
        }
        // Bit 3 is ignored by the shader. The measured row uses a different
        // address mode, which the sample lowering carries through unchanged.
        if uses_clamped_sampler && sampler(CLAMPED_SAMPLER_SLOT) != CLAMPED_SAMPLER_WORDS {
            return Err("mesh sampler slot 12 does not match the verified descriptor".into());
        }
        if uses_wrapping_sampler && sampler(0) != WRAPPING_SAMPLER_WORDS {
            return Err("mesh sampler slot 0 does not match the verified descriptor".into());
        }
        Ok(Self::Mesh)
    }

    fn zero_load(&self, dword: usize, inst: &Inst) -> Option<usize> {
        if matches!(self, Self::Fe36) {
            return match (dword * 4, inst.w) {
                (0x130, [0xf428_0706, 0xfa00_0520]) => Some(31),
                (0x2d4, [0xf428_0e06, 0xfa00_04b0]) => Some(59),
                (0x13c8, [0xf428_1506, 0xfa00_0500]) => Some(87),
                (0x1a88, [0xf428_0306, 0xfa00_0500]) => Some(15),
                _ => None,
            };
        }
        if matches!(self, Self::C939) {
            return match (dword * 4, inst.w) {
                (0x9c, [0xf428_0e06, 0xfa00_0520]) => Some(59),
                (0x1090, [0xf428_0306, 0xfa00_04b0]) => Some(15),
                _ => None,
            };
        }
        // s[16:19] is loaded from the global V# at +0x24 and remains that V# throughout.
        // Loads at +0x2e4 and +0x3e8 produce the selected record's sampler index. The
        // three sites below shift that index by four and read the four S# words. Still
        // require the CFG to carry each read and its wait to the consuming sample.
        match (dword * 4, inst.w) {
            (0x304 | 0x510, [0xf428_0208, 0xd400_0000]) => Some(11),
            (0x548, [0xf428_0308, 0xd400_0000]) => Some(15),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SamplerFacts {
    constants: [Option<u32>; SGPRS],
    pending_loads: u128,
    pending_zero_loads: u128,
}

impl SamplerFacts {
    const ENTRY: Self = Self {
        constants: [None; SGPRS],
        pending_loads: 0,
        pending_zero_loads: 0,
    };

    fn source(&self, inst: &Inst, code: u32) -> Option<u32> {
        match code {
            0..=103 => self.constants[code as usize],
            128..=192 => Some(code - 128),
            193..=208 => Some(192u32.wrapping_sub(code)),
            SRC_LITERAL => inst.literal,
            _ => None,
        }
    }

    fn write(&mut self, register: usize, value: Option<u32>) {
        if let Some(slot) = self.constants.get_mut(register) {
            *slot = value.filter(|_| self.pending_loads & (1 << register) == 0);
            self.pending_zero_loads &= !(1 << register);
        }
    }

    fn invalidate(&mut self, start: usize, width: usize) {
        for register in start..start + width {
            self.write(register, None);
        }
    }

    fn join(&mut self, other: &Self) -> bool {
        let pending = self.pending_loads | other.pending_loads;
        let pending_zero = self.pending_zero_loads & other.pending_zero_loads;
        let mut changed = self.pending_loads != pending || self.pending_zero_loads != pending_zero;
        self.pending_loads = pending;
        self.pending_zero_loads = pending_zero;
        for (own, incoming) in self.constants.iter_mut().zip(other.constants) {
            if own.is_some() && *own != incoming {
                changed = true;
                *own = None;
            }
        }
        changed
    }

    fn forget_constants(&mut self) {
        self.constants.fill(None);
        self.pending_zero_loads = 0;
    }

    fn step(
        &mut self,
        inst: &Inst,
        offset: usize,
        mesh: Option<&MeshSamplerProof>,
    ) -> Result<(), String> {
        let dst = || inst.get("sdst") as usize;
        match (inst.format, inst.op) {
            (Format::Sop1, 3) => {
                self.write(dst(), self.source(inst, inst.get("ssrc0")));
            }
            (Format::Sop1, 4) => {
                let source = inst.get("ssrc0");
                let low = self.source(inst, source);
                let high = match source {
                    0..=103 if source.is_multiple_of(2) => self.source(inst, source + 1),
                    128..=208 | SRC_LITERAL => low.map(|value| (value as i32 >> 31) as u32),
                    _ => None,
                };
                if dst().is_multiple_of(2) {
                    self.write(dst(), low);
                    self.write(dst() + 1, high);
                } else {
                    self.forget_constants();
                }
            }
            (Format::Sop1, 0xb) => {
                self.write(
                    dst(),
                    self.source(inst, inst.get("ssrc0")).map(u32::reverse_bits),
                );
            }
            (Format::Sop1, 0x8) => {
                if !dst().is_multiple_of(2) {
                    return Err("unaligned scalar NOT pair in adjusted image shader".into());
                }
                self.invalidate(dst(), 2);
            }
            // WQM, first-set-bit search, and single-DWORD saveexec destinations.
            (Format::Sop1, 0x9 | 0x14 | 0x3c) => self.invalidate(dst(), 1),
            // WQM, quadmask, and saveexec destinations that span a register pair.
            (Format::Sop1, 0xa | 0x24 | 0x2d | 0x37) => self.invalidate(dst(), 2),
            (Format::Sopk, 0) => self.write(dst(), Some(inst.get("simm16") as i16 as i32 as u32)),
            (Format::Sopk, 0x9 | 0xa) => {} // s_cmpk_{eq,lg}_u32 write only SCC.
            (Format::Sopk, 0x10) => self.invalidate(dst(), 1), // s_mulk_i32 in-place destination
            (Format::Sop2, 0x25) => {
                // S_BFM_B64 uses 32-bit bit count and bit offset sources.
                let length = self.source(inst, inst.get("ssrc0"));
                let offset = self.source(inst, inst.get("ssrc1"));
                let bits = length
                    .zip(offset)
                    .map(|(n, off)| ((1u64 << (n & 63)) - 1) << (off & 63));
                if dst().is_multiple_of(2) {
                    self.write(dst(), bits.map(|n| n as u32));
                    self.write(dst() + 1, bits.map(|n| (n >> 32) as u32));
                } else {
                    self.forget_constants();
                }
            }
            (Format::Sop2, 0xb | 0xf | 0x11 | 0x13 | 0x15 | 0x1f | 0x21 | 0x23 | 0x29) => {
                self.invalidate(dst(), 2);
            }
            (
                Format::Sop2,
                0 | 1 | 2 | 3 | 0xa | 0xe | 0x10 | 0x12 | 0x1e | 0x20 | 0x22 | 0x24 | 0x26,
            ) => {
                let left = self.source(inst, inst.get("ssrc0"));
                let right = self.source(inst, inst.get("ssrc1"));
                let value = match (inst.op, left, right) {
                    (0xa, _, _) if left == right => left, // Either SCC outcome gives the same value.
                    (0xe, Some(0), _) | (0xe, _, Some(0)) => Some(0),
                    (0 | 2, Some(a), Some(b)) => Some(a.wrapping_add(b)),
                    (1 | 3, Some(a), Some(b)) => Some(a.wrapping_sub(b)),
                    (0xe, Some(a), Some(b)) => Some(a & b),
                    (0x10, Some(a), Some(b)) => Some(a | b),
                    (0x12, Some(a), Some(b)) => Some(a ^ b),
                    (0x1e, Some(a), Some(b)) => Some(a.wrapping_shl(b)),
                    (0x20, Some(a), Some(b)) => Some(a.wrapping_shr(b)),
                    (0x22, Some(a), Some(b)) => Some((a as i32).wrapping_shr(b) as u32),
                    (0x24, Some(a), Some(b)) => Some(((1u32 << (a & 31)) - 1) << (b & 31)),
                    (0x26, Some(a), Some(b)) => Some(a.wrapping_mul(b)),
                    _ => None,
                };
                self.write(dst(), value);
            }
            (Format::Smem, 0..=4 | 8..=12) => {
                let start = inst.get("sdata") as usize;
                let width = 1 << (inst.op & 7);
                if !start.is_multiple_of(width.min(4)) || start + width > 128 {
                    return Err(
                        "unaligned scalar register destination in adjusted image shader".into(),
                    );
                }
                self.invalidate(start, width);
                if let Some(register) = mesh.and_then(|proof| proof.zero_load(offset, inst))
                    && self.pending_loads & (1 << register) == 0
                {
                    self.pending_zero_loads |= 1 << register;
                }
                self.pending_loads |= ((1u128 << width) - 1) << start;
            }
            (Format::Sopp, 0xc) => {
                if inst.get("simm16") >> 8 & 0x3f == 0 {
                    self.pending_loads = 0;
                    for register in [11, 15, 31, 59, 87] {
                        if self.pending_zero_loads & (1 << register) != 0 {
                            self.write(register, Some(0));
                        }
                    }
                }
            }
            (Format::Sopp, 0 | 1 | 0x20) | (Format::Sopc, 0..=0xd | 0x12 | 0x13) => {}
            (Format::Sopp, _) if is_branch(inst) => {}
            (Format::Vopc, _) if matches!(inst.ext, Ext::Sdwa(_)) && inst.ext_get("sd") == 1 => {
                self.invalidate(inst.ext_get("sdst") as usize, 2);
            }
            (Format::Vop1, 2) => self.invalidate(inst.get("vdst") as usize, 1), // v_readfirstlane_b32
            // These conversions and floating-point operations write only VGPRs.
            // The sampler facts survive V_EXP, V_LOG, V_BFI and V_FMA in C222.
            (Format::Vop1, 1 | 6 | 0xb | 0x11 | 0x20 | 0x24 | 0x25 | 0x27 | 0x2a | 0x2e | 0x33 | 0x35 | 0x36)
            | (Format::Vop3, 0x101 | 0x14a | 0x14b | super::V_MAC_F32_E64 | super::V_MAD_F32 | 0x157)
            | (Format::Vop3p, 0x20) => {}
            (Format::Sop2, 0x27 | 0x31)
                if matches!(mesh, Some(MeshSamplerProof::C939 | MeshSamplerProof::Fe36)) =>
            {
                self.write(dst(), None);
            }
            (Format::Vop1, 7 | 8 | 0x12 | 0x13 | 0x21)
            | (Format::Vop3, 0x12f | 0x148 | 0x36f | 0x371)
                if matches!(mesh, Some(MeshSamplerProof::C939 | MeshSamplerProof::Fe36)) => {}

            (Format::Sop2, 0x17) if matches!(mesh, Some(MeshSamplerProof::Fe36)) => {
                self.invalidate(dst(), 2);
            }
            (Format::Sop2, 0x2f | 0x32) if matches!(mesh, Some(MeshSamplerProof::Fe36)) => {
                self.write(dst(), None);
            }
            (Format::Vop1, 5 | 0xd | 0x14) | (Format::Vop3, 0x151 | 0x154 | 0x372)
                if matches!(mesh, Some(MeshSamplerProof::Fe36)) => {}

            (Format::Mubuf, 0xc..=0xf) => {} // DWORD loads write only VGPRs.
            (Format::Exp | Format::Vintrp | Format::Vop2 | Format::Vopc | Format::Mimg, _) => {}
            (Format::Vop1 | Format::Vop3 | Format::Vop3p | Format::Sop2, _) => {
                // These families can write SGPRs. Forget all constants when their destination
                // or width is not known here.
                self.forget_constants();
            }
            _ => {
                return Err(format!(
                    "cannot prove image_sample_a sampler through {:?} opcode {:#x} at {:#x}",
                    inst.format,
                    inst.op,
                    offset * 4
                ));
            }
        }
        Ok(())
    }
}

/// Require zero word 3 or the audited inline opaque-white sampler on every path.
/// Neither inline loads nor indexed table loads provide a constant without checking storage.
pub(super) fn checked_sample_a_sites(
    insts: &[(usize, Inst)],
    mesh: Option<&MeshSamplerProof>,
) -> Result<usize, String> {
    let samples: Vec<_> = insts
        .iter()
        .enumerate()
        .filter(|(_, (_, inst))| is_sample_a(inst))
        .collect();
    if samples.is_empty() {
        return Ok(0);
    }

    let mut incoming = vec![None; insts.len()];
    incoming[0] = Some(SamplerFacts::ENTRY);
    let mut pending = VecDeque::from([0]);
    while let Some(index) = pending.pop_front() {
        let (offset, inst) = &insts[index];
        let mut state = incoming[index].expect("queued sampler state");
        state.step(inst, *offset, mesh)?;
        let mut enqueue = |next: usize| match &mut incoming[next] {
            Some(prior) => {
                if prior.join(&state) {
                    pending.push_back(next);
                }
            }
            slot @ None => {
                *slot = Some(state);
                pending.push_back(next);
            }
        };
        if is_branch(inst) {
            let target = *offset as isize + 1 + inst.get("simm16") as i16 as isize;
            let next = insts
                .binary_search_by_key(&(target as usize), |(offset, _)| *offset)
                .map_err(|_| {
                    format!("invalid adjusted image shader branch at {:#x}", offset * 4)
                })?;
            enqueue(next);
        }
        if (inst.format != Format::Sopp || !matches!(inst.op, 1 | 2)) && index + 1 < insts.len() {
            enqueue(index + 1);
        }
    }

    for &(index, (offset, inst)) in &samples {
        let valid_coordinates = match (inst.w[0] & 2, inst.nsa.as_slice()) {
            (0, []) => true,
            (2, [coordinate]) => {
                let array = matches!(mesh, Some(MeshSamplerProof::Fe36)) && inst.w[0] & 0x20 != 0;
                *coordinate
                    <= if array {
                        u16::MAX.into()
                    } else {
                        u8::MAX.into()
                    }
            }
            _ => false,
        };
        let sample_form = if matches!(mesh, Some(MeshSamplerProof::Fe36)) {
            matches!(inst.w[0] & !((0xf << 8) | 2), 0xf080_0009 | 0xf080_0029)
        } else if matches!(mesh, Some(MeshSamplerProof::C939)) {
            matches!(inst.w[0] & !(0xf << 8), 0xf080_0009 | 0xf080_0029)
        } else {
            inst.w[0] & !((0xf << 8) | 2) == SAMPLE_2D | 1
        };
        if !sample_form
            || !valid_coordinates
            || inst.get("dmask") == 0
            || inst.get("a16") != 0
            || inst.get("d16") != 0
        {
            return Err(format!(
                "unsupported image_sample_a form at {:#x}",
                offset * 4
            ));
        }
        let base = inst.get("ssamp") as usize * 4;
        let supported = incoming[index]
            .as_ref()
            .and_then(|state| state.constants.get(base..base + 4))
            .is_some_and(|words| {
                words[3] == Some(0)
                    || (inst.get("dmask") == 1
                        && words == OPAQUE_WHITE_SAMPLER.map(Some).as_slice())
            });
        if !supported {
            return Err(format!(
                "image_sample_a at {:#x} requires proven zero sampler word 3 (s{}) or the audited opaque-white sampler",
                offset * 4,
                base + 3
            ));
        }
    }
    Ok(samples.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::rdna2::{lower, verify};

    const RED: [u32; 2] = [0xf080_0109, 0x00c3_0606];
    const END: u32 = 0xbf81_0000;

    #[test]
    fn tracks_sampler_pair_across_audited_vector_math() {
        let literal_pair = [0xbe9a_04ff, 0x0af0_0000]; // s_mov_b64 s[26:27], 0x0af00000
        let vector_math = [
            0x7e10_5423, // v_rcp_f32 v8, s35
            0x7e12_4909, // v_floor_f32 v9, v9
            0x7e2c_5d08, // v_rsq_f32 v22, v8
            0x7e14_4f0a, // v_log_f32 v10, v10
            0x7e2a_4b0a, // v_exp_f32 v21, v10
            0xd54a_0021, 0x04a6_42ff, 0x8000_0000, // v_bfi_b32 v33
            0xd54b_8021, 0x03c2_42f0, // v_fma_f32 v33, 0.5, v33, 0.5 clamp
            0xd557_0019,
            0x03ce_0ef2, // v_med3_f32 v25, 1.0, v7, -1.0
            0xcc20_081e,
            0x8a02_186a, // v_fma_mix_f32 v30, vcc_lo, v12, -0
        ];
        let code = [literal_pair.as_slice(), &vector_math, &RED, &[END]].concat();
        let native = lower(&code).unwrap();
        assert_eq!(native.image_sample_adjustments, 1);
        verify(&code, &native).unwrap();

        let copy_pair = 0xbe9a_0404; // s_mov_b64 s[26:27], s[4:5]
        let unknown_high = [0xbe84_0380, copy_pair]; // s4 = 0, s5 unknown
        let nonzero_high = [0xbe84_0380, 0xbe85_0381, copy_pair]; // s4 = 0, s5 = 1
        for replacement in [&unknown_high[..], &nonzero_high] {
            let code = [
                literal_pair.as_slice(),
                replacement,
                &vector_math,
                &RED,
                &[END],
            ]
            .concat();
            assert!(
                lower(&code)
                    .err()
                    .unwrap()
                    .contains("requires proven zero sampler word 3")
            );
        }
    }

    fn white_sample_setup() -> [u32; 7] {
        [
            0xbe9a_03ff,
            0x0a50_0000, // s_mov_b32 s26, 0x0a500000
            0xd541_0007,
            0x01aa_0e15, // v_mad_f32 v7, s21, v7, vcc_lo
            0xb018_00b6, // s_movk_i32 s24, 0xb6
            0x9219_8c8c, // s_bfm_b32 s25, 12, 12
            0xbe9b_0b81, // s_brev_b32 s27, 1
        ]
    }

    #[test]
    fn preserves_proved_opaque_white_border() {
        let setup = white_sample_setup();
        let code = [setup.as_slice(), &RED, &[END]].concat();
        let mut native = lower(&code).unwrap();
        assert_eq!(native.image_sample_adjustments, 1);
        let site = native
            .code
            .windows(4)
            .position(|site| site == [setup[6], RED[0] & !1, RED[1], END])
            .unwrap();
        verify(&code, &native).unwrap();
        native.code[site] ^= 1;
        assert!(verify(&code, &native).is_err());
    }

    #[test]
    fn scalar_not_invalidates_sampler_pair_and_retains_the_original_instruction() {
        let setup = white_sample_setup();
        let not = [0xbe9a_0800]; // s_not_b64 s[26:27], s[0:1]
        let before = [setup.as_slice(), &not, &RED, &[END]].concat();
        assert!(
            lower(&before)
                .err()
                .expect("scalar not must invalidate the sampler proof")
                .contains("requires proven zero sampler word 3")
        );

        let after = [setup.as_slice(), &RED, &not, &[END]].concat();
        let native = lower(&after).unwrap();
        assert!(
            native
                .code
                .windows(4)
                .any(|site| site == [RED[0] & !1, RED[1], not[0], END])
        );
        verify(&after, &native).unwrap();

        let unaligned = [setup.as_slice(), &RED, &[not[0] ^ 0x10000], &[END]].concat();
        assert!(lower(&unaligned).is_err());
    }

    #[test]
    fn tracks_sampler_words_through_compare_masks_and_buffer_loads() {
        let setup = white_sample_setup();
        let instructions = [
            0xb49b_0001, // s_cmpk_eq_u32 s27, 1
            0xb51b_0001, // s_cmpk_lg_u32 s27, 1
            0xe030_1000, 0x8001_0102, // buffer_load_dword
            0xe034_1000, 0x8001_0402, // buffer_load_dwordx2
            0xe03c_1000, 0x8001_0402, // buffer_load_dwordx3
            0xe038_1000, 0x8001_0402, // buffer_load_dwordx4
            0xbe80_0904, // s_wqm_b32 s0, s4
            0xbe80_1404, // s_ff1_i32_b64 s0, s[4:5]
            0xbe80_2d04, // s_quadmask_b64 s[0:1], s[4:5]
            0xbe80_3704, // s_andn1_saveexec_b64 s[0:1], s[4:5]
            0xbe80_3c04, // s_and_saveexec_b32 s0, s4
            0xb800_0003, // s_mulk_i32 s0, 3
        ];
        let code = [setup.as_slice(), &instructions, &RED, &[END]].concat();
        let native = lower(&code).unwrap();
        verify(&code, &native).unwrap();
        assert_eq!(native.image_sample_adjustments, 1);

        for scalar_write in [
            0xbe9b_0904, 0xbe9b_1404, 0xbe9a_2d04, 0xbe9a_3704, 0xbe9b_3c04, 0xb81b_0003,
        ] {
            let code = [setup.as_slice(), &[scalar_write], &RED, &[END]].concat();
            let error = lower(&code)
                .err()
                .expect("scalar write must invalidate the sampler proof");
            assert!(error.contains("requires proven zero sampler word 3"));
        }
    }

    #[test]
    fn preserves_each_nonzero_sample_component_mask_with_zero_adjustment() {
        let zero_fourth_word = [0xbe9b_0380]; // s_mov_b32 s27, 0
        for mask in 0..=15 {
            let sample = [(RED[0] & !(0xf << 8)) | (mask << 8), RED[1]];
            let code = [&zero_fourth_word[..], &sample, &[END]].concat();
            if mask == 0 {
                assert!(lower(&code).is_err());
                continue;
            }
            let native = lower(&code).unwrap();
            verify(&code, &native).unwrap();
            assert_eq!(native.image_sample_adjustments, 1);
            assert_eq!(&native.code[1..3], &[sample[0] & !1, sample[1]]);
        }
    }

    #[test]
    fn preserves_the_exact_second_vgpr_of_a_nonsequential_2d_sample() {
        let sample = [0xf080_070b, 0x0229_0506, 0x0000_000f];
        let zero_fourth_word = [0xbec7_0380]; // s_mov_b32 s71, 0
        let code = [&zero_fourth_word[..], &sample, &[END]].concat();
        let native = lower(&code).unwrap();
        verify(&code, &native).unwrap();
        assert_eq!(&native.code[1..4], &[sample[0] & !1, sample[1], sample[2]]);

        let extra_coordinate = [sample[0], sample[1], sample[2] | (3 << 8)];
        let code = [&zero_fourth_word[..], &extra_coordinate, &[END]].concat();
        assert!(lower(&code).is_err());
    }

    #[test]
    fn requires_all_four_words_and_the_audited_red_form() {
        let setup = white_sample_setup();
        for (offset, wrong) in [
            (1, 0x0a50_0001), // different LOD bias
            (4, 0xb018_00b2), // different X clamp
            (5, 0x9219_8b8c), // different bitfield offset
            (6, 0xbe9b_0b00), // s0 is unproven user data
            (6, 0xbe9b_0b83), // reverse_bits(3) selects a custom border table
        ] {
            let mut changed = setup;
            changed[offset] = wrong;
            let code = [changed.as_slice(), &RED, &[END]].concat();
            assert!(
                lower(&code).is_err(),
                "accepted changed sampler word at {offset}"
            );
        }
        let table = [0xbe9b_03ff, 0x8000_0001];
        let code = [&setup[..6], &table, &RED, &[END]].concat();
        assert!(lower(&code).is_err(), "accepted nonzero border table index");

        let alternate_path = [0xbf84_0001, setup[4]]; // One path skips setting s24.
        let code = [&setup[..4], &alternate_path, &setup[5..], &RED, &[END]].concat();
        assert!(
            lower(&code).is_err(),
            "accepted branch-dependent clamp settings"
        );

        for sample in [[RED[0] | 0x800, RED[1]], [RED[0] | 0x20, RED[1]]] {
            let code = [setup.as_slice(), &sample, &[END]].concat();
            assert!(
                lower(&code).is_err(),
                "accepted an unproved mask or dimension"
            );
        }
    }

    #[test]
    #[ignore = "requires the private captured PS3A0B shader"]
    fn lowers_authentic_3a0b_opaque_white_prefix() {
        let path = std::env::var_os("AMD_DIRECT_3A0B_SHADER").unwrap();
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), 1036 * 4);
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "1e4ed820a75f1bce8f92fad2f4b8b90520d758cd4aa0b2ce09c9f25c65bd2049"
        );
        let words = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        // Both original branch arms reconverge at +0x1bc. The unrelated
        // global sampler loads and array forms are outside this fixture.
        let mut prefix = words[..0x1bc / 4].to_vec();
        prefix.push(END);
        let native = lower(&prefix).unwrap();
        assert_eq!(native.image_sample_adjustments, 1);
        assert!(
            native
                .code
                .windows(2)
                .any(|site| site == [RED[0] & !1, RED[1]])
        );
        assert!(native.code.contains(&0xbe9b_0b81));
        verify(&prefix, &native).unwrap();
        assert!(
            lower(&words).is_err(),
            "arbitrary global sampler proofs remain required"
        );
    }

    #[test]
    fn checked_table_load_needs_exact_operands_path_and_wait() {
        let read = crate::isa::decode_one(&[0xf428_0208, 0xd400_0000], 0).unwrap();
        let wait = crate::isa::decode_one(&[0xbf8c_c07f], 0).unwrap();
        let proof = Some(&MeshSamplerProof::Mesh);

        let mut exact = SamplerFacts::ENTRY;
        exact.step(&read, 0x304 / 4, proof).unwrap();
        assert_eq!(exact.constants[11], None);
        exact.step(&wait, 0x314 / 4, proof).unwrap();
        assert_eq!(exact.constants[11], Some(0));

        let mut bypassed = SamplerFacts::ENTRY;
        bypassed.step(&read, 0x304 / 4, proof).unwrap();
        assert!(bypassed.join(&SamplerFacts::ENTRY));
        bypassed.step(&wait, 0x314 / 4, proof).unwrap();
        assert_eq!(bypassed.constants[11], None);

        for (offset, read) in [
            (0x300, read),
            (
                0x304,
                crate::isa::decode_one(&[0xf428_0209, 0xd400_0000], 0).unwrap(),
            ),
        ] {
            let mut wrong = SamplerFacts::ENTRY;
            wrong.step(&read, offset / 4, proof).unwrap();
            wrong.step(&wait, 0x314 / 4, proof).unwrap();
            assert_eq!(wrong.constants[11], None);
        }
    }
}
