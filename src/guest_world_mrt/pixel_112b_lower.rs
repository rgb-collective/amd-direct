//! Instruction lowering for the captured PS112B program.

use super::super::{Format, code_digest, program_insts, rdna2, require};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 5340;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 85;
const SOURCE_SHA: &str = "e952481c91a8508187a1d56c711e7165b1d5657f968dc67ae516926e22da10fb";
const NATIVE_SHA: &str = "e807612c835f732912507c1e49f30a9b340e56dc9c9a163f9cb3da73825f33c0";
const BIASED_SAMPLE: usize = 0x118 / 4;
const NON_SEQUENTIAL_SAMPLE: usize = 0x1f38 / 4;

/// The bound samplers and reachable images must be verified before submission.
pub(super) fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PS112B identity",
    )?;
    let (instructions, complete) = program_insts(text);
    let adjusted = instructions
        .iter()
        .filter(|(_, inst)| inst.format == Format::Mimg && matches!(inst.op, 0xa0 | 0xa5));
    require(
        complete
            && adjusted.clone().count() == 34
            && adjusted.clone().all(|(_, inst)| inst.w[0] & 1 != 0)
            && adjusted.clone().all(|(offset, inst)| match inst.op {
                0xa0 if *offset == NON_SEQUENTIAL_SAMPLE => inst.nsa == [0x0000_1606],
                0xa0 => inst.nsa.is_empty(),
                0xa5 => {
                    *offset == BIASED_SAMPLE
                        && inst.w == [0xf094_010b, 0x01e3_0505]
                        && inst.nsa == [0x0000_2423]
                }
                _ => false,
            })
            && adjusted.clone().any(|(offset, _)| *offset == BIASED_SAMPLE)
            && adjusted
                .clone()
                .any(|(offset, _)| *offset == NON_SEQUENTIAL_SAMPLE),
        "PS112B image sample adjustment sites differ",
    )?;
    // The biased instruction reads the inline sampler with a zero fourth word.
    // Preserve the opcode, bias and coordinate registers at every sample site.
    let mut source = text.to_vec();
    for (offset, _) in adjusted {
        source[*offset] &= !1;
    }
    let native = rdna2::lower(&source)?;
    rdna2::verify(&source, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
        ) == (7340, NATIVE_VGPRS, 795, 154)
            && native.image_sample_adjustments == 0
            && native.pc_relocs == 0
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS112B lowering differs from the recorded program",
    )?;
    Ok(native.code)
}
