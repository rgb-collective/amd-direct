//! Authenticated instruction lowering for the original PS3716 program.

use super::super::{Format, code_digest, program_insts, rdna2, require};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 5704;
const NATIVE_VGPRS: u32 = 85;
const SOURCE_SHA: &str = "5d5ad1e47b683f2194f8aa32c90ad4930714a38a34433680fd33824b38b6f8a6";
const NATIVE_SHA: &str = "aa52cbafa5c33c9c383b5988084c52981ab3ebee7f174210517a1def0cc33417";
const BIASED_SAMPLE: usize = 0x118 / 4;
const ABSOLUTE_MOVE: usize = 0x4f80 / 4;
const NON_SEQUENTIAL_ADDRESSES: [(usize, u32); 1] = [(0x209c, 0x0000_1606)];

/// Produces the audited instruction image. The caller must authenticate all
/// reached resource views and prove a zero fourth word for each selected S#.
/// The authenticated single-sample raster supplies zero ancillary adjustment.
pub(super) fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PS3716 identity",
    )?;
    let (instructions, complete) = program_insts(text);
    let samples = instructions
        .iter()
        .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0);
    require(
        complete
            && samples.clone().count() == 34
            && samples.clone().all(|(_, inst)| inst.w[0] & 1 != 0)
            && samples
                .clone()
                .filter(|(_, inst)| !inst.nsa.is_empty())
                .map(|(offset, inst)| (offset * 4, inst.nsa.as_slice()))
                .eq(NON_SEQUENTIAL_ADDRESSES
                    .iter()
                    .map(|(offset, word)| (*offset, std::slice::from_ref(word)))),
        "PS3716 image sample adjustment sites differ",
    )?;
    require(
        instructions.iter().any(|(offset, inst)| {
            *offset == BIASED_SAMPLE
                && inst.format == Format::Mimg
                && inst.op == 0xa5
                && inst.w == [0xf094_010b, 0x0243_0505]
                && inst.nsa == [0x0000_2423]
        }) && text[ABSOLUTE_MOVE..ABSOLUTE_MOVE + 2] == [0x7e32_02f9, 0x0026_061b],
        "PS3716 biased sample or absolute move differs",
    )?;
    let mut source = text.to_vec();
    for (offset, _) in samples {
        source[*offset] &= !1;
    }
    // The biased sample uses the inline zero sampler fourth word (s75). Preserve
    // its bias and both nonsequential coordinates.
    source[BIASED_SAMPLE] &= !1;
    // The full-DWORD SDWA absolute move clears only the source sign bit.
    source[ABSOLUTE_MOVE..ABSOLUTE_MOVE + 2].copy_from_slice(&[0x3632_36ff, 0x7fff_ffff]);
    let native = rdna2::lower(&source)?;
    rdna2::verify(&source, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.image_sample_adjustments,
            native.pc_relocs,
        ) == (7832, NATIVE_VGPRS, 832, 163, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS3716 lowering differs from the audited program",
    )?;
    Ok(native.code)
}
