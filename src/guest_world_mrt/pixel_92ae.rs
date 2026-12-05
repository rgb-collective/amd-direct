//! Exact no-adjustment lowering for the captured PS92AE and PSC957 stages.

use super::{Format, code_digest, program_insts, rdna2, require};

const SOURCE_SHA: &str = "3bf7a10e3d8d696c00bc0fb1bfd240ec238dc8bd54e35af7ddf0dc532a2919dd";
const NATIVE_SHA: &str = "233178d2bacbea9a112c8126e0c459f5caa55cb19272796f493751d5f607edb1";
const C957_SOURCE_SHA: &str = "1261a69eb66316b27f73776bdb85dbe05321339519424decb854b06544cc067c";
const C957_NATIVE_SHA: &str = "c0c8a0d7416a1adc0d814aad211016d5dee29e601a0123eb3236192f77afd82d";
pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1360;

#[derive(Clone, Copy)]
enum Program {
    Ps92ae,
    PsC957,
}

const SAMPLES: [(usize, [u32; 2]); 7] = [
    (0xf4, [0xf080_0109, 0x00c3_080a]),
    (0x23c, [0xf080_0f09, 0x0165_050f]),
    (0x4b4, [0xf080_0729, 0x01c5_0909]),
    (0x538, [0xf080_0309, 0x01c5_050f]),
    (0x878, [0xf080_0f09, 0x01c5_0909]),
    (0xbb8, [0xf080_0709, 0x00e5_0c0f]),
    (0xe30, [0xf080_0309, 0x0167_050f]),
];
const SAMPLER_WORD3: [(usize, u32, u32); 4] = [
    (0xec, 0x881b_6aff, 0x881b_80ff),
    (0x22c, 0x882f_082f, 0x882f_802f),
    (0x288, 0x883b_083f, 0x883b_803f),
    (0xb0c, 0x881f_081f, 0x881f_801f),
];

/// The caller must prove the captured one-sample ancillary state, all live sampler
/// rows, and the reached shader resources before submitting this program.
fn lower(text: &[u32], program: Program) -> Result<Vec<u32>, String> {
    let (source_sha, native_sha) = match program {
        Program::Ps92ae => (SOURCE_SHA, NATIVE_SHA),
        Program::PsC957 => (C957_SOURCE_SHA, C957_NATIVE_SHA),
    };
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == source_sha,
        "unsupported PS92AE/PSC957 identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(SAMPLES.map(|(offset, words)| (offset, words, true))),
        "PS92AE sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    for (offset, old, replacement) in SAMPLER_WORD3 {
        require(
            source[offset / 4] == old,
            "PS92AE sampler word encoding differs",
        )?;
        source[offset / 4] = replacement;
    }
    for (offset, _) in SAMPLES {
        source[offset / 4] &= !1;
    }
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
        ) == (1760, 37, 137, 21, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == native_sha,
        "native PS92AE/PSC957 differs from the audited program",
    )?;
    Ok(native.code)
}

#[path = "pixel_92ae_resources.rs"]
mod resources;

pub(in crate::guest_world_mrt) use resources::{validate_pixel, validate_pixel_c957};
