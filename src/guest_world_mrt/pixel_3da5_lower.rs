//! Authenticated native lowering for the wind-deformed world pixel shaders.

use super::super::{Format, code_digest, program_insts, rdna2, require};

#[derive(Clone, Copy)]
pub(super) enum Profile {
    Ps3da5,
    Ps99f7,
    PsB402,
}

impl Profile {
    fn shader_digests(self) -> (&'static str, &'static str) {
        match self {
            Self::Ps3da5 => (
                "ae740963d93201e99e74d7da92f2bf7bdc0c86dc77d5b252fe28b98e879209b3",
                "f97d44098cd8e6d6f10149d4ac7669f5b783ed7fbc1c3f469cea36f5c0c3c41c",
            ),
            Self::Ps99f7 => (
                "b665bdeecdd84ff55c4a077201b69f3b5b67372e9efc92e4526094264840631e",
                "7273d7d06c9edda11a2b149057d0b77ee493ab6e9a51c14ee09707b72ca84ebb",
            ),
            Self::PsB402 => (
                "b2eb3d49ffefbe277695e57b8755d730774b7e8ca52cae76e0f18519b9b6579f",
                "3a8a519415f24941281a71b405f8f6bf17bc21cc1b592832e2c5dcfdabc12ecc",
            ),
        }
    }

    pub(super) fn local_offsets(self) -> [u64; 4] {
        // Control, entity and lighting descriptors, followed by the frame pointer.
        match self {
            Self::Ps3da5 => [0x10, 0x30, 0x70, 0xe0],
            Self::Ps99f7 => [0x10, 0x30, 0x60, 0xc0],
            Self::PsB402 => [0, 0x20, 0x50, 0x90],
        }
    }

    pub(super) fn draw_shift(self) -> usize {
        match self {
            Self::Ps3da5 | Self::Ps99f7 => 0,
            Self::PsB402 => 0x10,
        }
    }
}
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x220, [0xf080_0109, 0x00a6_080a]),
    (0x3a8, [0xf080_0309, 0x01e5_1113]),
    (0x3b4, [0xf080_0709, 0x0209_0513]),
    (0x3c4, [0xf080_0709, 0x01e7_0813]),
    (0x6c8, [0xf080_0729, 0x00e5_0b0b]),
    (0x764, [0xf080_0309, 0x0264_0813]),
];
const SAMPLERS: [[u32; 4]; 4] = [
    [0, 0x00ff_f000, 0x0650_0000, 0],     // 0x42
    [0, 0x00ff_f000, 0x0a50_0000, 0],     // 0x43
    [0x400, 0x00ff_f000, 0x0af0_0000, 0], // 0x4b
    [0x400, 0x00ff_f000, 0x0af0_0000, 0], // 0x52
];

pub(super) fn lower_pixel(
    profile: Profile,
    text: &[u32],
    samplers: &[[u32; 4]; 4],
) -> Result<Vec<u32>, String> {
    let (source_sha, native_sha) = profile.shader_digests();
    require(
        text.len() == 1328 && code_digest(text) == source_sha,
        "pixel shader differs from the authenticated wind profile",
    )?;
    require(*samplers == SAMPLERS, "PS3DA5 fixed sampler words differ")?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(ADJUSTED_SAMPLES)
            && text[0x218 / 4..0x220 / 4] == [0x8817_6aff, 0x8000_0000]
            && text[0x36c / 4] == 0x8f0a_8c6a
            && text[0x1080 / 4] == 0xbf86_0081,
        "PS3DA5 adjusted sample, mask producer, or volume branch differs",
    )?;

    let mut source = text.to_vec();
    // The +0x218 OR retains the inline opaque-white border and still sets SCC.
    // The +0x36c shift only produced the Adjust addend for the table samplers.
    // Its SCC is overwritten by the +0x374 shift before any consumer reads it.
    source[0x218 / 4] = 0x8817_80ff;
    source[0x36c / 4] = 0x8f0a_8c80;
    // A partial wave with no remaining volume lanes can have nonzero VCC.
    // Test EXEC before the scalar volume-entry loads and retain their exit target.
    source[0x1080 / 4] = 0xbf88_0081;
    for (offset, _) in ADJUSTED_SAMPLES {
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
        ) == (1664, 49, 114, 26, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == native_sha,
        "PS3DA5 native lowering differs from the audited program",
    )?;
    Ok(native.code)
}
