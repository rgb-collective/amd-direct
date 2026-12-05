//! Exact source authentication and single-sample lowering for indexed world draws.

use crate::gfx::IndexedWorldProfile;
use crate::guest_mrt_shader::matches_shader;
use crate::isa::{Format, check::program_insts, rdna2};

const GS2897: [u8; 32] = [
    0xae, 0x62, 0x47, 0x5b, 0xf6, 0xfe, 0x0e, 0x57, 0x73, 0xf7, 0x1a, 0xde, 0x56, 0x79, 0xab, 0xf9,
    0xfa, 0xf6, 0x11, 0xb6, 0xc9, 0xf1, 0x1a, 0xc7, 0x98, 0x5d, 0x59, 0x2a, 0x8b, 0x29, 0x82, 0x15,
];
const PSB591: [u8; 32] = [
    0x20, 0x8b, 0x02, 0xaf, 0x87, 0x41, 0xaf, 0xcd, 0x41, 0x71, 0x0c, 0x55, 0x8b, 0xec, 0x26, 0xcb,
    0xf0, 0x62, 0x20, 0x82, 0x18, 0xaf, 0xbb, 0xcc, 0x41, 0xfc, 0x52, 0xb7, 0x65, 0xf9, 0x91, 0x48,
];
const GS7756: [u8; 32] = [
    0x34, 0x49, 0x99, 0xda, 0x8c, 0xc9, 0x08, 0x00, 0xa4, 0xe7, 0xe0, 0xe3, 0x22, 0x40, 0xde, 0x2d,
    0xe7, 0x3c, 0x20, 0xc8, 0xa1, 0x33, 0x40, 0xb4, 0xe0, 0xfd, 0xf4, 0xe9, 0xde, 0x2a, 0xca, 0xb9,
];
const PS390E: [u8; 32] = [
    0x48, 0x51, 0x07, 0x0f, 0x2e, 0xba, 0xa6, 0x98, 0xf4, 0x44, 0xb0, 0x20, 0x55, 0x7d, 0xd2, 0x1f,
    0xfe, 0x22, 0x61, 0x49, 0xdc, 0xa1, 0xa6, 0xb8, 0xbb, 0x7c, 0xc0, 0x86, 0x6d, 0xaf, 0x21, 0xf4,
];
const B591_SAMPLE_SITES: &[u32] = &[
    0x0dc, 0x16c, 0x1f0, 0x2dc, 0x358, 0x3c0, 0x49c, 0x540, 0x548, 0x628, 0x6b4, 0x6bc, 0x7e4,
    0x878, 0x880,
];
const E390_SAMPLE_SITES: &[u32] = &[
    0x0d4, 0x160, 0x1e4, 0x2d8, 0x37c, 0x384, 0x490, 0x51c, 0x524, 0x66c, 0x6fc, 0x704,
];

pub(crate) fn authenticate_ps390e(text: &[u32]) -> Result<(), String> {
    if !matches_shader(text, 744, PS390E) {
        return Err("original PS390E does not match its checked digest".into());
    }
    Ok(())
}

pub(crate) fn authenticate_psb591(text: &[u32]) -> Result<(), String> {
    if !matches_shader(text, 840, PSB591) {
        return Err("original PSB591 does not match its checked digest".into());
    }
    Ok(())
}

/// Lowers the two authentic code images for the fixed wave64, single-sample
/// indexed world pipeline. Submitting either result also requires every
/// reached resource, instance and target access to be independently proved.
pub fn lower_indexed_world_single_sample(
    profile: IndexedWorldProfile,
    gs: &[u32],
    ps: &[u32],
) -> Result<(rdna2::Lowered, rdna2::Lowered), String> {
    let (gs_words, gs_sha, ps_words, ps_sha, sites, native_gs, native_ps) = match profile {
        IndexedWorldProfile::Gs2897PsB591 => (
            2280,
            GS2897,
            840,
            PSB591,
            B591_SAMPLE_SITES,
            (3384, 81),
            (920, 37),
        ),
        IndexedWorldProfile::Gs7756Ps390e => (
            2232,
            GS7756,
            744,
            PS390E,
            E390_SAMPLE_SITES,
            (3336, 88),
            (824, 28),
        ),
    };
    if !matches_shader(gs, gs_words, gs_sha) || !matches_shader(ps, ps_words, ps_sha) {
        return Err("indexed world original shader pair does not match its checked digests".into());
    }
    let (ps_instructions, complete) = program_insts(ps);
    let samples = ps_instructions
        .iter()
        .filter(|(_, i)| i.format == Format::Mimg && matches!(i.op, 0xa0 | 0xa5));
    if !complete
        || !samples
            .clone()
            .map(|(at, _)| (*at * 4) as u32)
            .eq(sites.iter().copied())
        || !samples
            .clone()
            .all(|(_, i)| i.w[0] & 1 != 0 && i.get("ssamp") == 9 && i.nsa.is_empty())
    {
        return Err("indexed world adjusted sample instruction layout differs".into());
    }

    // v4 is the ancillary input on this exact raster. Each quadmask is derived
    // exclusively from v4's sample ID bit. With one sample, adjusted sampling
    // is equivalent to the native ordinary operation, keeping the bias operand.
    let mut ps_words = ps.to_vec();
    for (at, _) in samples {
        ps_words[*at] &= !1;
    }
    let geometry = rdna2::lower(gs)?;
    rdna2::verify(gs, &geometry)?;
    let pixel = rdna2::lower(&ps_words)?;
    rdna2::verify(&ps_words, &pixel)?;
    if (geometry.code.len(), geometry.vgprs) != native_gs
        || (pixel.code.len(), pixel.vgprs) != native_ps
        || geometry.image_sample_adjustments != 0
        || pixel.image_sample_adjustments != 0
    {
        return Err("indexed world lowering differs from its verified allocation".into());
    }
    Ok((geometry, pixel))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore = "requires the two private original indexed world captures"]
    fn lowers_exact_original_indexed_world_programs() {
        for (env, profile, gs, ps) in [
            (
                "INDEXED_WORLD_2897",
                IndexedWorldProfile::Gs2897PsB591,
                "GS_28973f426186d0c7.bin",
                "PS_b59194f89c4ea96c.bin",
            ),
            (
                "INDEXED_WORLD_7756",
                IndexedWorldProfile::Gs7756Ps390e,
                "GS_77560f8a0144a150.bin",
                "PS_390ebd89de223b84.bin",
            ),
        ] {
            let root = PathBuf::from(std::env::var_os(env).unwrap());
            let words = |name| {
                std::fs::read(root.join(name))
                    .unwrap()
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let gs = words(gs);
            let mut ps = words(ps);
            lower_indexed_world_single_sample(profile, &gs, &ps).unwrap();
            ps[2] ^= 1;
            assert!(lower_indexed_world_single_sample(profile, &gs, &ps).is_err());
        }
    }
}
