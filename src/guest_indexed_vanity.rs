//! Captured indexed vanity shader pairs.
//!
//! The reported resource identities are for validating and rebinding by the caller.
//! This module neither allocates texture storage nor issues graphics commands.

use crate::{
    guest_mrt_shader::{matches_shader, validate_vsharp},
    guest_texture::TSharp,
    isa::rdna2,
};
use std::ops::Range;

pub const GS_DWORDS: usize = 124;
pub const PS_DWORDS: usize = 92;
pub const SRT_BYTES: usize = 0x50;
pub const GS_CONSTANTS_BYTES: usize = 0x60;
pub const PS_FRAME_BYTES: usize = 4;
pub const PS_SAMPLER_INDEX: u32 = 5;
const SAMPLER_RECORD_BYTES: u64 = 16;
const SAMPLER_RECORDS: usize = 128;
const ADDRESS_LIMIT: u64 = 1 << 48;

const GS_SHA256: [u8; 32] = [
    0x9c, 0xfd, 0xfa, 0x65, 0xf3, 0x15, 0x4a, 0x32, 0x34, 0xd0, 0xb8, 0x72, 0x68, 0x84, 0x4b, 0x6f,
    0x4c, 0xfc, 0xfb, 0x46, 0x13, 0x6e, 0x26, 0xa7, 0x04, 0x2f, 0x76, 0x11, 0x57, 0x3b, 0x62, 0x57,
];
const PS_SHA256: [u8; 32] = [
    0x37, 0x9e, 0x22, 0x0d, 0xc4, 0x6c, 0xf0, 0x1c, 0x06, 0x41, 0xf7, 0x76, 0x63, 0xf5, 0x76, 0xd8,
    0x89, 0x84, 0xc9, 0xb2, 0xe7, 0x2c, 0x4e, 0x29, 0xd1, 0x39, 0x16, 0xa4, 0x66, 0x26, 0x07, 0x2d,
];
const COLOR_GS_SHA256: [u8; 32] = [
    0x6f, 0x6b, 0x9d, 0x35, 0xc3, 0xfb, 0x92, 0x68, 0xbc, 0x41, 0x0c, 0x15, 0x6b, 0x79, 0xa1, 0x37,
    0xe3, 0xce, 0x68, 0xc5, 0x3f, 0x51, 0x4b, 0x49, 0x83, 0xa3, 0xce, 0x99, 0xbb, 0x9f, 0x38, 0xb6,
];
const COLOR_PS_SHA256: [u8; 32] = [
    0x97, 0xa0, 0x64, 0xf6, 0x78, 0xab, 0x8a, 0xd1, 0xe2, 0x84, 0x8a, 0xbe, 0x54, 0xf9, 0xc8, 0x56,
    0x9a, 0x96, 0x39, 0x8d, 0x80, 0xcb, 0x95, 0x9d, 0xba, 0xf1, 0xc8, 0x72, 0xc2, 0x32, 0x71, 0x54,
];
const ALPHA_GS_SHA256: [u8; 32] = [
    0x4d, 0xde, 0x23, 0x1a, 0x49, 0xd7, 0x60, 0x40, 0x42, 0xe1, 0xc8, 0x9d, 0x15, 0x9f, 0x15, 0x18,
    0x73, 0x46, 0xf9, 0x83, 0x81, 0x5a, 0x45, 0xc7, 0xae, 0x89, 0x7c, 0x4a, 0xb3, 0xf3, 0xfc, 0x48,
];
const ALPHA_PS_SHA256: [u8; 32] = [
    0x71, 0xf3, 0x70, 0x53, 0x1a, 0xa7, 0x45, 0x01, 0x9f, 0x43, 0x9f, 0xb9, 0x3c, 0x8b, 0x95, 0x60,
    0xc6, 0xb9, 0x5c, 0xcc, 0x15, 0x1f, 0x7e, 0xb1, 0xf9, 0xbe, 0xf5, 0x03, 0xea, 0xc0, 0x32, 0xd9,
];
const DITHERED_TEXTURE_GS_SHA256: [u8; 32] = [
    0xc4, 0xa2, 0xf9, 0x57, 0xd6, 0x2d, 0x0a, 0xa2, 0x93, 0xaf, 0xf9, 0xd3, 0xf3, 0xe2, 0x84, 0x67,
    0x1d, 0x31, 0xed, 0xcc, 0xe7, 0x89, 0xcc, 0xee, 0x7c, 0xd4, 0x57, 0x47, 0xf6, 0x67, 0xde, 0x7f,
];
const DITHERED_TEXTURE_PS_SHA256: [u8; 32] = [
    0x69, 0xb2, 0x34, 0x4f, 0x83, 0xbd, 0xef, 0xe3, 0xd1, 0x00, 0x09, 0xcc, 0x22, 0xd8, 0xc5, 0x84,
    0x67, 0xb9, 0x3a, 0xc8, 0x8c, 0x3e, 0x3a, 0x60, 0xa4, 0xdf, 0x27, 0x0d, 0x79, 0x01, 0x32, 0xf4,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Dithered,
    DitheredTexture,
    Color,
    AlphaMask,
}

impl Profile {
    pub const fn uses_noise(self) -> bool {
        matches!(self, Self::Dithered | Self::DitheredTexture)
    }

    pub const fn srt_bytes(self) -> usize {
        match self {
            Self::Dithered | Self::DitheredTexture => SRT_BYTES,
            Self::Color | Self::AlphaMask => 0x28,
        }
    }

    pub const fn gs_constants_bytes(self) -> usize {
        match self {
            Self::Dithered | Self::Color => GS_CONSTANTS_BYTES,
            Self::AlphaMask | Self::DitheredTexture => 0x40,
        }
    }

    pub const fn vertex_attributes(self) -> usize {
        match self {
            Self::Dithered | Self::DitheredTexture | Self::Color => 2,
            Self::AlphaMask => 3,
        }
    }

    /// Wave64 VGPR allocations for the native [geometry, pixel] pair.
    pub const fn native_vgprs(self) -> [u32; 2] {
        match self {
            Self::Dithered => [20, 20],
            Self::DitheredTexture => [12, 12],
            Self::Color => [20, 16],
            Self::AlphaMask => [16, 8],
        }
    }
}

struct Programs {
    profile: Profile,
    geometry: (usize, [u8; 32]),
    pixel: (usize, [u8; 32]),
    sample_dword: usize,
    sample: [u32; 2],
}

const PROGRAMS: [Programs; 4] = [
    Programs {
        profile: Profile::Dithered,
        geometry: (GS_DWORDS, GS_SHA256),
        pixel: (PS_DWORDS, PS_SHA256),
        sample_dword: 0x84 / 4,
        sample: [0xf080_0f09, 0x0004_0202],
    },
    Programs {
        profile: Profile::DitheredTexture,
        geometry: (112, DITHERED_TEXTURE_GS_SHA256),
        pixel: (76, DITHERED_TEXTURE_PS_SHA256),
        sample_dword: 0x9c / 4,
        sample: [0xf080_0f09, 0x0046_0202],
    },
    Programs {
        profile: Profile::Color,
        geometry: (124, COLOR_GS_SHA256),
        pixel: (68, COLOR_PS_SHA256),
        sample_dword: 0x60 / 4,
        sample: [0xf080_0f09, 0x0043_0202],
    },
    Programs {
        profile: Profile::AlphaMask,
        geometry: (148, ALPHA_GS_SHA256),
        pixel: (36, ALPHA_PS_SHA256),
        sample_dword: 0x60 / 4,
        sample: [0xf080_0809, 0x0043_0202],
    },
];

#[derive(Debug, PartialEq, Eq)]
pub struct Roots {
    pub frame: Option<Range<u64>>,
    pub gs_constants: Range<u64>,
    pub sampler: Range<u64>,
    /// Pixel load, 2D-array coordinates (pixel X & 63, pixel Y & 63, int(frame) & 31).
    pub noise: Option<TSharp>,
    /// Pixel sample, normalized 2D coordinates from GS PARAM3 or PARAM1.
    pub sampled: TSharp,
}

pub struct LoweredVanity {
    pub profile: Profile,
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
}

fn pointer(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn checked_range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(bytes as u64)
        .filter(|&end| end <= ADDRESS_LIMIT);
    match end {
        Some(end) if base != 0 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err(format!("invalid indexed vanity range {base:#x}+{bytes:#x}")),
    }
}

fn texture(words: &[u8; 32]) -> TSharp {
    TSharp(std::array::from_fn(|index| {
        let offset = index * 4;
        u32::from_le_bytes(words[offset..offset + 4].try_into().unwrap())
    }))
}

/// Describes the frame scalar, transform constants, selected sampler and two T#s.
/// Texture layouts and the selected vertex descriptors still require separate validation.
pub fn describe_roots(srt: &[u8], ps_global: &[u8], sampler_index: u32) -> Result<Roots, String> {
    describe_roots_for(Profile::Dithered, srt, ps_global, sampler_index)
}

/// Describes the exact root accesses for a known pair returned by [lower].
pub fn describe_roots_for(
    profile: Profile,
    srt: &[u8],
    ps_global: &[u8],
    sampler_index: u32,
) -> Result<Roots, String> {
    if srt.len() != profile.srt_bytes()
        || ps_global.len() != 16
        || sampler_index != PS_SAMPLER_INDEX
    {
        return Err("indexed vanity requires its exact shared root and sampler selector".into());
    }
    validate_vsharp(ps_global, SAMPLER_RECORD_BYTES as usize, SAMPLER_RECORDS)?;
    let sampler_table = pointer(ps_global) & (ADDRESS_LIMIT - 1);
    let sampler_address = sampler_table + u64::from(PS_SAMPLER_INDEX) * SAMPLER_RECORD_BYTES;
    let (frame_offset, constants_offset) = match profile {
        Profile::Dithered => (Some(0), 8),
        Profile::DitheredTexture => (Some(8), 0),
        Profile::Color | Profile::AlphaMask => (None, 0),
    };
    let frame = frame_offset
        .map(|offset| checked_range(pointer(&srt[offset..]), PS_FRAME_BYTES, 4))
        .transpose()?;
    let noise = profile
        .uses_noise()
        .then(|| texture(srt[0x10..0x30].try_into().unwrap()));
    let sample_offset = if noise.is_some() { 0x30 } else { 8 };
    Ok(Roots {
        frame,
        gs_constants: checked_range(
            pointer(&srt[constants_offset..]),
            profile.gs_constants_bytes(),
            4,
        )?,
        sampler: checked_range(sampler_address, SAMPLER_RECORD_BYTES as usize, 16)?,
        noise,
        sampled: texture(srt[sample_offset..sample_offset + 32].try_into().unwrap()),
    })
}

fn normalize_sample(
    instruction: &mut [u32],
    expected: [u32; 2],
    selected_sampler: [u32; 4],
) -> Result<(), String> {
    if instruction != expected || selected_sampler[3] != 0 {
        return Err(
            "indexed vanity sample requires the exact instruction and zero adjustment".into(),
        );
    }
    instruction[0] &= !1;
    Ok(())
}

fn matching_programs(gs: &[u32], ps: &[u32]) -> Result<&'static Programs, String> {
    PROGRAMS
        .iter()
        .find(|programs| {
            matches_shader(gs, programs.geometry.0, programs.geometry.1)
                && matches_shader(ps, programs.pixel.0, programs.pixel.1)
        })
        .ok_or_else(|| "indexed vanity shader pair differs from the capture".into())
}

/// Identifies a captured pair before its external sampler is available.
pub fn identify(gs: &[u32], ps: &[u32]) -> Result<Profile, String> {
    Ok(matching_programs(gs, ps)?.profile)
}

/// Lowers the exact measured pair. Bind the same selected S# to justify removing Adjust.
/// Vertex data and texture storage require independent validation before submission.
pub fn lower(gs: &[u32], ps: &[u32], sampler: [u32; 4]) -> Result<LoweredVanity, String> {
    let programs = matching_programs(gs, ps)?;
    let sample = programs.sample_dword;
    let mut normalized = ps.to_vec();
    normalize_sample(
        &mut normalized[sample..sample + 2],
        programs.sample,
        sampler,
    )?;
    let geometry = rdna2::lower(gs)?;
    rdna2::verify(gs, &geometry)?;
    let pixel = rdna2::lower(&normalized)?;
    rdna2::verify(&normalized, &pixel)?;
    let [gs_vgprs, ps_vgprs] = programs.profile.native_vgprs();
    if geometry.vgprs > gs_vgprs || pixel.vgprs > ps_vgprs {
        return Err(
            "indexed vanity lowering exceeds the checked wave64 register allocation".into(),
        );
    }
    Ok(LoweredVanity {
        profile: programs.profile,
        geometry,
        pixel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roots() -> ([u8; SRT_BYTES], [u8; 16]) {
        let mut srt = [0; SRT_BYTES];
        srt[..8].copy_from_slice(&0x104c69f000u64.to_le_bytes());
        srt[8..16].copy_from_slice(&0x104c69e000u64.to_le_bytes());
        srt[0x10..0x14].copy_from_slice(&0x104c69e0u32.to_le_bytes());
        srt[0x30..0x34].copy_from_slice(&0x104c69e1u32.to_le_bytes());
        let global = [0x0427_9790u32, 0x0010_0010, 128, 0x5204]
            .map(u32::to_le_bytes)
            .as_flattened()
            .try_into()
            .unwrap();
        (srt, global)
    }

    #[test]
    fn describes_exact_root_windows_and_preserves_both_descriptors() {
        let (srt, global) = roots();
        let views = describe_roots(&srt, &global, 5).unwrap();
        assert_eq!(views.frame, Some(0x104c69f000..0x104c69f004));
        assert_eq!(views.gs_constants, 0x104c69e000..0x104c69e060);
        assert_eq!(views.sampler, 0x10042797e0..0x10042797f0);
        assert_eq!(views.noise.unwrap().0[0], 0x104c69e0);
        assert_eq!(views.sampled.0[0], 0x104c69e1);

        let textured = describe_roots_for(Profile::DitheredTexture, &srt, &global, 5).unwrap();
        assert_eq!(textured.frame, Some(0x104c69e000..0x104c69e004));
        assert_eq!(textured.gs_constants, 0x104c69f000..0x104c69f040);
        assert_eq!(textured.noise, views.noise);
        assert_eq!(textured.sampled, views.sampled);
        assert!(describe_roots_for(Profile::DitheredTexture, &srt[..0x28], &global, 5).is_err());

        let mut short = [0; 0x28];
        short[..8].copy_from_slice(&srt[8..16]);
        short[8..].copy_from_slice(&srt[0x30..0x50]);
        for profile in [Profile::Color, Profile::AlphaMask] {
            let views = describe_roots_for(profile, &short, &global, PS_SAMPLER_INDEX).unwrap();
            assert!(views.frame.is_none());
            assert!(views.noise.is_none());
            assert_eq!(
                views.gs_constants,
                0x104c69e000..0x104c69e000 + profile.gs_constants_bytes() as u64
            );
            assert_eq!(views.sampled.0[0], 0x104c69e1);
        }
    }

    #[test]
    fn rejects_invalid_frame_pointer_and_wrong_sampler_record_layout() {
        let (mut srt, mut global) = roots();
        assert!(describe_roots(&srt, &global, 4).is_err());
        assert!(describe_roots(&srt[..SRT_BYTES - 1], &global, 5).is_err());
        srt[0] = 2;
        assert!(describe_roots(&srt, &global, 5).is_err());
        srt[0] = 0;
        global[8] = 4;
        assert!(describe_roots(&srt, &global, 5).is_err());
    }

    #[test]
    fn adjusts_only_measured_sample_with_canonical_bound_sampler() {
        for programs in &PROGRAMS {
            let mut sample = programs.sample;
            assert!(
                normalize_sample(&mut sample, programs.sample, [0x36, 0xfff000, 0xa500000, 1])
                    .is_err()
            );
            assert_eq!(sample, programs.sample);
            normalize_sample(&mut sample, programs.sample, [0x36, 0xfff000, 0xa500000, 0]).unwrap();
            assert_eq!(sample, [programs.sample[0] & !1, programs.sample[1]]);
            assert!(normalize_sample(&mut sample, programs.sample, [0; 4]).is_err());
        }
    }

    #[test]
    #[ignore = "requires the private fba11d05/537fa857 shader capture"]
    fn lowers_captured_dithered_texture_pair() {
        let directory = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_VANITY_DITHERED_TEXTURE").unwrap(),
        );
        let read = |name: &str| {
            std::fs::read(directory.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = read("GS_fba11d057157d7af.bin");
        let ps = read("PS_537fa8579fd92623.bin");
        assert_eq!(identify(&gs, &ps).unwrap(), Profile::DitheredTexture);
        let result = lower(&gs, &ps, [0x92, 0xfff000, 0xa500000, 0]).unwrap();
        let summary =
            |code: &rdna2::Lowered| (code.code.len(), code.vgprs, code.mads, code.branches);
        assert_eq!(summary(&result.geometry), (192, 12, 8, 0));
        assert_eq!(summary(&result.pixel), (156, 9, 6, 0));
        assert!(lower(&gs, &ps, [0x92, 0xfff000, 0xa500000, 1]).is_err());
    }

    #[test]
    #[ignore = "requires the private measured vanity shader capture"]
    fn lowers_captured_pairs() {
        let folder =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_INDEXED_VANITY").unwrap());
        let program = |name: &str| {
            let path = std::fs::read_dir(&folder)
                .unwrap()
                .map(|dir| dir.unwrap().path().join(name))
                .find(|path| path.is_file())
                .unwrap();
            std::fs::read(path)
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        for (profile, gs, ps) in [
            (
                Profile::Dithered,
                "GS_d35a3fe4485cff95.bin",
                "PS_f6d6f8f4b5b3519d.bin",
            ),
            (
                Profile::Color,
                "GS_f7db09b00da3a4f5.bin",
                "PS_f305d236d1b68035.bin",
            ),
            (
                Profile::AlphaMask,
                "GS_2eb602077c55bd1e.bin",
                "PS_b6ce9e5cda22b3d5.bin",
            ),
        ] {
            let gs = program(gs);
            let mut ps = program(ps);
            assert_eq!(identify(&gs, &ps).unwrap(), profile);
            assert!(lower(&gs, &ps, [0, 0, 0, 1]).is_err());
            let result = lower(&gs, &ps, [0; 4]).unwrap();
            let summary = |stage: &rdna2::Lowered| {
                (stage.code.len(), stage.vgprs, stage.mads, stage.branches)
            };
            eprintln!(
                "{profile:?} GS {:?}; PS {:?}",
                summary(&result.geometry),
                summary(&result.pixel)
            );
            let (instructions, trailing_error) = crate::isa::decode(&result.pixel.code);
            assert!(trailing_error.is_none());
            let images = instructions
                .iter()
                .filter(|(_, inst)| inst.format == crate::isa::Format::Mimg)
                .map(|(_, inst)| inst.name())
                .collect::<Vec<_>>();
            if profile == Profile::Dithered {
                assert_eq!(images, ["image_load", "image_sample"]);
            } else {
                assert_eq!(images, ["image_sample"]);
            }
            ps[0] ^= 1;
            assert!(lower(&gs, &ps, [0; 4]).is_err());
        }
    }

    #[test]
    #[ignore = "requires the private measured vanity resource capture"]
    fn verifies_captured_noise_controls_and_selected_sampler() {
        let folder =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_INDEXED_VANITY_DITHER").unwrap());
        let read = |name: &str| std::fs::read(folder.join(name)).unwrap();
        let dwords = |bytes: &[u8]| {
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let roots = describe_roots(
            &read("vanity-shared-srt.bin"),
            &read("ps-sampler-table-vsharp.bin"),
            PS_SAMPLER_INDEX,
        )
        .unwrap();
        assert_eq!(
            roots.frame.as_ref().map(|frame| frame.end - frame.start),
            Some(4)
        );
        assert_eq!(roots.gs_constants.end - roots.gs_constants.start, 96);
        let sampler: [u32; 4] = dwords(&read("ps-sampler-ssharp.bin")).try_into().unwrap();
        assert_eq!(sampler, [0x92, 0x00ff_f000, 0x0a50_0000, 0]);
        let noise = roots.noise.unwrap();
        assert_eq!(
            (
                noise.format(),
                noise.width(),
                noise.height(),
                noise.depth() + 1
            ),
            (7, 64, 64, 32)
        );
        assert_eq!(
            (
                roots.sampled.format(),
                roots.sampled.width(),
                roots.sampled.height()
            ),
            (77, 256, 1)
        );
        assert_eq!(read("vanity-ps-phase.bin").len(), PS_FRAME_BYTES);
        lower(
            &dwords(&read("GS_d35a3fe4485cff95.bin")),
            &dwords(&read("PS_f6d6f8f4b5b3519d.bin")),
            sampler,
        )
        .unwrap();
    }
}
