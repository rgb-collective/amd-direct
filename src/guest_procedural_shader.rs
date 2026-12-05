//! Archived fullscreen programs for the six procedural texture draws.

use crate::gfx::ColorTargetFormat;
use crate::guest_mrt_shader::matches_shader;
use crate::isa::rdna2;

pub const PARAMETER_OFFSET: usize = 0x10;
pub const PARAMETER_BYTES: usize = 0x24;
pub(crate) const PIXEL_64_DWORDS: usize = 112;
pub(crate) const PIXEL_64_DIGEST: [u8; 32] = [
    0xa3, 0x0f, 0xbc, 0xc1, 0xef, 0xc4, 0x54, 0xc8, 0x14, 0xbc, 0x25, 0x5a, 0xc4, 0x36, 0x12, 0x06,
    0x38, 0x6d, 0xad, 0x11, 0xc9, 0x3e, 0x49, 0xa4, 0xa0, 0x31, 0x64, 0x8f, 0xa4, 0xb1, 0xcf, 0x05,
];

const GEOMETRY_SHA256: [u8; 32] = [
    0xb3, 0x71, 0xb8, 0xa9, 0xa6, 0x0f, 0x85, 0x2f, 0x07, 0xb9, 0x83, 0xca, 0x4e, 0xd1, 0xb6, 0x4d,
    0x73, 0xfd, 0x64, 0x0c, 0xdc, 0x04, 0x1e, 0x74, 0xaf, 0xe4, 0x71, 0x2f, 0x60, 0xd3, 0xdd, 0x85,
];

/// The single target and shader export encoding measured for one program pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Target {
    pub width: u32,
    pub height: u32,
    pub format: ColorTargetFormat,
    pub shader_color_format: u32,
    pub shader_mask: u32,
}

#[derive(Clone, Copy)]
struct Profile {
    pixel_dwords: usize,
    sha256: [u8; 32],
    target: Target,
}

// 1125_5538_buffer_ci.log: DRAW_INDEX_AUTO at 0x480, 0x4b5, 0x4ea, 0x526,
// 0x562 and 0x59e. The pixel program has no user SGPRs or memory operations.
const PROFILES: [Profile; 6] = [
    Profile {
        pixel_dwords: 352,
        sha256: [
            0xf8, 0x2e, 0x39, 0xb0, 0x86, 0x4, 0xdc, 0x41, 0x9f, 0x83, 0xf7, 0xf8, 0x11, 0xfa,
            0x8f, 0x87, 0x1e, 0x7a, 0x99, 0x5b, 0xb9, 0xbd, 0x14, 0x5b, 0x5d, 0x8e, 0xe1, 0xe8,
            0xee, 0xaa, 0x4d, 0x65,
        ],
        target: Target {
            width: 256,
            height: 256,
            format: ColorTargetFormat::Rgba16Float,
            shader_color_format: 4,
            shader_mask: 15,
        },
    },
    Profile {
        pixel_dwords: 240,
        sha256: [
            0x28, 0x11, 0xc7, 0x6d, 0x93, 0x29, 0x6, 0xf1, 0xec, 0xb8, 0xad, 0xd4, 0x1f, 0xf7,
            0x80, 0xa7, 0x2a, 0xb2, 0xd5, 0xb9, 0x5a, 0x60, 0x6, 0x7, 0xea, 0xb1, 0xa8, 0xee, 0xca,
            0x18, 0x43, 0xd,
        ],
        target: Target {
            width: 256,
            height: 256,
            format: ColorTargetFormat::R11G11B10Float,
            shader_color_format: 4,
            shader_mask: 7,
        },
    },
    Profile {
        pixel_dwords: 112,
        sha256: [
            0xfe, 0xb1, 0x73, 0x5, 0x45, 0xa4, 0x50, 0x41, 0xd2, 0xf8, 0x3e, 0x7, 0x90, 0xf, 0x27,
            0x7e, 0xb2, 0x76, 0xc9, 0x29, 0x1a, 0x2d, 0x36, 0xad, 0x19, 0xaa, 0x4c, 0x5d, 0x15,
            0x9a, 0x2a, 0xcb,
        ],
        target: Target {
            width: 256,
            height: 256,
            format: ColorTargetFormat::Rg16Float,
            shader_color_format: 4,
            shader_mask: 15,
        },
    },
    Profile {
        pixel_dwords: 112,
        sha256: [
            0xa3, 0xa6, 0xfe, 0x8e, 0x24, 0x85, 0x8e, 0x39, 0x27, 0xa8, 0xdc, 0x4e, 0x9c, 0x63,
            0x53, 0xa9, 0x36, 0xf5, 0x28, 0xbd, 0x21, 0x5a, 0x4c, 0xfe, 0x49, 0x58, 0x5b, 0x3a,
            0x97, 0x83, 0x3, 0xf8,
        ],
        target: Target {
            width: 64,
            height: 2,
            format: ColorTargetFormat::R11G11B10Float,
            shader_color_format: 4,
            shader_mask: 7,
        },
    },
    Profile {
        pixel_dwords: 224,
        sha256: [
            0xc5, 0x95, 0xee, 0x81, 0xce, 0x53, 0x6a, 0xca, 0xf4, 0x58, 0x3c, 0xb8, 0xf8, 0x62,
            0x83, 0xe8, 0xfb, 0x79, 0x7f, 0x45, 0x58, 0xe8, 0x87, 0xf2, 0x4, 0xfd, 0x3d, 0xb2,
            0xcf, 0x1e, 0x63, 0x4,
        ],
        target: Target {
            width: 127,
            height: 128,
            format: ColorTargetFormat::Rg16Unorm,
            shader_color_format: 5,
            shader_mask: 3,
        },
    },
    Profile {
        pixel_dwords: PIXEL_64_DWORDS,
        sha256: PIXEL_64_DIGEST,
        target: Target {
            width: 64,
            height: 64,
            format: ColorTargetFormat::Rgba16Float,
            shader_color_format: 4,
            shader_mask: 15,
        },
    },
];

pub struct LoweredProcedural {
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
    pub target: Target,
}

/// Lowers the captured pair and returns its expected color attachment state.
/// The caller still validates raster state and binds a checked GS s[10:11]
/// pointer to the V# used for the scalar read of bytes 0x10 through 0x33.
pub fn lower(gs: &[u32], ps: &[u32]) -> Result<LoweredProcedural, String> {
    if !matches_shader(gs, 80, GEOMETRY_SHA256) {
        return Err("procedural fullscreen geometry shader differs from the capture".into());
    }
    let profile = PROFILES
        .iter()
        .find(|profile| matches_shader(ps, profile.pixel_dwords, profile.sha256))
        .ok_or("procedural fullscreen pixel shader differs from the captures")?;
    let geometry = rdna2::lower(gs)?;
    rdna2::verify(gs, &geometry)?;
    let pixel = rdna2::lower(ps)?;
    rdna2::verify(ps, &pixel)?;
    Ok(LoweredProcedural {
        geometry,
        pixel,
        target: profile.target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the six private archived frame 1125 shader pairs"]
    fn lowers_the_six_archived_procedural_pairs() {
        let folder =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_PROCEDURAL_CAPTURE").unwrap());
        let words = |name: &str| {
            std::fs::read(folder.join(format!("{name}.bin")))
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let geometry = words("GS_639ec6480a1e7755");
        let names = [
            "PS_e46ed5009125b56e",
            "PS_9a8e8b1247d6eb3e",
            "PS_c9a923477c1c4517",
            "PS_0e2edb1b110f8a48",
            "PS_06de99eccc111aa8",
            "PS_31d8c9db70eebac7",
        ];
        for ((name, profile), vgprs) in names.into_iter().zip(PROFILES).zip([23, 17, 11, 9, 16, 10])
        {
            let mut pixel = words(name);
            let native = lower(&geometry, &pixel).unwrap();
            assert_eq!(native.target, profile.target);
            assert_eq!([native.geometry.vgprs, native.pixel.vgprs], [9, vgprs]);
            assert_eq!(native.geometry.mads, 9);
            assert_eq!(native.pixel.image_sample_adjustments, 0);
            pixel[0] ^= 1;
            assert!(lower(&geometry, &pixel).is_err());
        }
    }
}
