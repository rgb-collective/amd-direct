//! Retail lowering of captured allocating NGG point-to-triangle programs.
//!
//! The caller still must validate the full indirect mesh inputs and depth/stencil
//! state before submitting these programs. All ordinary shader reads are retained.

use crate::{
    gfx::COVERAGE_PIXEL,
    guest_mrt_shader::{
        PS_AD33_DWORDS, PS_AD33_SHA256, PS_DWORDS as PS_F2F1_DWORDS, PS_SHA256 as PS_F2F1_SHA256,
        matches_shader,
    },
    guest_procedural_shader::{PIXEL_64_DIGEST, PIXEL_64_DWORDS},
    isa::{self, Format, rdna2},
};

pub const GEOMETRY_VGPRS: u32 = 12;
pub const DIRECT_SKIN_GEOMETRY_VGPRS: u32 = 36;
pub const PIXEL_VGPRS: u32 = 8;
pub const PIXEL_DWORDS: usize = 28;
const DEBUG_DWORD: usize = 0x1f8 / 4;
const DIRECT_SKIN_DWORDS: usize = 436;
const DIRECT_SKIN_DEBUG_DWORD: usize = 0x188 / 4;
const DIRECT_SKIN_DEBUG_TARGET: usize = 0x640 / 4;
const S_DEBUG_BRANCH: u32 = 0xbf97_0000;
const S_NOP: u32 = 0xbf80_0000;
const S_ENDPGM: u32 = 0xbf81_0000;

const DFE6_DIGEST: [u8; 32] = [
    0xfc, 0xa6, 0x54, 0x5b, 0xf0, 0x0c, 0x9a, 0x28, 0x0c, 0x7e, 0x4e, 0x01, 0xd2, 0x15, 0x14, 0xc1,
    0x7b, 0x36, 0x81, 0x1a, 0x29, 0x0d, 0xd4, 0x13, 0xbf, 0x79, 0x94, 0x35, 0x34, 0x50, 0xa1, 0xb3,
];
const MESH_26BA_DIGEST: [u8; 32] = [
    0xe2, 0x6b, 0x0a, 0x0a, 0x0c, 0xfb, 0x54, 0x0f, 0xd1, 0x63, 0xad, 0x6e, 0x33, 0x9d, 0xd3, 0xd9,
    0xa1, 0xb2, 0x56, 0xbf, 0xd2, 0x8c, 0x5c, 0x85, 0x12, 0x4b, 0x84, 0xa6, 0xb5, 0x11, 0x9b, 0xc4,
];
const MESH_27B3_DIGEST: [u8; 32] = [
    0xb2, 0x41, 0xac, 0xba, 0x4a, 0x11, 0xd3, 0x62, 0x51, 0x7d, 0x10, 0x75, 0x17, 0x08, 0xb7, 0xb4,
    0x10, 0xc1, 0xda, 0x22, 0x68, 0xbf, 0xff, 0x4d, 0x07, 0x17, 0xa3, 0x78, 0x54, 0x10, 0x40, 0x33,
];
const MESH_E9E7_DIGEST: [u8; 32] = [
    0x73, 0x54, 0xd4, 0x52, 0x4c, 0x1d, 0xa0, 0xa8, 0x24, 0xf8, 0xd3, 0x29, 0xcc, 0x2c, 0x2d, 0xc4,
    0x89, 0xb1, 0xab, 0x2d, 0x80, 0x7a, 0x8e, 0x44, 0xd8, 0xaa, 0xbb, 0x06, 0x6f, 0x8e, 0x2d, 0xc1,
];
const DIRECT_SKIN_DIGEST: [u8; 32] = [
    0x71, 0x9f, 0x59, 0x0b, 0xb0, 0x69, 0x1d, 0xd2, 0x57, 0x05, 0xf2, 0xe4, 0x84, 0x6a, 0xbd, 0x07,
    0x66, 0xdc, 0xc4, 0xa9, 0x5b, 0x2e, 0xbf, 0xce, 0xc2, 0x5d, 0x7c, 0x9d, 0x75, 0x00, 0xef, 0x2e,
];
const PIXEL_DIGEST: [u8; 32] = [
    0x98, 0xf4, 0x5c, 0x47, 0xf2, 0x19, 0x85, 0x1a, 0x46, 0xe9, 0xf0, 0xed, 0xb0, 0x5e, 0xd0, 0x44,
    0xd8, 0xee, 0x10, 0x12, 0x9e, 0x96, 0x3d, 0xed, 0x95, 0x6e, 0x0b, 0x98, 0xcc, 0xbf, 0xa8, 0x47,
];
const COLOR_ONLY_PIXEL_DIGEST: [u8; 32] = [
    0x55, 0x88, 0x08, 0x2f, 0xc1, 0x1b, 0xfe, 0xf2, 0xa3, 0xca, 0xb7, 0x6a, 0x9e, 0x72, 0xf1, 0x9e,
    0xe2, 0x10, 0xa3, 0xcb, 0x98, 0x15, 0x55, 0x36, 0xf2, 0xff, 0xb2, 0x2d, 0xa9, 0x8c, 0xe1, 0xf6,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelProfile {
    ConstantColor,
    Procedural,
    MaskedMaterial,
}

impl PixelProfile {
    const fn vgpr_limit(self) -> u32 {
        match self {
            Self::ConstantColor => PIXEL_VGPRS,
            Self::Procedural => 12,
            Self::MaskedMaterial => 4,
        }
    }
}

fn pixel_profile(ps: &[u32]) -> Result<PixelProfile, String> {
    if matches_shader(ps, PIXEL_DWORDS, PIXEL_DIGEST) {
        Ok(PixelProfile::ConstantColor)
    } else if matches_shader(ps, PIXEL_64_DWORDS, PIXEL_64_DIGEST) {
        Ok(PixelProfile::Procedural)
    } else if matches_shader(ps, PS_AD33_DWORDS, PS_AD33_SHA256)
        || matches_shader(ps, PS_F2F1_DWORDS, PS_F2F1_SHA256)
        || matches_shader(ps, 772, COLOR_ONLY_PIXEL_DIGEST)
    {
        Ok(PixelProfile::MaskedMaterial)
    } else {
        Err("indirect point pixel shader differs from the capture".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Dfe6,
    Mesh26ba,
    Mesh27b3,
    MeshE9e7,
}

impl Profile {
    /// Byte offset of the mesh buffer descriptor from the GS u4:u5 root.
    pub const fn mesh_vsharp_offset(self) -> usize {
        match self {
            Self::Dfe6 | Self::Mesh26ba => 0x20,
            Self::Mesh27b3 | Self::MeshE9e7 => 0,
        }
    }

    /// Byte offset of the transform buffer descriptor from the GS u4:u5 root.
    pub const fn matrix_vsharp_offset(self) -> usize {
        match self {
            Self::MeshE9e7 => 0x10,
            _ => self.mesh_vsharp_offset() + 0x20,
        }
    }

    /// Byte offset of the pointer whose +0x160 transform the GS reads.
    pub const fn matrix_pointer_offset(self) -> usize {
        self.matrix_vsharp_offset() + 0x10
    }
}

#[derive(Clone, Copy)]
struct GeometryProgram {
    profile: Profile,
    dwords: usize,
    digest: [u8; 32],
    debug_target: usize,
}

const PROGRAMS: [GeometryProgram; 4] = [
    GeometryProgram {
        profile: Profile::Dfe6,
        dwords: 308,
        digest: DFE6_DIGEST,
        debug_target: 0x448 / 4,
    },
    GeometryProgram {
        profile: Profile::Mesh26ba,
        dwords: 300,
        digest: MESH_26BA_DIGEST,
        debug_target: 0x430 / 4,
    },
    GeometryProgram {
        profile: Profile::Mesh27b3,
        dwords: 300,
        digest: MESH_27B3_DIGEST,
        debug_target: 0x430 / 4,
    },
    GeometryProgram {
        profile: Profile::MeshE9e7,
        dwords: 300,
        digest: MESH_E9E7_DIGEST,
        debug_target: 0x430 / 4,
    },
];

pub struct LoweredIndirectPoint {
    pub profile: Profile,
    pub pixel_profile: PixelProfile,
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
}

pub struct LoweredDirectSkinPoint {
    pub pixel_profile: PixelProfile,
    pub geometry: rdna2::Lowered,
    pub pixel: rdna2::Lowered,
}

fn matching_program(gs: &[u32]) -> Result<GeometryProgram, String> {
    PROGRAMS
        .iter()
        .copied()
        .find(|program| matches_shader(gs, program.dwords, program.digest))
        .ok_or_else(|| "indirect point geometry shader differs from the capture".into())
}

pub fn identify(gs: &[u32], ps: &[u32]) -> Result<Profile, String> {
    pixel_profile(ps)?;
    Ok(matching_program(gs)?.profile)
}

fn target(offset: usize, word: u32) -> isize {
    offset as isize + 1 + word as i16 as isize
}

fn retail_geometry(
    gs: &[u32],
    debug_dword: usize,
    debug_target: usize,
) -> Result<Vec<u32>, String> {
    let prefix = gs
        .get(..debug_target)
        .filter(|prefix| prefix.last() == Some(&S_ENDPGM) && debug_target < gs.len())
        .ok_or("indirect point GS has no matching end before the debugger tail")?;
    let (instructions, decode_error) = isa::decode(prefix);
    if let Some(error) = decode_error {
        return Err(format!("indirect point GS retail decode: {error:?}"));
    }

    let mut debug_found = false;
    for (offset, instruction) in &instructions {
        let offset = *offset;
        if offset == debug_dword {
            if instruction.format != Format::Sopp
                || gs[offset] & !0xffff != S_DEBUG_BRANCH
                || target(offset, gs[offset]) != debug_target as isize
            {
                return Err("indirect point GS debugger branch differs from the capture".into());
            }
            debug_found = true;
            continue;
        }

        // Check numeric opcodes because the display names do not cover every
        // control-flow instruction in these binaries.
        match (instruction.format, instruction.op) {
            (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x08) => {
                let destination = target(offset, gs[offset]);
                if destination <= offset as isize
                    || instructions
                        .binary_search_by_key(&(destination as usize), |(start, _)| *start)
                        .is_err()
                {
                    return Err(
                        "indirect point GS retail branch leaves the bounded instruction path"
                            .into(),
                    );
                }
            }
            (Format::Sopp, 0x01) if offset + 1 == prefix.len() => {}
            (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
            (Format::Sopp, _)
            | (Format::Sop1, 0x1f..=0x22)
            | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                return Err("indirect point GS has unexpected retail control flow".into());
            }
            _ => {}
        }
    }
    if !debug_found {
        return Err("indirect point GS debugger branch is not an instruction boundary".into());
    }

    // CDBG_SYS is a PS5 system debugger path. Its tail can read fixed
    // debugger addresses and call external code. Retail execution excludes it.
    let mut code = prefix.to_vec();
    code[debug_dword] = S_NOP;
    Ok(code)
}

/// Lowers the exact indirect GS and PS variants for retail execution.
/// The caller binds the checked data and programs the measured no-color masks.
pub fn lower(gs: &[u32], ps: &[u32]) -> Result<LoweredIndirectPoint, String> {
    let program = matching_program(gs)?;
    let pixel_profile = pixel_profile(ps)?;
    let retail = retail_geometry(gs, DEBUG_DWORD, program.debug_target)?;
    // These material shaders restore incoming EXEC before their color exports,
    // export no depth or sample mask, and write no memory. Every MRT is masked.
    let pixel_code = if pixel_profile == PixelProfile::MaskedMaterial {
        COVERAGE_PIXEL
    } else {
        ps
    };
    let (geometry, pixel) = lower_programs(
        &retail,
        pixel_code,
        GEOMETRY_VGPRS,
        pixel_profile.vgpr_limit(),
    )?;
    Ok(LoweredIndirectPoint {
        profile: program.profile,
        pixel_profile,
        geometry,
        pixel,
    })
}

/// Lowers the exact direct, skinned GS and its color-masked pixel shader for retail execution.
/// The caller must check the full mesh, skinning, and depth/stencil resource closure.
pub fn lower_direct_skin(gs: &[u32], ps: &[u32]) -> Result<LoweredDirectSkinPoint, String> {
    let pixel_profile = match pixel_profile(ps) {
        Ok(profile @ (PixelProfile::ConstantColor | PixelProfile::Procedural)) => profile,
        _ => return Err("direct skinned point shaders differ from the capture".into()),
    };
    if !matches_shader(gs, DIRECT_SKIN_DWORDS, DIRECT_SKIN_DIGEST) {
        return Err("direct skinned point shaders differ from the capture".into());
    }
    let retail = retail_geometry(gs, DIRECT_SKIN_DEBUG_DWORD, DIRECT_SKIN_DEBUG_TARGET)?;
    let (geometry, pixel) = lower_programs(
        &retail,
        ps,
        DIRECT_SKIN_GEOMETRY_VGPRS,
        pixel_profile.vgpr_limit(),
    )?;
    Ok(LoweredDirectSkinPoint {
        pixel_profile,
        geometry,
        pixel,
    })
}

fn lower_programs(
    retail: &[u32],
    ps: &[u32],
    geometry_vgprs: u32,
    pixel_vgprs: u32,
) -> Result<(rdna2::Lowered, rdna2::Lowered), String> {
    let geometry = rdna2::lower(retail)?;
    rdna2::verify(retail, &geometry)?;
    let pixel = rdna2::lower(ps)?;
    rdna2::verify(ps, &pixel)?;
    if geometry.vgprs > geometry_vgprs || pixel.vgprs > pixel_vgprs {
        return Err("point shader exceeds the verified wave64 VGPR allocation".into());
    }
    Ok((geometry, pixel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_only_the_measured_debugger_edge() {
        let gs = [S_NOP, S_DEBUG_BRANCH | 1, S_ENDPGM, 0xbe8e_210e];
        assert_eq!(
            retail_geometry(&gs, 1, 3).unwrap(),
            [S_NOP, S_NOP, S_ENDPGM]
        );
        assert!(retail_geometry(&[S_NOP, S_DEBUG_BRANCH, S_ENDPGM, S_NOP], 1, 3).is_err());
        assert!(retail_geometry(&[S_NOP, S_DEBUG_BRANCH | 1, S_NOP, S_NOP], 1, 3).is_err());
    }

    #[test]
    fn forbids_other_tail_edges_non_boundaries_and_indirect_calls() {
        let tail_edge = [0xbf82_0002, S_DEBUG_BRANCH | 1, S_ENDPGM, S_NOP];
        assert!(retail_geometry(&tail_edge, 1, 3).is_err());

        let literal_edge = [
            0xbf82_0001,
            0xbeea_03ff,
            7,
            S_DEBUG_BRANCH | 1,
            S_ENDPGM,
            S_NOP,
        ];
        assert!(retail_geometry(&literal_edge, 3, 5).is_err());

        let dynamic_edge = [0xbe8e_210e, S_DEBUG_BRANCH | 1, S_ENDPGM, S_NOP];
        assert!(retail_geometry(&dynamic_edge, 1, 3).is_err());
    }

    #[test]
    #[ignore = "requires the private captured direct skinned point shader pair"]
    fn lowers_captured_direct_skin_programs() {
        let folder =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_SKIN_POINT_CAPTURE").unwrap());
        let program = |name: &str| {
            std::fs::read(folder.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let mut gs = program("GS_a0f7a4b2e5c3e780.bin");
        let mut ps = program("PS_1a89aaa32a58a1f0.bin");
        let result = lower_direct_skin(&gs, &ps).unwrap();
        assert_eq!(result.pixel_profile, PixelProfile::ConstantColor);
        assert_eq!(
            (result.geometry.code.len(), result.geometry.vgprs),
            (608, 34)
        );
        assert_eq!((result.pixel.code.len(), result.pixel.vgprs), (44, 5));
        let (instructions, error) = isa::decode(&result.geometry.code);
        assert!(error.is_none());
        assert!(instructions.iter().all(|(_, inst)| !matches!(
            (inst.format, inst.op),
            (Format::Sopp, 0x17) | (Format::Sop1, 0x1f..=0x22)
        )));
        gs[DIRECT_SKIN_DEBUG_TARGET] ^= 1;
        assert!(lower_direct_skin(&gs, &ps).is_err());
        gs[DIRECT_SKIN_DEBUG_TARGET] ^= 1;
        ps[0] ^= 1;
        assert!(lower_direct_skin(&gs, &ps).is_err());
    }

    #[test]
    #[ignore = "requires the private captured direct skinned procedural point shader pair"]
    fn lowers_captured_direct_skin_procedural_programs() {
        let folder = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_SKIN_PROCEDURAL_CAPTURE").unwrap(),
        );
        let program = |name: &str| {
            std::fs::read(folder.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let gs = program("GS_a0f7a4b2e5c3e780.bin");
        let mut ps = program("PS_31d8c9db70eebac7.bin");
        let result = lower_direct_skin(&gs, &ps).unwrap();
        assert_eq!(result.pixel_profile, PixelProfile::Procedural);
        assert_eq!(
            (result.geometry.code.len(), result.geometry.vgprs),
            (608, 34)
        );
        assert!(result.pixel.code.len() > COVERAGE_PIXEL.len());
        assert!(result.pixel.vgprs <= 12);
        ps[0] ^= 1;
        assert!(lower_direct_skin(&gs, &ps).is_err());
    }

    #[test]
    #[ignore = "requires the private captured indirect point shader pairs"]
    fn lowers_captured_retail_programs() {
        let folder = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_INDIRECT_POINT_CAPTURE").unwrap(),
        );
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
        let ps = program("PS_1a89aaa32a58a1f0.bin");
        for (profile, gs_name, gs_vgprs, gs_mads) in [
            (Profile::Dfe6, "GS_dfe6e460fb1c3985.bin", 10, 27),
            (Profile::Mesh26ba, "GS_26ba5d68c73d4754.bin", 9, 24),
            (Profile::Mesh27b3, "GS_27b37a65c752fcd1.bin", 9, 24),
            (Profile::MeshE9e7, "GS_e9e7c98dc38fe0d5.bin", 9, 24),
        ] {
            let mut gs = program(gs_name);
            assert_eq!(identify(&gs, &ps).unwrap(), profile);
            let result = lower(&gs, &ps).unwrap();
            assert_eq!(result.profile, profile);
            assert_eq!(
                (
                    result.geometry.vgprs,
                    result.geometry.mads,
                    result.geometry.branches
                ),
                (gs_vgprs, gs_mads, 8)
            );
            assert_eq!(
                (result.pixel.vgprs, result.pixel.mads, result.pixel.branches),
                (5, 0, 0)
            );
            let (instructions, error) = isa::decode(&result.geometry.code);
            assert!(error.is_none());
            assert!(instructions.iter().all(|(_, inst)| {
                !matches!(
                    (inst.format, inst.op),
                    (Format::Sopp, 0x17) | (Format::Sop1, 0x21)
                )
            }));
            assert_eq!(
                instructions
                    .iter()
                    .filter(|(_, inst)| inst.name() == "s_endpgm")
                    .count(),
                1
            );
            eprintln!(
                "{profile:?}: {} GS dwords, {} PS dwords",
                result.geometry.code.len(),
                result.pixel.code.len()
            );
            gs[0] ^= 1;
            assert!(identify(&gs, &ps).is_err());
        }
    }
}
