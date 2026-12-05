//! Authenticated BCF9 and E27D geometry for ordered world decal draws.

use super::{
    GeometryPlan,
    indirect_dither::{IndexedGeometry, validate_indexed_geometry},
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_world_mrt::{IndexedOrderedMeshCheck, PaletteRowSelector},
    isa::{self, Format, rdna2},
};
use std::{ops::Range, sync::OnceLock};

const DEBUG_BRANCH: usize = 0x25c / 4;

struct Shader {
    guest_dwords: usize,
    guest_sha: [u8; 32],
    debug_displacement: u16,
    native_dwords: usize,
    native_sha: [u8; 32],
    native_vgprs: u32,
    branches: usize,
    exports: &'static [[u32; 2]],
}

const BCF9: Shader = Shader {
    guest_dwords: 896,
    guest_sha: [
        0x28, 0x88, 0x5e, 0xf8, 0xbf, 0x74, 0x3a, 0x16, 0x3a, 0x6d, 0x76, 0x05, 0xd1, 0x04, 0x3e,
        0xc2, 0x10, 0xe5, 0x0a, 0x9b, 0x93, 0x74, 0xb9, 0xe2, 0xe7, 0x72, 0xd0, 0x38, 0x3f, 0x33,
        0xbb, 0x34,
    ],
    debug_displacement: 0x2c8,
    native_dwords: 1136,
    native_sha: [
        0x41, 0x56, 0xc8, 0x03, 0xaf, 0x42, 0x54, 0xd9, 0xcc, 0xd8, 0xbd, 0x65, 0x7b, 0x79, 0x20,
        0xe5, 0x36, 0xe9, 0x8f, 0x86, 0x3d, 0x41, 0x04, 0x66, 0xbf, 0xa2, 0x70, 0x7b, 0x5c, 0x63,
        0x60, 0xfd,
    ],
    native_vgprs: 41,
    branches: 18,
    exports: &[
        [0xf800_0941, 0x0000_0001],
        [0xf800_08cf, 0x2524_2622],
        [0xf800_020f, 0x0302_0100],
        [0xf800_021f, 0x0706_0504],
        [0xf800_022f, 0x1721_201f],
        [0xf800_023f, 0x080b_0c0f],
        [0xf800_024f, 0x1127_0a09],
        [0xf800_0257, 0x000d_1215],
        [0xf800_026f, 0x1013_1418],
        [0xf800_027f, 0x1919_0e16],
    ],
};

const E27D: Shader = Shader {
    guest_dwords: 920,
    guest_sha: [
        0x16, 0xe8, 0xe8, 0x25, 0x77, 0x5c, 0xd3, 0xa0, 0xf3, 0xa5, 0x9b, 0xa9, 0xee, 0x04, 0x8d,
        0xe4, 0x44, 0xee, 0xc6, 0xa7, 0xd5, 0x20, 0x92, 0x73, 0x85, 0xaf, 0x79, 0xfd, 0x3f, 0x09,
        0xdf, 0xf4,
    ],
    debug_displacement: 0x2df,
    native_dwords: 1159,
    native_sha: [
        0x2b, 0x99, 0x67, 0x9d, 0xda, 0x80, 0x22, 0x9a, 0x9e, 0x5d, 0x9d, 0x37, 0xb8, 0xb8, 0xb7,
        0xed, 0x82, 0xc3, 0x9b, 0x29, 0x62, 0x95, 0x80, 0x4e, 0xdd, 0x29, 0xb9, 0xd9, 0xef, 0xa4,
        0x90, 0x4c,
    ],
    native_vgprs: 45,
    branches: 20,
    exports: &[
        [0xf800_0941, 0x0000_0001],
        [0xf800_08cf, 0x2627_2529],
        [0xf800_020f, 0x0302_0100],
        [0xf800_021f, 0x0706_0504],
        [0xf800_022f, 0x2a22_2120],
        [0xf800_023f, 0x080d_0e12],
        [0xf800_024f, 0x1713_0a09],
        [0xf800_025f, 0x1418_0c0b],
        [0xf800_0261, 0x0000_000f],
        [0xf800_027f, 0x1015_161a],
        [0xf800_028f, 0x1b1b_1119],
    ],
};

/// Returns the checked geometry plan and the original PS decal control DWORD
/// from every transform row reached by the retired list.
pub(in super::super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut IndexedOrderedMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<u32>), String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, BCF9.guest_dwords, BCF9.guest_sha) {
        return Err("BCF9 world geometry differs from the authenticated program".into());
    }
    let code = NATIVE.get_or_init(|| lower_retail(&BCF9, text)).clone()?;
    validate_indexed_geometry(
        code,
        IndexedGeometry::Decal,
        user,
        expected_args,
        published_list,
        read,
        check_mesh,
        select_row,
    )
}

/// E27D has the same reached transform flags and a third packed UV stream.
pub(in super::super) fn validate_geometry_e27d(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut IndexedOrderedMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<u32>), String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, E27D.guest_dwords, E27D.guest_sha) {
        return Err("E27D world geometry differs from the authenticated program".into());
    }
    let code = NATIVE.get_or_init(|| lower_retail(&E27D, text)).clone()?;
    validate_indexed_geometry(
        code,
        IndexedGeometry::ExtendedDecal,
        user,
        expected_args,
        published_list,
        read,
        check_mesh,
        select_row,
    )
}

fn lower_retail(shader: &Shader, text: &[u32]) -> Result<Vec<u32>, String> {
    let retail_end = DEBUG_BRANCH + 1 + usize::from(shader.debug_displacement);
    let prefix = &text[..retail_end];
    let (instructions, error) = isa::decode(prefix);
    if error.is_some()
        || prefix.last() != Some(&0xbf81_0000)
        || prefix[DEBUG_BRANCH] != 0xbf97_0000 | u32::from(shader.debug_displacement)
        || !instructions.iter().any(|(offset, inst)| {
            *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
        })
    {
        return Err("decal GS retail debugger boundary differs".into());
    }
    for (offset, inst) in &instructions {
        let offset = *offset;
        if offset == DEBUG_BRANCH {
            continue;
        }
        match (inst.format, inst.op) {
            (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x08) => {
                let target = offset as isize + 1 + prefix[offset] as i16 as isize;
                if target <= offset as isize
                    || instructions
                        .binary_search_by_key(&(target as usize), |(at, _)| *at)
                        .is_err()
                {
                    return Err("decal GS branch leaves its verified retail instructions".into());
                }
            }
            (Format::Sopp, 0x01) if offset + 1 == retail_end => {}
            (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
            (Format::Sopp, _)
            | (Format::Sop1, 0x1f..=0x22)
            | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                return Err("decal GS has unexpected retail control flow".into());
            }
            _ => {}
        }
    }
    let exports = instructions.iter().filter_map(|(offset, inst)| {
        (inst.format == Format::Exp).then(|| &prefix[*offset..*offset + 2])
    });
    if !exports.eq(shader.exports.iter().map(|export| export.as_slice())) {
        return Err("decal GS primitive, position or interpolant exports differ".into());
    }

    let mut retail = prefix.to_vec();
    // CDBG_SYS is the only entry into the debugger tail.
    retail[DEBUG_BRANCH] = 0xbf80_0000;
    let lowered = rdna2::lower(&retail)?;
    rdna2::verify(&retail, &lowered)?;
    if lowered.vgprs != shader.native_vgprs
        || lowered.mads != 92
        || lowered.branches != shader.branches
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
        || !lowered.islands.is_empty()
        || !matches_shader(&lowered.code, shader.native_dwords, shader.native_sha)
    {
        return Err("native decal GS differs from the verified retail lowering".into());
    }
    Ok(lowered.code)
}
