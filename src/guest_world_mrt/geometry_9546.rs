//! Checked compact geometry for the captured GS9546 atlas draws.

use super::{
    GeometryPlan,
    gs5aaf::{Gs5aafChecks, prepare_compact_geometry},
};
use crate::{guest_mrt_shader::matches_shader, guest_world_mrt::pixel::ReadKind, isa::rdna2};
use std::{ops::Range, sync::OnceLock};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 776;
const RETAIL_END: usize = 0xb9c / 4;
const DEBUG_BRANCH: usize = 0x414 / 4;
const ORIGINAL_SHA: [u8; 32] = [
    0x3c, 0xc6, 0x4d, 0x20, 0xac, 0x4b, 0xdf, 0x7b, 0x67, 0x51, 0x04, 0x63, 0x2c, 0xa7, 0xdf, 0xbe,
    0xca, 0xd8, 0x9e, 0xf2, 0xa2, 0xe2, 0xb5, 0x52, 0xd7, 0x43, 0xa8, 0xb8, 0x52, 0xef, 0x73, 0x80,
];
const NATIVE_SHA: [u8; 32] = [
    0x77, 0x71, 0x9a, 0xf6, 0xcb, 0xa5, 0xf1, 0xe7, 0xfc, 0x6d, 0xce, 0xd4, 0xe6, 0x51, 0x84, 0x09,
    0xf6, 0xc7, 0x38, 0x3e, 0xc4, 0x09, 0x7c, 0xd2, 0x3d, 0x4a, 0x45, 0xe1, 0x1c, 0x9a, 0xb5, 0x69,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SOURCE_DWORDS, ORIGINAL_SHA) {
        return Err("9546 shader differs from the captured program".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            if text[RETAIL_END - 1] != 0xbf81_0000 || text[DEBUG_BRANCH] != 0xbf97_01e1 {
                return Err("9546 retail/debug boundary differs from the captured program".into());
            }
            let mut source = text[..RETAIL_END].to_vec();
            source[DEBUG_BRANCH] = 0xbf80_0000;
            let native = rdna2::lower(&source)?;
            rdna2::verify(&source, &native)?;
            if native.vgprs != 47
                || native.mads != 74
                || native.branches != 17
                || !matches_shader(&native.code, 1015, NATIVE_SHA)
                || native.pc_relocs != 0
                || native.image_sample_adjustments != 0
                || !native.islands.is_empty()
            {
                return Err("9546 native program differs from the checked lowering".into());
            }
            Ok(native.code)
        })
        .clone()
}

pub(in crate::guest_world_mrt) fn prepare_geometry(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    published_entries: Range<u64>,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn Gs5aafChecks,
) -> Result<GeometryPlan, String> {
    prepare_compact_geometry(
        lower(text)?,
        user,
        args,
        published_entries,
        read,
        checks,
        Some(user[11]),
    )
}
