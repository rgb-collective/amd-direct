//! Immutable resources for the ordered, texture-free GS5DEE.

use super::{
    GeometryPlan, LIMIT, MAX_PACKED_BYTES, MAX_POINTS, PaletteRowSelector, RAW, Reader, address,
    at, checked_list, finite, range, words,
};
use crate::{guest_mrt_shader::matches_shader, isa::rdna2};
use std::{ops::Range, sync::OnceLock};

pub type Gs5deeMeshCheck<'a> = dyn FnMut(&[u8], &[u8], &[u8]) -> Result<(), String> + 'a;

pub const SOURCE_DWORDS: usize = 416;
const DEBUG_BRANCH: usize = 0x1f8 / 4;
const RETAIL_DWORDS: usize = 0x5fc / 4;
const ORIGINAL_SHA: [u8; 32] = [
    0xfb, 0xe9, 0x0e, 0xb0, 0xa8, 0xab, 0x25, 0x92, 0xcb, 0x42, 0xda, 0x56, 0xfd, 0xdf, 0xdc, 0xb6,
    0xa5, 0x6d, 0x46, 0xea, 0x50, 0x49, 0x19, 0x05, 0xaa, 0xf5, 0x50, 0xe2, 0x2c, 0x85, 0xf6, 0xf4,
];
const NATIVE_SHA: [u8; 32] = [
    0xf3, 0xce, 0xa2, 0x22, 0xdf, 0xed, 0x4f, 0xda, 0xe5, 0x68, 0xa5, 0x25, 0xb6, 0x05, 0xe6, 0x76,
    0xcb, 0x2e, 0x6c, 0x54, 0x57, 0xd1, 0x8c, 0xa6, 0xff, 0x8c, 0x3e, 0xe0, 0x43, 0xa4, 0x68, 0xcb,
];

fn lower_geometry(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SOURCE_DWORDS, ORIGINAL_SHA) {
        return Err("GS5DEE differs from the authenticated original".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            let mut retail = text[..RETAIL_DWORDS].to_vec();
            if retail[DEBUG_BRANCH] != 0xbf97_0100 || retail.last() != Some(&0xbf81_0000) {
                return Err("GS5DEE debugger branch or retail EOP differs".into());
            }
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let verified = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &verified)?;
            if (
                verified.vgprs,
                verified.mads,
                verified.branches,
                verified.pc_relocs,
                verified.image_sample_adjustments,
            ) != (21, 57, 10, 0, 0)
                || !verified.islands.is_empty()
                || !matches_shader(&verified.code, 591, NATIVE_SHA)
            {
                return Err("GS5DEE differs from its verified native geometry".into());
            }
            Ok(verified.code)
        })
        .clone()
}

pub(in super::super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    arguments: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs5deeMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = arguments else {
        return Err("GS5DEE requires one bounded retired point list".into());
    };
    if user[10] & 0xf800_0000 != 0x1000_0000 {
        return Err("GS5DEE requires the retired indirect U32 list mode".into());
    }
    let code = lower_geometry(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let local = address([user[4], user[5]]);
    let ordered = checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        Some(select_row),
    )?
    .to_vec();
    let mesh = memory.descriptor(local, 0x20, 1, RAW, "GS5DEE mesh")?;
    let screen = memory.descriptor(local, 0x30, 1, RAW, "GS5DEE screen factors")?;
    let model = memory.descriptor(local, 0x40, 1, RAW, "GS5DEE model matrices")?;
    let [frame_lo, frame_hi, clip_lo, clip_hi] =
        words(memory.input(at(local, 0x50, 16, 8)?, "GS5DEE frame and clip pointers")?);
    let frame = address([frame_lo, frame_hi]);
    let clip = address([clip_lo, clip_hi]);
    for (span, role) in [
        (screen.window(0x44, 8, 4)?, "GS5DEE screen factors"),
        (model.window(0, 128, 4)?, "GS5DEE model matrices"),
        (at(frame, 0x160, 128, 4)?, "GS5DEE frame matrices"),
        (range(clip, 16, 4)?, "GS5DEE clip constants"),
    ] {
        if !finite(memory.input(span, role)?) {
            return Err(format!("{role} contain a nonfinite value"));
        }
    }
    let packed_descriptor = address([user[8], user[9]]);
    let packed_len = (packed_descriptor >> 44) << 4;
    if !(128..=MAX_PACKED_BYTES).contains(&packed_len) {
        return Err("GS5DEE packed vertices exceed the verified extent".into());
    }
    let packed = range((packed_descriptor << 4) & (LIMIT - 1), packed_len, 16)?;
    let mesh_index = memory.inputs.len();
    memory.input(mesh.extent, "GS5DEE mesh")?;
    memory.input(packed, "GS5DEE packed vertices")?;
    check_mesh(
        &ordered,
        &memory.inputs[mesh_index].bytes,
        &memory.inputs[mesh_index + 1].bytes,
    )?;
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: None,
    })
}
