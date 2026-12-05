//! Ordered GS EAF9 geometry. Resource selectors and packed mesh traversal are
//! supplied by the native preflight before any graphics submission.

use super::{
    GeometryPlan, GeometryTexture, LIMIT, MAX_PACKED_BYTES, MAX_POINTS, PaletteRowSelector, RAW,
    RECORDS, Reader, WorldPaletteRow, address, at, checked_list, finite, range, words,
};
use crate::{guest_mrt_shader::matches_shader, guest_texture::TSharp, isa::rdna2, tile};
use std::{ops::Range, sync::OnceLock};

pub const SOURCE_DWORDS: usize = 548;
const ORIGINAL_SHA: [u8; 32] = [
    0xcd, 0x01, 0xab, 0x39, 0xd2, 0x09, 0x17, 0xbc, 0xcc, 0xd1, 0xec, 0x34, 0xcd, 0x4f, 0x41, 0xf4,
    0x8f, 0x8a, 0xf0, 0x2c, 0x56, 0x23, 0x42, 0x04, 0x01, 0xb8, 0x12, 0x01, 0x71, 0x65, 0x6d, 0xce,
];
const NATIVE_SHA: [u8; 32] = [
    0xf8, 0x0f, 0x1c, 0x06, 0xac, 0xb9, 0xb7, 0xc9, 0xa9, 0x9c, 0x88, 0x25, 0xd9, 0xac, 0x89, 0xe2,
    0xf6, 0x2f, 0x12, 0xc1, 0x7e, 0x27, 0x4a, 0xe0, 0x66, 0x6b, 0xe9, 0x0c, 0xea, 0xe7, 0xe1, 0x70,
];
const RETAIL_DWORDS: usize = 0x810 / 4;
const DEBUG_BRANCH: usize = 0x1f8 / 4;

/// Proves the original ordered U32 entries, full mesh, packed streams 0/1/2/3/5
/// and samplerless atlas coordinates. Stream 1 must use the checked mode 6
/// normalized-byte path. The fourth argument is the original image width.
pub type Eaf9MeshCheck<'a> = dyn FnMut(&[u8], &[u8], &[u8], u32, f32) -> Result<(), String> + 'a;

pub(super) fn lower_geometry(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SOURCE_DWORDS, ORIGINAL_SHA) {
        return Err("GS EAF9 differs from the authenticated original".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            let mut retail = text[..RETAIL_DWORDS].to_vec();
            if retail[DEBUG_BRANCH] != 0xbf97_0185 || retail.last() != Some(&0xbf81_0000) {
                return Err("GS EAF9 debugger branch or retail EOP differs".into());
            }
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let lowered = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &lowered)?;
            if (
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
                lowered.pc_relocs,
                lowered.image_sample_adjustments,
            ) != (33, 73, 12, 0, 0)
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, 724, NATIVE_SHA)
            {
                return Err("GS EAF9 differs from the verified native geometry".into());
            }
            Ok(lowered.code)
        })
        .clone()
}

pub(in super::super) fn validate_geometry_eaf9(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Eaf9MeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let [points, 1, 0, 0] = expected_args else {
        return Err("GS EAF9 requires one bounded ordered point list".into());
    };
    if !(1..=MAX_POINTS).contains(&points) || user[10] & 0xf800_0000 != 0x1000_0000 {
        return Err("GS EAF9 requires one bounded retired U32 list".into());
    }
    let code = lower_geometry(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let draw = address([user[6], user[7]]);
    let ordered = checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        Some(select_row),
    )?
    .to_vec();

    let mesh = memory.descriptor(local, 0x20, 1, RAW, "EAF9 mesh")?;
    if mesh.count < 12 {
        return Err("GS EAF9 mesh has no complete header".into());
    }
    let mesh_input = memory.inputs.len();
    memory.input(mesh.extent, "EAF9 complete ordered mesh")?;
    let packed_words = address([user[8], user[9]]);
    let packed_size = (packed_words >> 44) << 4;
    if !(128..=MAX_PACKED_BYTES).contains(&packed_size) {
        return Err("GS EAF9 packed vertices exceed their bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed_input = memory.inputs.len();
    memory.input(range(packed_va, packed_size, 16)?, "EAF9 packed vertices")?;

    let draw = address(words(
        memory.input(range(draw, 8, 8)?, "EAF9 draw pointer")?,
    ));
    let draw_fallback = words::<1>(memory.input(range(draw, 4, 4)?, "EAF9 draw fallback")?)[0];
    let model = memory.descriptor(local, 0x40, 1, RAW, "EAF9 model matrices")?;
    let scale = memory.descriptor(local, 0x30, 1, RAW, "EAF9 scale scalars")?;
    let [frame_lo, frame_hi, clip_lo, clip_hi] =
        words(memory.input(at(local, 0x50, 16, 8)?, "EAF9 frame and clip pointers")?);
    let frame = address([frame_lo, frame_hi]);
    let clip = address([clip_lo, clip_hi]);
    if !finite(memory.input(model.window(0, 128, 4)?, "EAF9 model matrices")?)
        || !finite(memory.input(scale.window(0x44, 8, 4)?, "EAF9 scale scalars")?)
        || !finite(memory.input(at(frame, 0x160, 128, 4)?, "EAF9 frame matrices")?)
        || !finite(memory.input(range(clip, 16, 4)?, "EAF9 clip scalars")?)
    {
        return Err("GS EAF9 transform contains a nonfinite value".into());
    }

    let object = memory.descriptor(local, 0x10, 1, RAW, "EAF9 entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "EAF9 entity records")?;
    let entity = words::<1>(memory.input(object.window(0x14, 4, 4)?, "EAF9 entity index")?)[0];
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let flags =
        words::<1>(memory.input(entities.record(entity, 4)?, "EAF9 selected entity record")?)[0];
    let fallback = memory.descriptor(scene, 0x490, 8, RECORDS, "EAF9 atlas fallback records")?;
    let fallback_row = select_row(flags, WorldPaletteRow::Fallback, fallback.count)?;
    let fallback_bits =
        words::<1>(memory.input(fallback.record(fallback_row, 4)?, "EAF9 atlas fallback")?)[0];

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "EAF9 material table")?;
    let slot = words::<1>(memory.input(
        materials.window(u64::from(user[11]) + 0xc, 4, 4)?,
        "EAF9 material image slot",
    )?)[0];
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "EAF9 global image table")?;
    let slot = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "EAF9 atlas T#")?);
    let image = TSharp(descriptor);
    // The existing samplerless linear 1D sRGB upload is the checked candidate
    // for this instruction shape. The original selected EAF9 T# still needs
    // an ordered capture before wiring this leaf into a runtime profile.
    if image.is_null()
        || descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
    {
        return Err("GS EAF9 atlas differs from the checked linear RGBA8 sRGB 1D layout".into());
    }
    let selector = select_row(
        fallback_bits,
        WorldPaletteRow::Atlas {
            fallback_bits: draw_fallback,
        },
        image.width(),
    )?;

    check_mesh(
        &ordered,
        &memory.inputs[mesh_input].bytes,
        &memory.inputs[packed_input].bytes,
        image.width(),
        f32::from_bits(selector),
    )?;

    let format = tile::format(image.format()).ok_or("GS EAF9 atlas format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "EAF9 atlas backing",
    )?;
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: backing.guest_va,
            bytes: backing.bytes,
        }),
    })
}
