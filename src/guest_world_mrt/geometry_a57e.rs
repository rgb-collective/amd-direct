//! Immutable resources used by the selector-zero A57E geometry program.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, RAW, RECORDS, Reader, address, at,
    finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{PaletteRowSelector, WorldPaletteRow},
    tile,
};

pub const A57E_MAX_POINTS: u32 = 65;

/// Returns the prefix of remap records reached by the submitted point count.
pub type GsA57eRemapCount<'a> = dyn FnMut(u32, u32, u32) -> Result<u32, String> + 'a;

/// Checks each reached cluster against the original atlas attributes for its remap row.
pub type GsA57eMeshCheck<'a> = dyn FnMut(&[u8], &[u8], u32, u32, &[u32]) -> Result<(), String> + 'a;

pub(in super::super) fn prepare_a57e(
    text: &[u32],
    user: &[u32; 32],
    arguments: [u32; 4],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    remap_count: &mut GsA57eRemapCount<'_>,
    check_mesh: &mut GsA57eMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let [points @ 1..=A57E_MAX_POINTS, 1, 0, 0] = arguments else {
        return Err("GSA57E requires bounded standalone point arguments".into());
    };
    if user[10] != 0 {
        return Err("GSA57E requires its selector-zero branch".into());
    }
    let code = lower(text, GeometryProgram::GsA57e)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    let mesh = memory.descriptor(frame, 0x40, 1, RAW, "GSA57E mesh V#")?;
    let mesh_bytes = mesh.extent.end - mesh.extent.start;
    let packed = address([user[8], user[9]]);
    let packed_bytes = (packed >> 44) << 4;
    if !(28..=0x20000).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=0x90000).contains(&packed_bytes)
    {
        return Err("GSA57E mesh or packed byte extent is outside the checked bounds".into());
    }
    let mesh_index = memory.inputs.len();
    let mesh_header = words::<1>(&memory.input(mesh.extent, "GSA57E complete mesh")?[..4])[0];
    let packed_index = memory.inputs.len();
    memory.input(
        range((packed << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "GSA57E packed vertex data",
    )?;

    let current = memory.descriptor(frame, 0x30, 64, RECORDS, "GSA57E current transforms")?;
    let previous = memory.descriptor(frame, 0x10, 64, RECORDS, "GSA57E previous transforms")?;
    let remaps = memory.descriptor(frame, 0x60, 4, RECORDS, "GSA57E object remaps")?;
    let masks = memory.descriptor(frame, 0x70, 4, RECORDS, "GSA57E object masks")?;
    let objects = current
        .count
        .min(previous.count)
        .min(masks.count.saturating_mul(u32::BITS));
    let count = remap_count(mesh_header, points, remaps.count)?;
    if !(1..=points.min(remaps.count)).contains(&count) {
        return Err("GSA57E native remap proof returned an invalid prefix".into());
    }
    let mut atlas_attributes = Vec::with_capacity(count as usize);
    for row in 0..count {
        let [remap] = words(memory.input(remaps.record(row, 4)?, "GSA57E object remap")?);
        let object = select_row(remap, WorldPaletteRow::Fallback, objects)?;
        let transform = memory.input(current.record(object, 64)?, "GSA57E current transform")?;
        if !finite(&transform[..48]) {
            return Err("GSA57E current transform contains nonfinite values".into());
        }
        atlas_attributes.push(words::<1>(&transform[0x34..0x38])[0]);
        if !finite(memory.input(previous.record(object, 48)?, "GSA57E previous transform")?) {
            return Err("GSA57E previous transform contains nonfinite values".into());
        }
        memory.input(masks.record(object >> 5, 4)?, "GSA57E object mask")?;
    }

    let entity_index = memory.descriptor(frame, 0x20, 1, RAW, "GSA57E local entity V#")?;
    let [entity] = words(memory.input(entity_index.window(0x14, 4, 4)?, "GSA57E entity ID")?);
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GSA57E scene entity V#")?;
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let [uv_row] = words(memory.input(
        at(entities.record(entity, 48)?.start, 0x4, 4, 4)?,
        "GSA57E entity UV selector",
    )?);
    let draw = address(words(memory.input(
        range(address([user[6], user[7]]), 8, 8)?,
        "GSA57E draw pointer",
    )?));
    let [uv_mode] = words(memory.input(at(draw, 0x2c, 4, 4)?, "GSA57E draw UV mode")?);
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "GSA57E UV coefficient V#")?;
    let offset = select_row(uv_row, WorldPaletteRow::Uv { mode_bits: uv_mode }, uv.count)?;
    if offset != u32::MAX
        && (!finite(memory.input(
            uv.window(u64::from(offset), 12, 4)?,
            "GSA57E UV coefficients",
        )?) || !finite(memory.input(
            uv.window(u64::from(offset) + 48, 12, 4)?,
            "GSA57E secondary UV coefficients",
        )?))
    {
        return Err("GSA57E UV coefficients contain nonfinite values".into());
    }
    if !finite(memory.input(at(draw, 0x7c, 4, 4)?, "GSA57E UV application control")?) {
        return Err("GSA57E UV application control is nonfinite".into());
    }

    let scale = memory.descriptor(frame, 0x50, 1, RAW, "GSA57E frame scale V#")?;
    let matrices = address(words(
        memory.input(at(frame, 0x90, 8, 8)?, "GSA57E frame matrices pointer")?,
    ));
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "GSA57E frame scales")?)
        || !finite(memory.input(at(matrices, 0xd0, 16, 4)?, "GSA57E world origin")?)
        || !finite(memory.input(at(matrices, 0x160, 128, 4)?, "GSA57E frame matrices")?)
    {
        return Err("GSA57E frame transform contains nonfinite values".into());
    }

    // Selector zero bypasses arena tags but still reads the material atlas ID.
    let scene_arena = memory.descriptor(scene, 0x560, 1, RAW, "GSA57E scene material arena")?;
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GSA57E texture table")?;
    if textures.count != 131_072 {
        return Err("GSA57E global texture capacity differs from the checked layout".into());
    }
    let mat = user[11]
        .checked_add(8)
        .ok_or("GSA57E atlas material offset wraps")?;
    let [slot] = words(memory.input(
        scene_arena.window(u64::from(mat), 4, 4)?,
        "GSA57E material atlas ID",
    )?);
    let slot = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_window = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_window.start;
    let descriptor = words(memory.input(descriptor_window, "GSA57E atlas T#")?);
    let image = TSharp(descriptor);
    let checked_atlas = matches!(
        (descriptor[1] & !0xff, descriptor[2]),
        (0x0820_0000, 3 | 17 | 33) | (0xc820_0000, 16)
    );
    if !checked_atlas || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0] || image.is_null()
    {
        return Err("GSA57E atlas differs from the checked linear RGBA8 sRGB image".into());
    }
    check_mesh(
        &memory.inputs[mesh_index].bytes,
        &memory.inputs[packed_index].bytes,
        points,
        image.width(),
        &atlas_attributes,
    )?;
    let format = tile::format(image.format()).ok_or("GSA57E atlas format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(image.base_field(), layout.total_size, u64::from(layout.base_align))?,
        "GSA57E atlas",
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
