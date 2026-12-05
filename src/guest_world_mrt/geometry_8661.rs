//! Checked resources for the captured rigid GS8661 inline draws.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, RAW, RECORDS, Reader, address, at,
    finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{Gs8661MeshCheck, Gs9302GroupSelector, PaletteRowSelector, WorldPaletteRow},
};

const MESH_BYTES: u64 = 0xd0;
const PACKED_BYTES: u64 = 0x470;
const ATLAS_WIDTH: u32 = 13;
const INLINE_ITEMS_PER_POINT: usize = 4;

pub(in super::super) fn validate_geometry_8661(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs8661MeshCheck<'_>,
    select_group: &mut Gs9302GroupSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let code = lower(text, GeometryProgram::Gs8661)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    // The scalar load of the compact table descriptor precedes the inline branch.
    memory.input(at(global, 0x20, 16, 4)?, "GS8661 compact table descriptor")?;
    let materials = memory.descriptor(scene, 0x560, 1, RAW, "GS8661 scene arena")?;
    let tag_offset = select_group(user[10], None)?;
    let tag = words::<1>(memory.input(
        materials.window(u64::from(tag_offset), 4, 4)?,
        "GS8661 inline group tag",
    )?)[0];
    let items = select_group(user[10], Some(tag))?;
    if !(1..=INLINE_ITEMS_PER_POINT as u32).contains(&items) || tag != ((items << 15) | 0x7fff) {
        return Err("GS8661 inline group count differs from the checked tag".into());
    }

    let mesh_view = memory.descriptor(frame, 0x40, 1, RAW, "GS8661 mesh")?;
    let packed_root = address([user[8], user[9]]);
    if mesh_view.extent.end - mesh_view.extent.start != MESH_BYTES
        || (packed_root >> 44) << 4 != PACKED_BYTES
    {
        return Err("GS8661 mesh and packed stream differ from the checked extents".into());
    }
    let mesh = memory.capture(mesh_view.extent, "GS8661 complete mesh")?;
    let packed = memory.capture(
        range((packed_root << 4) & (LIMIT - 1), PACKED_BYTES, 16)?,
        "GS8661 packed vertices",
    )?;

    let previous = memory.descriptor(frame, 0x10, 64, RECORDS, "GS8661 previous transforms")?;
    let current = memory.descriptor(frame, 0x30, 64, RECORDS, "GS8661 current transforms")?;
    let remaps = memory.descriptor(frame, 0x60, 4, RECORDS, "GS8661 object remap table")?;
    let masks = memory.descriptor(frame, 0x70, 4, RECORDS, "GS8661 object masks")?;
    let mut attributes = [0; INLINE_ITEMS_PER_POINT];
    // With one cluster, even inactive lanes' initial cluster header reads stay in
    // that cluster. The shader masks vertex lanes before reading per-item data.
    let active_attributes = &mut attributes[..items as usize];
    for (row, attribute) in active_attributes.iter_mut().enumerate() {
        let remap = words::<1>(memory.input(
            remaps.record(row as u32, 4)?,
            "GS8661 object remap",
        )?)[0];
        let object = select_row(
            remap,
            WorldPaletteRow::Fallback,
            current.count.min(previous.count),
        )?;
        let transform = memory.input(current.record(object, 64)?, "GS8661 current transform")?;
        *attribute = words::<1>(&transform[0x34..0x38])[0];
        if !finite(&transform[..48])
            || !finite(memory.input(previous.record(object, 48)?, "GS8661 previous transform")?)
        {
            return Err("GS8661 object transform contains nonfinite values".into());
        }
        memory.input(masks.record(object >> 5, 4)?, "GS8661 object mask")?;
    }

    let scale = memory.descriptor(frame, 0x50, 1, RAW, "GS8661 frame scale")?;
    let matrices = address(words(
        memory.input(at(frame, 0x80, 8, 8)?, "GS8661 frame pointer")?,
    ));
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "GS8661 frame scale")?)
        || !finite(memory.input(at(matrices, 0xd0, 16, 4)?, "GS8661 world origin")?)
        || !finite(memory.input(at(matrices, 0x160, 128, 4)?, "GS8661 world matrices")?)
    {
        return Err("GS8661 frame transform contains nonfinite values".into());
    }

    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GS8661 global textures")?;
    if textures.count != 131_072 {
        return Err("GS8661 global texture table differs from the checked profile".into());
    }
    let slot = words::<1>(memory.input(
        materials.window(u64::from(user[11]) + 4, 4, 4)?,
        "GS8661 material atlas selector",
    )?)[0];
    let image_index = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_span = textures.record(image_index, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "GS8661 material atlas T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() != ATLAS_WIDTH
        || image.is_null()
    {
        return Err("GS8661 needs the checked linear RGBA8 sRGB atlas".into());
    }
    for &attribute in active_attributes.iter() {
        check_mesh(&mesh.bytes, &packed.bytes, image.width(), attribute)?;
    }
    memory.inputs.extend([mesh, packed]);
    let backing = memory.capture(
        range(image.base_field(), 256, 256)?,
        "GS8661 material atlas",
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
