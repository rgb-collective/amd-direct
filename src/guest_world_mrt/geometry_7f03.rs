//! Checked resources for the captured GS7F03 inline grouped draws.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, RAW, RECORDS, Reader, address, at,
    finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{
        GS7F03_MAX_INLINE_ITEMS, GS9302_MAX_POSE_ROWS_PER_POINT, Gs7f03MeshCheck, Gs9302GroupSelector, Gs9302Object,
        PaletteRowSelector, WorldPaletteRow,
    },
    tile,
};

const MESH_BYTES: u64 = 0x150;
const PACKED_BYTES: u64 = 0xad0;
const ATLAS_WIDTH: u32 = 133;

fn inline_items(points: u32, items: u32) -> Result<usize, String> {
    // Each point emits two inline objects except for a possible single final object.
    if !(1..=GS7F03_MAX_INLINE_ITEMS).contains(&items) || items.div_ceil(2) != points {
        return Err("GS7F03 inline tag differs from the checked point count".into());
    }
    Ok(items as usize)
}

pub(in super::super) fn validate_geometry_7f03(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs7f03MeshCheck<'_>,
    select_group: &mut Gs9302GroupSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let code = lower(text, GeometryProgram::Gs7F03)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "GS7F03 scene arena")?;
    let tag_offset = select_group(user[10], None)?;
    let tag = words::<1>(memory.input(
        materials.window(u64::from(tag_offset), 4, 4)?,
        "GS7F03 inline group tag",
    )?)[0];
    let items = inline_items(points, select_group(user[10], Some(tag))?)?;

    let mesh_view = memory.descriptor(frame, 0x50, 1, RAW, "GS7F03 mesh")?;
    let packed_root = address([user[8], user[9]]);
    if mesh_view.extent.end - mesh_view.extent.start != MESH_BYTES
        || (packed_root >> 44) << 4 != PACKED_BYTES
    {
        return Err("GS7F03 mesh and packed stream extents differ from the verified group".into());
    }
    let mesh = memory.capture(mesh_view.extent, "GS7F03 complete mesh")?;
    let packed = memory.capture(
        range((packed_root << 4) & (LIMIT - 1), PACKED_BYTES, 16)?,
        "GS7F03 packed vertices",
    )?;

    let attributes =
        memory.descriptor(frame, 0x40, 64, RECORDS, "GS7F03 current object transforms")?;
    let previous = memory.descriptor(
        frame,
        0x10,
        64,
        RECORDS,
        "GS7F03 previous object transforms",
    )?;
    let current_bases = memory.descriptor(frame, 0x70, 4, RECORDS, "GS7F03 current pose bases")?;
    let previous_bases =
        memory.descriptor(frame, 0x30, 4, RECORDS, "GS7F03 previous pose bases")?;
    let remaps = memory.descriptor(frame, 0x80, 4, RECORDS, "GS7F03 object remap table")?;
    let masks = memory.descriptor(frame, 0x90, 4, RECORDS, "GS7F03 object masks")?;
    let object_count = attributes
        .count
        .min(previous.count)
        .min(current_bases.count)
        .min(previous_bases.count)
        .min(u32::BITS);
    // The measured profile reaches only objects in the first mask DWORD.
    memory.input(masks.record(0, 4)?, "GS7F03 object mask")?;
    let mut object_storage = [Gs9302Object::default(); GS7F03_MAX_INLINE_ITEMS as usize];
    let objects = &mut object_storage[..items];
    for (row, object) in objects.iter_mut().enumerate() {
        let remap =
            words::<1>(memory.input(remaps.record(row as u32, 4)?, "GS7F03 object remap")?)[0];
        let id = select_row(remap, WorldPaletteRow::Fallback, object_count)?;
        let current = memory.input(
            attributes.record(id, 64)?,
            "GS7F03 current object transform",
        )?;
        if !finite(&current[..48]) {
            return Err("GS7F03 current object transform contains nonfinite values".into());
        }
        object.atlas_attributes = words::<1>(&current[0x34..0x38])[0];
        if !finite(memory.input(previous.record(id, 48)?, "GS7F03 previous object transform")?) {
            return Err("GS7F03 previous object transform contains nonfinite values".into());
        }
        object.pose_bases = [
            words::<1>(memory.input(current_bases.record(id, 4)?, "GS7F03 current pose base")?)[0],
            words::<1>(memory.input(previous_bases.record(id, 4)?, "GS7F03 previous pose base")?)
                [0],
        ];
    }

    let controls = memory.descriptor(frame, 0, 1, RAW, "GS7F03 pose controls")?;
    let defaults = words(memory.input(controls.window(0x30, 8, 4)?, "GS7F03 default pose bases")?);
    let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "GS7F03 pose palette")?;
    let scale = memory.descriptor(frame, 0x60, 1, RAW, "GS7F03 frame scale")?;
    let matrices = address(words(
        memory.input(at(frame, 0xa0, 8, 8)?, "GS7F03 frame matrices pointer")?,
    ));
    let origin = memory.input(at(matrices, 0xd0, 16, 4)?, "GS7F03 world origin")?;
    if !finite(&origin[..12])
        || !finite(memory.input(scale.window(0x44, 8, 4)?, "GS7F03 scale factors")?)
        || !finite(memory.input(at(matrices, 0x160, 128, 4)?, "GS7F03 world matrices")?)
    {
        return Err("GS7F03 world transform contains nonfinite values".into());
    }

    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GS7F03 global textures")?;
    if textures.count != 131_072 {
        return Err("GS7F03 global texture table differs from the verified profile".into());
    }
    let atlas_offset = u64::from(user[11]) + 4;
    let slot = words::<1>(memory.input(
        materials.window(atlas_offset, 4, 4)?,
        "GS7F03 material atlas selector",
    )?)[0];
    let texture = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_span = textures.record(texture, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "GS7F03 material atlas T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() != ATLAS_WIDTH
        || image.is_null()
    {
        return Err("GS7F03 needs the verified linear RGBA8 sRGB atlas".into());
    }
    let rows = check_mesh(
        &mesh.bytes,
        &packed.bytes,
        image.width(),
        objects,
        defaults,
        palette.count,
    )?;
    if !(1..=items * GS9302_MAX_POSE_ROWS_PER_POINT).contains(&rows.len())
        || !rows.windows(2).all(|pair| pair[0] < pair[1])
    {
        return Err("GS7F03 GPU proof returned invalid pose rows".into());
    }
    for row in rows {
        if !finite(memory.input(palette.record(row, 48)?, "GS7F03 reached pose palette row")?) {
            return Err("GS7F03 reached a nonfinite pose".into());
        }
    }
    memory.inputs.extend([mesh, packed]);
    let format = tile::format(image.format()).ok_or("GS7F03 atlas format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "GS7F03 material atlas",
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

#[cfg(test)]
mod tests {
    #[test]
    fn gs7f03_inline_group_covers_two_items_per_point_with_partial_tail() {
        use super::inline_items;

        for (points, items) in [
            (1, 1),
            (1, 2),
            (2, 3),
            (2, 4),
            (3, 5),
            (3, 6),
            (4, 7),
            (4, 8),
            (5, 9),
            (5, 10),
            (6, 11),
            (6, 12),
        ] {
            assert_eq!(inline_items(points, items).unwrap(), items as usize);
        }
        for (points, items) in [
            (0, 0),
            (1, 0),
            (1, 3),
            (3, 4),
            (4, 6),
            (4, 9),
            (5, 11),
            (6, 10),
            (6, 13),
            (7, 13),
            (6, u32::MAX),
        ] {
            assert!(inline_items(points, items).is_err());
        }
    }
}
