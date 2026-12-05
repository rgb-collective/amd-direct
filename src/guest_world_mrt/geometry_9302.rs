//! Checked resources for standalone GS9302 skinned draws.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, RAW, RECORDS, Reader, address, at,
    finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{
        GS9302_MAX_INLINE_OBJECTS, GS9302_MAX_POSE_ROWS_PER_POINT, Gs9302GroupSelector,
        Gs9302MeshCheck, Gs9302Object, PaletteRowSelector, WorldPaletteRow,
    },
    tile,
};

const MAX_GEOMETRY_BYTES: u64 = 0x20000;

pub(in super::super) fn validate_geometry_9302(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs9302MeshCheck<'_>,
    select_group: &mut Gs9302GroupSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let code = lower(text, GeometryProgram::Gs9302)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    let draw_root = address([user[6], user[7]]);
    let draw = address(words(
        memory.input(range(draw_root, 8, 8)?, "GS9302 draw pointer")?,
    ));

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "GS9302 material records")?;
    let group_objects = if user[10] != 0 {
        if points != 1 {
            return Err("GS9302 inline geometry requires one point".into());
        }
        let group_offset = select_group(user[10], None)?;
        let tag = words::<1>(memory.input(
            materials.window(u64::from(group_offset), 4, 4)?,
            "GS9302 grouped tag",
        )?)[0];
        let objects = select_group(user[10], Some(tag))?;
        if !(1..=GS9302_MAX_INLINE_OBJECTS).contains(&objects)
            || (objects == 3 && (user[10] >> 29, tag) != (2, 0x0001_ffff))
        {
            return Err("GS9302 GPU proof returned an invalid inline object count".into());
        }
        Some(objects)
    } else {
        None
    };
    if group_objects.is_none() && !(1..=2).contains(&points) {
        return Err("GS9302 direct geometry requires one or two points".into());
    }
    let mesh_items = group_objects.unwrap_or(points);

    let mesh_view = memory.descriptor(frame, 0x50, 1, RAW, "GS9302 mesh")?;
    let mesh_bytes = mesh_view.extent.end - mesh_view.extent.start;
    let packed_root = address([user[8], user[9]]);
    let packed_bytes = (packed_root >> 44) << 4;
    if !mesh_bytes.is_multiple_of(4)
        || !(28..=MAX_GEOMETRY_BYTES).contains(&mesh_bytes)
        || !(128..=MAX_GEOMETRY_BYTES).contains(&packed_bytes)
        || (group_objects == Some(3) && (mesh_bytes, packed_bytes) != (0x90, 0x3c0))
    {
        return Err("GS9302 mesh or packed extent exceeds its checked bounds".into());
    }
    let mesh = memory.capture(mesh_view.extent, "GS9302 complete mesh")?;
    let packed = memory.capture(
        range((packed_root << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "GS9302 packed vertices",
    )?;
    let object_rows = if let Some(objects) = group_objects {
        objects
    } else if points == 2 {
        let header = words::<1>(&mesh.bytes[..4])[0];
        select_row(header, WorldPaletteRow::Gs9302Mesh, 3)?
    } else {
        1
    };
    if !(1..=mesh_items).contains(&object_rows) {
        return Err("GS9302 GPU proof returned an invalid remap count".into());
    }

    let attributes = memory.descriptor(frame, 0x40, 64, RECORDS, "GS9302 object attributes")?;
    let previous = memory.descriptor(
        frame,
        0x10,
        64,
        RECORDS,
        "GS9302 previous object transforms",
    )?;
    let current_bases = memory.descriptor(frame, 0x70, 4, RECORDS, "GS9302 current pose bases")?;
    let previous_bases =
        memory.descriptor(frame, 0x30, 4, RECORDS, "GS9302 previous pose bases")?;
    let remaps = memory.descriptor(frame, 0x80, 4, RECORDS, "GS9302 object remap table")?;
    let masks = memory.descriptor(frame, 0x90, 4, RECORDS, "GS9302 object masks")?;
    let object_count = attributes
        .count
        .min(previous.count)
        .min(current_bases.count)
        .min(previous_bases.count);
    let mut objects = [Gs9302Object::default(); GS9302_MAX_INLINE_OBJECTS as usize];
    let objects = &mut objects[..object_rows as usize];
    for (remap_row, staged) in objects.iter_mut().enumerate() {
        let remap =
            words::<1>(memory.input(remaps.record(remap_row as u32, 4)?, "GS9302 object remap")?)
                [0];
        let object = select_row(remap, WorldPaletteRow::Fallback, object_count)?;
        let current_attributes =
            memory.input(attributes.record(object, 64)?, "GS9302 object attributes")?;
        if !finite(&current_attributes[..48]) {
            return Err("GS9302 current object transform contains nonfinite values".into());
        }
        staged.atlas_attributes = words::<1>(&current_attributes[0x34..0x38])[0];
        if !finite(memory.input(
            previous.record(object, 48)?,
            "GS9302 previous object transform",
        )?) {
            return Err("GS9302 previous object transform contains nonfinite values".into());
        }
        let mask = select_row(object >> 5, WorldPaletteRow::Entity, masks.count)?;
        memory.input(masks.record(mask, 4)?, "GS9302 object mask")?;
        staged.pose_bases = [
            words::<1>(memory.input(current_bases.record(object, 4)?, "GS9302 current pose base")?)
                [0],
            words::<1>(memory.input(
                previous_bases.record(object, 4)?,
                "GS9302 previous pose base",
            )?)[0],
        ];
    }

    let controls = memory.descriptor(frame, 0, 1, RAW, "GS9302 pose controls")?;
    let pose_mode = words::<1>(memory.input(controls.window(0x58, 4, 4)?, "GS9302 pose mode")?)[0];
    if pose_mode != 1 {
        return Err("GS9302 requires the verified current and previous pose mode".into());
    }
    let defaults = words(memory.input(controls.window(0x30, 8, 4)?, "GS9302 default pose bases")?);
    let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "GS9302 pose palette")?;

    let scalar = memory.descriptor(frame, 0x20, 1, RAW, "GS9302 entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GS9302 entity records")?;
    let entity = words::<1>(memory.input(scalar.window(0x14, 4, 4)?, "GS9302 entity index")?)[0];
    let entity_index = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let entity_start = entities.record(entity_index, 8)?.start;
    let source = words::<1>(memory.input(at(entity_start, 4, 4, 4)?, "GS9302 entity UV word")?)[0];
    let uv_mode = words::<1>(memory.input(at(draw, 0x2c, 4, 4)?, "GS9302 draw UV mode")?)[0];
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "GS9302 UV coefficients")?;
    let uv_offset = select_row(source, WorldPaletteRow::Uv { mode_bits: uv_mode }, uv.count)?;
    if uv_offset != u32::MAX {
        let offset = u64::from(uv_offset);
        if !finite(memory.input(uv.window(offset, 12, 4)?, "GS9302 current UV coefficients")?)
            || !finite(memory.input(
                uv.window(offset + 48, 12, 4)?,
                "GS9302 previous UV coefficients",
            )?)
        {
            return Err("GS9302 UV coefficients contain nonfinite values".into());
        }
    }

    let scale = memory.descriptor(frame, 0x60, 1, RAW, "GS9302 frame scale")?;
    let matrices = address(words(
        memory.input(at(frame, 0xb0, 8, 8)?, "GS9302 frame matrices pointer")?,
    ));
    let origins = memory.input(at(matrices, 0xd0, 16, 4)?, "GS9302 world origin")?;
    if !finite(&origins[..8])
        || !finite(memory.input(scale.window(0x44, 8, 4)?, "GS9302 scale factors")?)
        || !finite(memory.input(at(matrices, 0x160, 128, 4)?, "GS9302 world matrices")?)
    {
        return Err("GS9302 world transform contains nonfinite values".into());
    }

    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GS9302 global textures")?;
    if textures.count != 131_072 {
        return Err("GS9302 global texture table differs from its verified profile".into());
    }
    let material_offset = user[11]
        .checked_add(8)
        .ok_or("GS9302 material offset overflows")?;
    let slot = words::<1>(memory.input(
        materials.window(u64::from(material_offset), 4, 4)?,
        "GS9302 material texture selector",
    )?)[0];
    let texture = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_span = textures.record(texture, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "GS9302 material T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("GS9302 needs a checked linear RGBA8 sRGB 1D atlas".into());
    }
    let rows = check_mesh(
        &mesh.bytes,
        &packed.bytes,
        mesh_items,
        image.width(),
        objects,
        defaults,
        palette.count,
        group_objects.is_some(),
    )?;
    if !(1..=mesh_items as usize * GS9302_MAX_POSE_ROWS_PER_POINT).contains(&rows.len())
        || !rows.windows(2).all(|pair| pair[0] < pair[1])
    {
        return Err("GS9302 GPU proof returned invalid pose rows".into());
    }
    for row in rows {
        if !finite(memory.input(palette.record(row, 48)?, "GS9302 reached pose palette row")?) {
            return Err("GS9302 pose palette row contains nonfinite values".into());
        }
    }

    memory.inputs.extend([mesh, packed]);
    let format = tile::format(image.format()).ok_or("GS9302 atlas format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "GS9302 material atlas",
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
