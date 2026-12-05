//! Immutable input closure for the authenticated GS6DCE selector-zero draw.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, RAW, RECORDS, Reader, address, at,
    finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{Gs9302Object, PaletteRowSelector, WorldPaletteRow},
    tile,
};

pub const GS6DCE_MAX_POINTS: u32 = 128;
pub type Gs6dceRemapCount<'a> = dyn FnMut(&[u8], u32, u32) -> Result<u32, String> + 'a;
pub type Gs6dceMeshCheck<'a> = dyn FnMut(&[u8], &[u8], u32, u32, &[Gs9302Object], [u32; 2], u32, bool) -> Result<Vec<u32>, String>
    + 'a;

pub(in super::super) fn prepare_6dce(
    text: &[u32],
    user: &[u32; 32],
    arguments: [u32; 4],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    remap_count: &mut Gs6dceRemapCount<'_>,
    check_mesh: &mut Gs6dceMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let [points @ 1..=GS6DCE_MAX_POINTS, 1, 0, 0] = arguments else {
        return Err("GS6DCE requires bounded standalone point arguments".into());
    };
    if user[10] != 0 {
        return Err("GS6DCE requires its selector-zero branch".into());
    }
    let code = lower(text, GeometryProgram::Gs6Dce)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);

    let mesh = memory.descriptor(frame, 0x50, 1, RAW, "GS6DCE mesh V#")?;
    let mesh_bytes = mesh.extent.end - mesh.extent.start;
    let packed = address([user[8], user[9]]);
    let packed_bytes = (packed >> 44) << 4;
    if !(28..=0x20000).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=0x20000).contains(&packed_bytes)
    {
        return Err("GS6DCE mesh or packed extent exceeds the checked bounds".into());
    }
    let mesh_index = memory.inputs.len();
    memory.input(mesh.extent, "GS6DCE complete mesh")?;
    let packed_index = memory.inputs.len();
    memory.input(
        range((packed << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "GS6DCE packed vertices",
    )?;

    let controls = memory.descriptor(frame, 0x0, 1, RAW, "GS6DCE pose controls V#")?;
    let defaults = words(memory.input(controls.window(0x30, 8, 4)?, "GS6DCE default pose bases")?);
    let [flags] =
        words(memory.input(controls.window(0x58, 4, 4)?, "GS6DCE previous pose control")?);
    let previous = flags & 1 != 0;
    let current = memory.descriptor(frame, 0x40, 64, RECORDS, "GS6DCE current transforms V#")?;
    let current_bases =
        memory.descriptor(frame, 0x70, 4, RECORDS, "GS6DCE current pose bases V#")?;
    let remaps = memory.descriptor(frame, 0x80, 4, RECORDS, "GS6DCE object remaps V#")?;
    let masks = memory.descriptor(frame, 0x90, 4, RECORDS, "GS6DCE object masks V#")?;
    let previous_views = if previous {
        Some((
            memory.descriptor(frame, 0x10, 64, RECORDS, "GS6DCE previous transforms V#")?,
            memory.descriptor(frame, 0x30, 4, RECORDS, "GS6DCE previous pose bases V#")?,
        ))
    } else {
        None
    };
    let count = remap_count(&memory.inputs[mesh_index].bytes, points, remaps.count)?;
    if !(1..=points.min(remaps.count)).contains(&count) {
        return Err("GS6DCE native remap proof returned an invalid prefix".into());
    }
    let mut object_count = current
        .count
        .min(current_bases.count)
        .min(masks.count.saturating_mul(u32::BITS));
    if let Some((transforms, bases)) = &previous_views {
        object_count = object_count.min(transforms.count).min(bases.count);
    }
    let mut objects = Vec::with_capacity(count as usize);
    for row in 0..count {
        let [remap] = words(memory.input(remaps.record(row, 4)?, "GS6DCE object remap")?);
        let object = select_row(remap, WorldPaletteRow::Fallback, object_count)?;
        let transform = memory.input(current.record(object, 64)?, "GS6DCE current transform")?;
        if !finite(&transform[..48]) {
            return Err("GS6DCE current transform contains nonfinite values".into());
        }
        let [atlas_attributes] = words(&transform[0x34..0x38]);
        memory.input(masks.record(object >> 5, 4)?, "GS6DCE object mask")?;
        let [current_base] =
            words(memory.input(current_bases.record(object, 4)?, "GS6DCE current pose base")?);
        let previous_base = if let Some((transforms, bases)) = &previous_views {
            if !finite(memory.input(transforms.record(object, 48)?, "GS6DCE previous transform")?) {
                return Err("GS6DCE previous transform contains nonfinite values".into());
            }
            words::<1>(memory.input(bases.record(object, 4)?, "GS6DCE previous pose base")?)[0]
        } else {
            0
        };
        objects.push(Gs9302Object {
            atlas_attributes,
            pose_bases: [current_base, previous_base],
        });
    }
    let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "GS6DCE skin palette V#")?;

    let draw_ptr = address([user[6], user[7]]);
    let draw = address(words(
        memory.input(range(draw_ptr, 8, 8)?, "GS6DCE draw controls pointer")?,
    ));
    let [uv_mode] = words(memory.input(at(draw, 0x2c, 4, 4)?, "GS6DCE draw UV mode")?);
    let entity_index = memory.descriptor(frame, 0x20, 1, RAW, "GS6DCE local entity V#")?;
    let [entity] = words(memory.input(entity_index.window(0x14, 4, 4)?, "GS6DCE entity index")?);
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GS6DCE scene entities V#")?;
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let [uv_row] = words(memory.input(
        at(entities.record(entity, 48)?.start, 0x4, 4, 4)?,
        "GS6DCE entity UV row",
    )?);
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "GS6DCE UV coefficients V#")?;
    let uv_offset = select_row(uv_row, WorldPaletteRow::Uv { mode_bits: uv_mode }, uv.count)?;
    if uv_offset != u32::MAX
        && (!finite(memory.input(
            uv.window(u64::from(uv_offset), 12, 4)?,
            "GS6DCE U coefficients",
        )?) || !finite(memory.input(
            uv.window(u64::from(uv_offset) + 48, 12, 4)?,
            "GS6DCE V coefficients",
        )?))
    {
        return Err("GS6DCE UV coefficients contain nonfinite values".into());
    }

    let scales = memory.descriptor(frame, 0x60, 1, RAW, "GS6DCE frame scale V#")?;
    let matrices = address(words(
        memory.input(at(frame, 0xb0, 8, 8)?, "GS6DCE frame matrix pointer")?,
    ));
    let origin = memory.input(at(matrices, 0xd0, 16, 4)?, "GS6DCE origin")?;
    if !finite(&origin[..12])
        || !finite(memory.input(scales.window(0x44, 8, 4)?, "GS6DCE frame scales")?)
        || !finite(memory.input(
            at(matrices, 0x160, if previous { 128 } else { 64 }, 4)?,
            "GS6DCE frame matrices",
        )?)
        || !finite(memory.input(at(draw, 0x7c, 4, 4)?, "GS6DCE UV application control")?)
    {
        return Err("GS6DCE frame or UV transform contains nonfinite values".into());
    }

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "GS6DCE scene material arena")?;
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GS6DCE global textures V#")?;
    let [slot] = words(memory.input(
        materials.window(u64::from(user[11]) + 8, 4, 4)?,
        "GS6DCE material atlas ID",
    )?);
    let slot = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_window = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_window.start;
    let descriptor = words(memory.input(descriptor_window, "GS6DCE atlas T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("GS6DCE atlas differs from a bounded linear RGBA8 sRGB image".into());
    }
    let rows = check_mesh(
        &memory.inputs[mesh_index].bytes,
        &memory.inputs[packed_index].bytes,
        points,
        image.width(),
        &objects,
        defaults,
        palette.count,
        previous,
    )?;
    if rows.is_empty()
        || rows.len() > points as usize * 1024
        || !rows.windows(2).all(|pair| pair[0] < pair[1])
    {
        return Err("GS6DCE native proof returned invalid skin palette rows".into());
    }
    for row in rows {
        if !finite(memory.input(palette.record(row, 48)?, "GS6DCE reached skin palette row")?) {
            return Err("GS6DCE reached a nonfinite skin palette row".into());
        }
    }
    let format = tile::format(image.format()).ok_or("GS6DCE atlas format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "GS6DCE atlas",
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
    fn lower_original_gs6dce() {
        let Some(path) = std::env::var_os("NEO_GS6DCE_CAPTURE") else {
            return;
        };
        let source = std::fs::read(path).unwrap();
        let code: Vec<_> = source
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let native = super::lower(&code, super::GeometryProgram::Gs6Dce).unwrap();
        assert_eq!(native.len(), 1857);
        let mut wrong = code;
        wrong[10] ^= 1;
        assert!(super::lower(&wrong, super::GeometryProgram::Gs6Dce).is_err());
    }
}
