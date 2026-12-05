//! Checked resource closure for standalone direct, grouped and compact-list GSF7CA.

use super::{
    GeometryPlan, GeometryProgram, GeometryTexture, LIMIT, LIST_RECORDS, MAX_PACKED_BYTES,
    RAW, RECORDS, Reader, address, at, finite, lower, range, words,
};
use crate::{
    guest_texture::TSharp,
    guest_world_mrt::{
        F7CA_COMPACT_BLOCK_WORDS, F7caGroupSelector, F7caIndexedMeshCheck, F7caMeshCheck,
        F7caTokenSelector, PaletteRowSelector, WorldPaletteRow, check_f7ca_arguments,
    },
    tile,
};
use std::{collections::BTreeMap, ops::Range};

const MESH_BYTES_MAX: u64 = 0x20000;
const GS93F3_FOLDED8_MEMBERS: u64 = 8;

pub(in super::super) struct F7caChecks<'a> {
    pub check_mesh: &'a mut F7caMeshCheck<'a>,
    pub select_group: &'a mut F7caGroupSelector<'a>,
    pub select_indexed_group: &'a mut F7caGroupSelector<'a>,
    pub select_indexed_token: &'a mut F7caTokenSelector<'a>,
    pub check_indexed_mesh: &'a mut F7caIndexedMeshCheck<'a>,
    pub select_row: &'a mut PaletteRowSelector<'a>,
}

pub(in super::super) fn validate_geometry_f7ca(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    published: Option<Range<u64>>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: F7caChecks<'_>,
) -> Result<GeometryPlan, String> {
    let selector = user[10];
    check_f7ca_arguments(points, selector, [points, 1, 0, 0])?;
    if published.is_some() != (selector & 0xf800_0000 == 0x1800_0000) {
        return Err("GSF7CA indexed mode requires its exact published compact list".into());
    }
    validate_geometry(
        text,
        user,
        points,
        published,
        read,
        checks,
        GeometryProgram::GsF7ca,
    )
}

pub(in super::super) fn validate_geometry_93f3(
    text: &[u32],
    user: &[u32; 32],
    arguments: [u32; 4],
    published: Option<Range<u64>>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: F7caChecks<'_>,
) -> Result<GeometryPlan, String> {
    let selector = user[10];
    let points = arguments[0];
    crate::gfx::check_gs93f3_arguments(points, selector, arguments)?;
    // Selector zero bypasses the arena tag and compact list.
    if published.is_some() != (selector != 0) {
        return Err("GS93F3 compact list does not match its checked selector".into());
    }
    if selector & 0xf800_0000 == 0x5800_0000
        && !published.as_ref().is_some_and(|range| {
            range.start.is_multiple_of(4)
                && range.end.checked_sub(range.start) == Some(GS93F3_FOLDED8_MEMBERS * 4)
        })
    {
        return Err("GS93F3 requires its released eight-member folded list".into());
    }
    validate_geometry(text, user, points, published, read, checks, GeometryProgram::Gs93f3)
}

pub(in super::super) fn validate_geometry_74df(
    text: &[u32],
    user: &[u32; 32],
    arguments: [u32; 4],
    published: Option<Range<u64>>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: F7caChecks<'_>,
) -> Result<GeometryPlan, String> {
    let compact_words = published.as_ref().is_some_and(|range| {
        range.start.is_multiple_of(4) && matches!(range.end.checked_sub(range.start), Some(4 | 12))
    });
    if arguments != [1, 1, 0, 0] || user[10] & 0xf800_0000 != 0x5800_0000 || !compact_words {
        return Err("GS74DF requires one point and its released folded items".into());
    }
    validate_geometry(text, user, 1, published, read, checks, GeometryProgram::Gs74df)
}

fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    published: Option<Range<u64>>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: F7caChecks<'_>,
    program: GeometryProgram,
) -> Result<GeometryPlan, String> {
    let selector = user[10];
    let grouped = selector != 0;
    let folded8 = program == GeometryProgram::Gs93f3 && selector & 0xf800_0000 == 0x5800_0000;
    let folded = program == GeometryProgram::Gs74df || folded8;
    let compact_items = if folded {
        let published = published.as_ref().ok_or("world draw needs its retired folded list")?;
        (published.end - published.start) / 4
    } else {
        u64::from(points)
    };
    let uv_control = if matches!(program, GeometryProgram::Gs93f3 | GeometryProgram::Gs74df) {
        0x24
    } else {
        0x2c
    };
    let F7caChecks {
        check_mesh,
        select_group,
        select_indexed_group,
        select_indexed_token,
        check_indexed_mesh,
        select_row,
    } = checks;
    let code = lower(text, program)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    let draw = address([user[6], user[7]]);
    let draw_child = address(words(
        memory.input(range(draw, 8, 8)?, "F7CA draw pointer")?,
    ));
    let uv_mode = words::<1>(memory.input(at(draw_child, uv_control, 4, 4)?, "F7CA UV mode")?)[0];

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "F7CA material records")?;
    let (compact_tokens, inline_objects) = if grouped {
        let select = if published.is_some() {
            select_indexed_group
        } else {
            select_group
        };
        let offset = select(selector, None)?;
        let control = words::<1>(memory.input(
            materials.window(u64::from(offset), 4, 4)?,
            "F7CA grouped tag",
        )?)[0];
        let selected = select(selector, Some(control))?;
        // The shader loads this V# before checking the inline-cluster sentinel.
        let list_table = memory.descriptor(global, 0x20, 16, RECORDS, "F7CA cull list table")?;
        if list_table.count != 196_608 {
            return Err("GSF7CA cull-list V# differs from its measured profile".into());
        }
        if let Some(published) = published {
            let state = memory.descriptor(scene, 0x320, 0x7fc, RECORDS, "F7CA scene state")?;
            if state.count != 1 {
                return Err("GSF7CA indexed scene state differs from the checked profile".into());
            }
            let slot = words::<1>(memory.input(
                state.window(0x7f8, 4, 4)?,
                "F7CA compact list slot",
            )?)[0];
            let slot = select_row(slot, WorldPaletteRow::Entity, list_table.count)?;
            let raw = words(memory.input(list_table.record(slot, 16)?, "F7CA compact list V#")?);
            let view = super::View::checked(raw, 4, LIST_RECORDS, "F7CA compact list")?;
            if !selected.is_multiple_of(F7CA_COMPACT_BLOCK_WORDS) {
                return Err("GSF7CA compact list does not start at an allocation block".into());
            }
            if folded && u64::from(control >> 15) != compact_items {
                return Err("world folded count differs from the released compact extent".into());
            }
            let source = view.window(u64::from(selected) * 4, compact_items * 4, 4)?;
            if source != published {
                return Err("GSF7CA selected compact list differs from its retired producer".into());
            }
            let tokens = memory
                .input(source, "F7CA retired compact list")?
                .chunks_exact(4)
                .map(|bytes| words::<1>(bytes)[0])
                .collect::<Vec<_>>();
            (tokens, None)
        } else {
            (Vec::new(), Some(selected))
        }
    } else {
        (Vec::new(), None)
    };

    let mesh_view = memory.descriptor(frame, 0x40, 1, RAW, "F7CA mesh")?;
    let mesh_bytes = mesh_view.extent.end - mesh_view.extent.start;
    let packed_root = address([user[8], user[9]]);
    let packed_bytes = (packed_root >> 44) << 4;
    if program == GeometryProgram::Gs74df
        && compact_items == 1
        && (mesh_bytes != 0x80 || packed_bytes != 0x2c0)
    {
        return Err("GS74DF mesh and packed extents differ from the verified single-cluster layout".into());
    }
    if !(12..=MESH_BYTES_MAX).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=MAX_PACKED_BYTES).contains(&packed_bytes)
    {
        return Err("GSF7CA mesh or packed extent exceeds its checked bounds".into());
    }
    let mesh = memory.capture(mesh_view.extent, "F7CA complete mesh")?;
    let packed = memory.capture(
        range((packed_root << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "F7CA packed vertices",
    )?;

    let objects = memory.descriptor(frame, 0x60, 4, RECORDS, "F7CA object remap")?;
    let header = words::<1>(&mesh.bytes[..4])[0];
    let remap_rows = if compact_tokens.is_empty() {
        let object_rows = if let Some(objects) = inline_objects {
            objects
        } else if points > 1 && !grouped {
            // The direct shader uses the remainder for the cluster and the quotient
            // for the object remap, with one or two complete traversals.
            select_row(header, WorldPaletteRow::F7caMesh { points }, 3)?
        } else {
            1
        };
        if !(1..=2).contains(&object_rows) {
            return Err("GSF7CA requires one or two checked object remap rows".into());
        }
        (0..object_rows).collect::<Vec<_>>()
    } else {
        compact_tokens
            .iter()
            .map(|&token| select_indexed_token(token, header, objects.count).map(|[_, remap]| remap))
            .collect::<Result<Vec<_>, _>>()?
    };
    let transforms = memory.descriptor(frame, 0x10, 64, RECORDS, "F7CA object transforms")?;
    let attributes = memory.descriptor(frame, 0x30, 64, RECORDS, "F7CA object attributes")?;
    let masks = memory.descriptor(frame, 0x70, 4, RECORDS, "F7CA object mask")?;
    let mut atlas_attributes = Vec::with_capacity(remap_rows.len());
    let mut remap_attributes = BTreeMap::new();
    let mut object_attributes = BTreeMap::new();
    for remap_index in remap_rows {
        if let Some(&attribute) = remap_attributes.get(&remap_index) {
            atlas_attributes.push(attribute);
            continue;
        }
        let remap = words::<1>(
            memory.input(objects.record(remap_index, 4)?, "F7CA remap record")?,
        )[0];
        let object = select_row(
            remap,
            WorldPaletteRow::Fallback,
            transforms.count.min(attributes.count),
        )?;
        if let Some(&attribute) = object_attributes.get(&object) {
            remap_attributes.insert(remap_index, attribute);
            atlas_attributes.push(attribute);
            continue;
        }
        let object_record = attributes.record(object, 64)?;
        if !finite(memory.input(
            transforms.record(object, 48)?,
            "F7CA object transformation rows",
        )?) || !finite(memory.input(
            at(object_record.start, 0, 48, 4)?,
            "F7CA object attribute vectors",
        )?) {
            return Err("GSF7CA object matrices contain nonfinite values".into());
        }
        let atlas_attribute = words::<1>(memory.input(
            at(object_record.start, 0x34, 4, 4)?,
            "F7CA object packed color and atlas row",
        )?)[0];
        memory.input(
            at(object_record.start, 0x3c, 4, 4)?,
            "F7CA object color bytes",
        )?;
        let mask_index = select_row(object >> 5, WorldPaletteRow::Entity, masks.count)?;
        memory.input(masks.record(mask_index, 4)?, "F7CA object mask DWORD")?;
        object_attributes.insert(object, atlas_attribute);
        remap_attributes.insert(remap_index, atlas_attribute);
        atlas_attributes.push(atlas_attribute);
    }

    let scalar = memory.descriptor(frame, 0x20, 1, RAW, "F7CA entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "F7CA entity records")?;
    let entity = words::<1>(memory.input(scalar.window(0x14, 4, 4)?, "F7CA entity index")?)[0];
    let entity_index = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let row = entities.record(entity_index, 8)?;
    let source = words::<1>(memory.input(at(row.start, 4, 4, 4)?, "F7CA entity UV word")?)[0];
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "F7CA UV coefficients")?;
    let uv_offset = select_row(source, WorldPaletteRow::Uv { mode_bits: uv_mode }, uv.count)?;
    if uv_offset != u32::MAX {
        let offset = u64::from(uv_offset);
        if !finite(memory.input(uv.window(offset, 12, 4)?, "F7CA current UV coefficients")?)
            || !finite(memory.input(
                uv.window(offset + 48, 12, 4)?,
                "F7CA previous UV coefficients",
            )?)
        {
            return Err("GSF7CA UV coefficients contain nonfinite values".into());
        }
    }

    let scale = memory.descriptor(frame, 0x50, 1, RAW, "F7CA frame scale")?;
    let matrices = address(words(
        memory.input(at(frame, 0x90, 8, 8)?, "F7CA frame matrices pointer")?,
    ));
    let origins = memory.input(at(matrices, 0xd0, 16, 4)?, "F7CA world origin")?;
    if !finite(&origins[..8])
        || !finite(memory.input(scale.window(0x44, 8, 4)?, "F7CA scale factors")?)
        || !finite(memory.input(at(matrices, 0x160, 128, 4)?, "F7CA world matrices")?)
    {
        return Err("GSF7CA world transform contains nonfinite values".into());
    }

    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "F7CA global textures")?;
    let material_offset = user[11]
        .checked_add(8)
        .ok_or("GSF7CA material offset overflows")?;
    let slot = words::<1>(memory.input(
        materials.window(u64::from(material_offset), 4, 4)?,
        "F7CA material texture selector",
    )?)[0];
    let texture = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    if textures.count != 131_072 {
        return Err("GSF7CA global texture table differs from its verified profile".into());
    }
    let descriptor_span = textures.record(texture, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "F7CA material T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("GSF7CA needs a checked linear RGBA8 sRGB 1D atlas".into());
    }
    if compact_tokens.is_empty() {
        check_mesh(
            &mesh.bytes,
            &packed.bytes,
            inline_objects.unwrap_or(points),
            image.width(),
            &atlas_attributes,
            grouped,
        )?;
    } else {
        for (token, atlas_attribute) in compact_tokens.into_iter().zip(atlas_attributes) {
            check_indexed_mesh(&mesh.bytes, &packed.bytes, image.width(), atlas_attribute, token)?;
        }
    }
    memory.inputs.extend([mesh, packed]);
    let format = tile::format(image.format()).ok_or("GSF7CA atlas format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let backing = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "F7CA material atlas",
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
