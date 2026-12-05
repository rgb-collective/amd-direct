//! Ordered geometry for the captured world pass that uses external vertex streams.

use super::{
    GeometryPlan, GeometryProgram, LIMIT, MAX_POINTS, RAW, RECORDS, Reader, View, address, at,
    checked_list, finite, lower, range, words,
};
use crate::guest_world_mrt::{
    Gs342bExternalSelector, Gs342bMeshCheck, PaletteRowSelector, WorldPaletteRow,
};
use std::ops::Range;

const MESH_BYTES_MAX: u64 = 0x20000;
const PACKED_BYTES_MAX: u64 = 0x90000;
const EXTERNAL_BYTES_MAX: u64 = 0xc0000;

/// Retains all immutable inputs used by the checked shader and its native mesh proof.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_geometry_342b(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_external: &mut Gs342bExternalSelector<'_>,
    check_mesh: &mut Gs342bMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    validate_geometry(
        GeometryProgram::Gs342b,
        text,
        user,
        expected_args,
        published_list,
        read,
        select_external,
        check_mesh,
        select_row,
    )
}

/// Retains the ordered GS3FF2 inputs after its native proof.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_geometry_3ff2(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_external: &mut Gs342bExternalSelector<'_>,
    check_mesh: &mut Gs342bMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    validate_geometry(
        GeometryProgram::Gs3Ff2,
        text,
        user,
        expected_args,
        published_list,
        read,
        select_external,
        check_mesh,
        select_row,
    )
}

/// Retains the ordered GS7AAE inputs after its native proof.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_geometry_7aae(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_external: &mut Gs342bExternalSelector<'_>,
    check_mesh: &mut Gs342bMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    validate_geometry(
        GeometryProgram::Gs7Aae,
        text,
        user,
        expected_args,
        published_list,
        read,
        select_external,
        check_mesh,
        select_row,
    )
}

/// Retains the ordered GSBB19 inputs after its native proof.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_geometry_bb19(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_external: &mut Gs342bExternalSelector<'_>,
    check_mesh: &mut Gs342bMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    validate_geometry(
        GeometryProgram::GsBb19,
        text,
        user,
        expected_args,
        published_list,
        read,
        select_external,
        check_mesh,
        select_row,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_geometry(
    program: GeometryProgram,
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_external: &mut Gs342bExternalSelector<'_>,
    check_mesh: &mut Gs342bMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let gs3ff2 = program == GeometryProgram::Gs3Ff2;
    let gs7aae = program == GeometryProgram::Gs7Aae;
    let gsbb19 = program == GeometryProgram::GsBb19;
    let shader = if gsbb19 {
        "GSBB19"
    } else if gs3ff2 {
        "GS3FF2"
    } else if gs7aae {
        "GS7AAE"
    } else {
        "GS342B"
    };
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = expected_args else {
        return Err(format!("{shader} requires a bounded ordered point list"));
    };
    let code = lower(text, program)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        Some(&mut *select_row),
    )?;
    let ordered_index = memory.inputs.len() - 1;
    let mesh_offset = if gs7aae || gsbb19 { 0x40 } else { 0x20 };
    let mesh_view = memory.descriptor(local, mesh_offset, 1, RAW, "external world mesh")?;
    let mesh_bytes = mesh_view.extent.end - mesh_view.extent.start;
    let packed_root = address([user[8], user[9]]);
    let packed_bytes = (packed_root >> 44) << 4;
    if !(12..=MESH_BYTES_MAX).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=PACKED_BYTES_MAX).contains(&packed_bytes)
    {
        return Err(format!(
            "{shader} mesh or packed extent exceeds its checked bounds"
        ));
    }
    let mesh = memory.capture(mesh_view.extent, "complete external mesh")?;
    let packed = memory.capture(
        range((packed_root << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "complete packed vertex stream",
    )?;

    let object = memory.descriptor(local, 0, 1, RAW, "external object controls")?;
    let (control, overlay_column) = if gs3ff2 {
        let control = memory.input(object.window(0x54, 4, 4)?, "external object control word")?;
        (control.try_into().unwrap(), None)
    } else {
        let controls =
            words::<4>(memory.input(object.window(0x48, 16, 4)?, "external object control words")?);
        (controls[3].to_le_bytes(), Some(controls[0]))
    };
    let (slot, header_offset) = select_external(control)?;
    if !matches!(slot, 0x210 | 0x540) || !header_offset.is_multiple_of(16) {
        return Err(format!(
            "{shader} native external selector returned an invalid result"
        ));
    }
    // Both V#s are scalar-loaded. The selected V# alone supplies vertex data.
    let small = words(memory.input(at(scene, 0x210, 16, 4)?, "small external V#")?);
    let large = words(memory.input(at(scene, 0x540, 16, 4)?, "large external V#")?);
    let descriptor = if slot == 0x210 { small } else { large };
    let view = View::checked(descriptor, 1, RAW, "selected external V#")?;
    let header = memory.capture(
        view.window(u64::from(header_offset), 4, 4)?,
        "external stream header",
    )?;
    let ordered = &memory.inputs[ordered_index];
    let windows = check_mesh(
        [
            (ordered.guest_va, &ordered.bytes),
            (mesh.guest_va, &mesh.bytes),
            (packed.guest_va, &packed.bytes),
        ],
        control,
        slot,
        descriptor,
        (header.guest_va, &header.bytes),
    )?;
    if windows.len() != points as usize {
        return Err(format!(
            "{shader} native external proof omitted an ordered point"
        ));
    }
    let mut windows: Vec<_> = windows.into_iter().flatten().collect();
    if windows.iter().any(|span| span.start >= span.end) {
        return Err(format!(
            "{shader} native external proof returned an empty window"
        ));
    }
    windows.sort_unstable_by_key(|span| span.start);
    let mut merged: Vec<Range<u32>> = Vec::new();
    for span in windows {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            merged.push(span);
        }
    }
    let external_bytes: u64 = merged
        .iter()
        .map(|span| u64::from(span.end - span.start))
        .sum();
    if external_bytes > EXTERNAL_BYTES_MAX {
        return Err(format!(
            "{shader} external windows exceed the checked byte budget"
        ));
    }
    memory.inputs.extend([mesh, packed, header]);
    for span in merged {
        memory.input(
            view.window(u64::from(span.start), u64::from(span.end - span.start), 4)?,
            "proved external vertices",
        )?;
    }

    let entity_ref = memory.descriptor(local, 0x10, 1, RAW, "external object entity")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "external entity rows")?;
    let entity = words::<1>(memory.input(
        entity_ref.window(0x14, 4, 4)?,
        "external object entity row index",
    )?)[0];
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let entity_words =
        words::<12>(memory.input(entities.record(entity, 48)?, "selected external entity row")?);
    let coefficients = memory.descriptor(scene, 0x10, 416, RECORDS, "entity coefficients")?;
    let coefficient_row = select_row(
        entity_words[7],
        WorldPaletteRow::SecondaryTextureRow,
        coefficients.count,
    )?;
    memory.input(
        coefficients.record(coefficient_row, 416)?,
        "selected entity coefficients",
    )?;

    if let Some(column) = overlay_column {
        let _overlay_values = memory.descriptor(scene, 0x180, 100, RECORDS, "overlay values")?;
        let overlay_map = memory.descriptor(scene, 0x520, 256, RECORDS, "overlay map")?;
        let row = select_row(
            entity_words[1],
            WorldPaletteRow::Fallback,
            overlay_map.count,
        )?;
        let row_start = overlay_map.record(row, 256)?.start;
        let column = select_row(column, WorldPaletteRow::Entity, 64)?;
        let overlay = words::<1>(memory.input(
            at(row_start, u64::from(column) * 4, 4, 4)?,
            "overlay map cell",
        )?)[0];
        if select_row(overlay, WorldPaletteRow::DisabledOverlay, 0)? != u32::MAX {
            return Err(format!(
                "{shader} active overlay needs checked overlay rows"
            ));
        }
    }

    if gs7aae {
        let alternate = address(words(
            memory.input(at(local, 0xd8, 8, 8)?, "GS7AAE overlay column pointer")?,
        ));
        let control =
            words::<1>(memory.input(at(alternate, 8, 4, 4)?, "GS7AAE alternate overlay selector")?)
                [0];
        if control & 0x00ff_0000 != 0x00ff_0000 {
            return Err("GS7AAE active alternate overlay needs checked overlay rows".into());
        }
    }

    let (scale_offset, model_offset, frame_offset) = if gs7aae {
        (0x60, 0x70, 0xc0)
    } else if gsbb19 {
        (0x50, 0x60, 0x90)
    } else {
        (0x30, 0x40, 0x70)
    };
    let scale = memory.descriptor(local, scale_offset, 1, RAW, "external object scale")?;
    let model = memory.descriptor(local, model_offset, 1, RAW, "external object matrices")?;
    let lighting = if gs3ff2 {
        None
    } else {
        Some(memory.descriptor(scene, 0x370, 0x800, RECORDS, "external lighting")?)
    };
    let transforms = address(words(memory.input(
        at(local, frame_offset, 8, 8)?,
        "external frame matrices pointer",
    )?));
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "object scale values")?)
        || !finite(memory.input(model.window(0, 128, 4)?, "object model matrices")?)
        || !finite(memory.input(at(transforms, 0x160, 128, 4)?, "frame matrices")?)
        || if let Some(lighting) = lighting {
            let scale_offset = if gs7aae { 0x5ac } else { 0x5a4 };
            !finite(memory.input(
                lighting.window(scale_offset, 8, 4)?,
                "lighting scale values",
            )?) || (gs7aae
                && !finite(memory.input(lighting.window(0x5cc, 4, 4)?, "GS7AAE lighting offset")?))
        } else {
            false
        }
    {
        return Err(format!(
            "{shader} matrices or scales contain nonfinite values"
        ));
    }

    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: None,
    })
}
