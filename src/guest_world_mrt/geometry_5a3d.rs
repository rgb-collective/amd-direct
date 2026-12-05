//! Immutable geometry inputs for the ordered GS5A3D world pass.

use super::{
    GeometryPlan, GeometryProgram, LIMIT, MAX_POINTS, RAW, RECORDS, Reader, address, at,
    checked_list, finite, lower, range, words,
};
use crate::guest_world_mrt::{PaletteRowSelector, WorldPaletteRow};
use std::ops::Range;

const MAX_MESH_BYTES: u64 = 0x20000;
const MAX_PACKED_BYTES: u64 = 0x90000;
const MAX_EXTERNAL_BYTES: u64 = 0xc0000;
const MORPH_BYTES: u32 = 0xf00;

/// Exact immutable bytes for the Radeon mesh and morph closure proof.
pub struct Gs5a3dMeshInput<'a> {
    pub list: &'a [u8],
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub morph: &'a [u8],
    pub morph_selector: u32,
    pub external_offset: u32,
    pub external_header: u32,
    pub external_bytes: u32,
}

/// The GS PARAM12.w columns and the two reached windows in the original external V#.
pub struct Gs5a3dMeshProof {
    pub columns: u32,
    pub external: [Range<u32>; 2],
}

pub type Gs5a3dMeshCheck<'a> =
    dyn FnMut(Gs5a3dMeshInput<'_>) -> Result<Gs5a3dMeshProof, String> + 'a;

/// Selects a byte offset inside the matching immutable descriptor capacity.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Gs5a3dRow {
    ExternalHeader = 0,
    MorphRecord = 1,
}

pub type Gs5a3dRowSelector<'a> = dyn FnMut(Gs5a3dRow, u32, u32) -> Result<u32, String> + 'a;

/// Returns the native geometry program, retained bytes and a bitset of the
/// columns that the geometry program can pass in PARAM12.w.
pub(in super::super) fn prepare_5a3d(
    text: &[u32],
    user: &[u32; 32],
    (arguments, published_list): ([u32; 4], Range<u64>),
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs5a3dMeshCheck<'_>,
    select_row: &mut Gs5a3dRowSelector<'_>,
    select_palette_row: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, u32), String> {
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = arguments else {
        return Err("GS5A3D requires a bounded ordered point launch".into());
    };
    let code = lower(text, GeometryProgram::Gs5A3d)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        Some(&mut *select_palette_row),
    )?;
    let list_index = memory.inputs.len() - 1;

    let mesh_view = memory.descriptor(frame, 0x30, 1, RAW, "GS5A3D mesh V#")?;
    let mesh_bytes = mesh_view.extent.end - mesh_view.extent.start;
    let packed_word = address([user[8], user[9]]);
    let packed_bytes = (packed_word >> 44) << 4;
    if !(12..=MAX_MESH_BYTES).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=MAX_PACKED_BYTES).contains(&packed_bytes)
    {
        return Err("GS5A3D mesh or packed extent exceeds its checked bounds".into());
    }
    let mesh_index = memory.inputs.len();
    memory.input(mesh_view.extent, "GS5A3D mesh")?;
    let packed_index = memory.inputs.len();
    memory.input(
        range((packed_word << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "GS5A3D packed vertices",
    )?;

    let object = memory.descriptor(frame, 0, 1, RAW, "GS5A3D object controls V#")?;
    let controls = words::<4>(memory.input(object.window(0x48, 16, 4)?, "GS5A3D object controls")?);
    let entity_ref = memory.descriptor(frame, 0x10, 1, RAW, "GS5A3D entity index V#")?;
    let [entity, morph_selector] = words(memory.input(
        entity_ref.window(0x14, 8, 4)?,
        "GS5A3D entity and morph selector",
    )?);

    // Both V#s are scalar-loaded. This profile only dereferences the +0x540 V#.
    memory.input(at(scene, 0x210, 16, 4)?, "GS5A3D unused external V#")?;
    let external = memory.descriptor(scene, 0x540, 1, RAW, "GS5A3D external stream V#")?;
    let external_offset = select_row(Gs5a3dRow::ExternalHeader, controls[3], external.count)?;
    let [external_header] = words(memory.input(
        external.window(u64::from(external_offset), 4, 4)?,
        "GS5A3D external stream header",
    )?);

    let morph_root = address(words(
        memory.input(at(frame, 0x68, 8, 8)?, "GS5A3D morph record pointer")?,
    ));
    let [morph_word] =
        words(memory.input(at(morph_root, 0x1c, 4, 4)?, "GS5A3D morph byte offset")?);
    let morph_view = memory.descriptor(scene, 0x140, 1, RAW, "GS5A3D morph records V#")?;
    let morph_offset = select_row(Gs5a3dRow::MorphRecord, morph_word, morph_view.count)?;
    memory.input(
        morph_view.window(u64::from(morph_offset), u64::from(MORPH_BYTES), 4)?,
        "GS5A3D selected morph record",
    )?;
    let proof = check_mesh(Gs5a3dMeshInput {
        list: &memory.inputs[list_index].bytes,
        mesh: &memory.inputs[mesh_index].bytes,
        packed: &memory.inputs[packed_index].bytes,
        morph: &memory.inputs.last().unwrap().bytes,
        morph_selector,
        external_offset,
        external_header,
        external_bytes: external.count,
    })?;
    if !(1..=0xff).contains(&proof.columns) || proof.external.iter().any(|span| span.is_empty()) {
        return Err("GS5A3D native proof omitted columns or external inputs".into());
    }
    let external_capture_bytes = proof
        .external
        .iter()
        .map(|span| u64::from(span.end - span.start))
        .sum::<u64>();
    if external_capture_bytes > MAX_EXTERNAL_BYTES {
        return Err("GS5A3D native external windows exceed the checked byte budget".into());
    }
    for span in proof.external {
        memory.input(
            external.window(u64::from(span.start), u64::from(span.end - span.start), 4)?,
            "GS5A3D external positions",
        )?;
    }

    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GS5A3D entities V#")?;
    let entity = select_palette_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let entity = words::<12>(memory.input(entities.record(entity, 48)?, "GS5A3D selected entity")?);
    let material = memory.descriptor(scene, 0x10, 416, RECORDS, "GS5A3D entity material V#")?;
    let material_row = select_palette_row(
        entity[7],
        WorldPaletteRow::SecondaryTextureRow,
        material.count,
    )?;
    memory.input(
        material.record(material_row, 416)?,
        "GS5A3D selected entity material",
    )?;

    memory.descriptor(scene, 0x180, 100, RECORDS, "GS5A3D overlay values V#")?;
    let mapping = memory.descriptor(scene, 0x520, 256, RECORDS, "GS5A3D overlay mapping V#")?;
    let overlay_row = select_palette_row(entity[1], WorldPaletteRow::Fallback, mapping.count)?;
    let overlay_column = select_palette_row(controls[0], WorldPaletteRow::Entity, 64)?;
    let [overlay] = words(memory.input(
        at(
            mapping.record(overlay_row, 256)?.start,
            u64::from(overlay_column) * 4,
            4,
            4,
        )?,
        "GS5A3D overlay cell",
    )?);
    if select_palette_row(overlay, WorldPaletteRow::DisabledOverlay, 0)? != u32::MAX {
        return Err("GS5A3D active overlay needs checked overlay rows".into());
    }

    let scale = memory.descriptor(frame, 0x40, 1, RAW, "GS5A3D scale V#")?;
    let model = memory.descriptor(frame, 0x50, 1, RAW, "GS5A3D model V#")?;
    let lighting = memory.descriptor(scene, 0x370, 0x800, RECORDS, "GS5A3D lighting V#")?;
    let transforms = address(words(
        memory.input(at(frame, 0x60, 8, 8)?, "GS5A3D frame matrices pointer")?,
    ));
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "GS5A3D object scale")?)
        || !finite(memory.input(model.window(0, 128, 4)?, "GS5A3D model matrices")?)
        || !finite(memory.input(at(transforms, 0x160, 128, 4)?, "GS5A3D frame matrices")?)
        || !finite(memory.input(lighting.window(0x5a4, 8, 4)?, "GS5A3D lighting scale")?)
    {
        return Err("GS5A3D matrices or scales contain nonfinite values".into());
    }

    Ok((
        GeometryPlan {
            code,
            inputs: memory.inputs,
            texture: None,
        },
        proof.columns,
    ))
}
