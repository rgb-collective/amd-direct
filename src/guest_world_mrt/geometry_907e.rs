//! Ordered GS907E geometry for the ACE groups used by PSC94D.

use super::{
    GeometryPlan, RAW, RECORDS, Reader,
    ace_grouped::{
        AceGroupedMeshInput, AceGroupedRow, AceGroupedRowSelector, MAX_GROUPED_ITEMS,
        REMAP_RECORDS_PER_ITEM,
    },
    address, at, range, words,
};
use crate::{
    guest_mrt_shader::matches_shader,
    isa::{self, Format, rdna2},
};
use std::{ops::Range, sync::OnceLock};

pub(in super::super) const ORIGINAL_DWORDS: usize = 1372;
const DEBUG_BRANCH: usize = 0x1460 / 4;
const RETAIL_DWORDS: usize = 0x14e4 / 4;
const GS907E_TABLE_RECORD_LIMIT: u32 = 0x2000;
const ORIGINAL_SHA: [u8; 32] = [
    0xc6, 0xe6, 0xa1, 0x97, 0x37, 0x4a, 0x7f, 0x79, 0xed, 0x1f, 0x76, 0x0d, 0x4f, 0x7a, 0xdb, 0x64,
    0x63, 0x17, 0xb9, 0x94, 0xc1, 0xef, 0x12, 0x3e, 0x11, 0xdd, 0xb8, 0xd5, 0xa7, 0x31, 0xe1, 0x60,
];
const NATIVE_SHA: [u8; 32] = [
    0xf5, 0x1d, 0x1a, 0x52, 0x7c, 0x25, 0xdf, 0xb1, 0xf4, 0x81, 0xd8, 0x0d, 0x05, 0x3f, 0xb3, 0xaf,
    0x12, 0xbc, 0xbd, 0x5f, 0x4e, 0x04, 0xa1, 0x5d, 0x38, 0x0d, 0x0f, 0x06, 0xa8, 0x38, 0x02, 0x41,
];

pub struct Gs907eMeshSelection {
    /// Objects read before the shader filters out sentinel lanes.
    pub object_ids: Vec<u32>,
    /// Objects read after the shader filters out sentinel lanes.
    pub active_object_ids: Vec<u32>,
    pub normal_rows: Vec<u32>,
    /// Flat PARAM8 exports, including zero when a lane retains the initial value.
    pub pixel_object_ids: Vec<u32>,
}

pub type Gs907eMeshCheck<'a> =
    dyn FnMut(AceGroupedMeshInput<'_>) -> Result<Gs907eMeshSelection, String> + 'a;

/// Returns the item count and the required ordered remap records for GS907E.
pub fn gs907e_mesh_window(points: u32, tag: u32, remap: u32, instances: u32) -> Option<(u32, u32)> {
    let items = tag >> 15;
    if tag & 0x7fff != 0x7fff
        || !(1..=MAX_GROUPED_ITEMS).contains(&items)
        || items.div_ceil(2) != points
        || remap != instances
    {
        return None;
    }
    let reached = items * REMAP_RECORDS_PER_ITEM;
    let last_base = reached - REMAP_RECORDS_PER_ITEM;
    // A candidate outside the V# falls back to the item's first record.
    (last_base + 1..=GS907E_TABLE_RECORD_LIMIT)
        .contains(&remap)
        .then_some((items, remap.min(reached)))
}

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, ORIGINAL_DWORDS, ORIGINAL_SHA) {
        return Err("world ACE geometry does not match the authenticated GS907E program".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            let mut retail = text[..RETAIL_DWORDS].to_vec();
            let branch = retail[DEBUG_BRANCH];
            let (decoded, failure) = isa::decode(&retail);
            if failure.is_some()
                || branch != 0xbf97_0020
                || DEBUG_BRANCH + 1 + usize::from(branch as u16) != RETAIL_DWORDS
                || retail.last() != Some(&0xbf81_0000)
                || !decoded.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("GS907E native debugger branch boundary differs".into());
            }
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let native = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &native)?;
            if !matches_shader(&native.code, 1993, NATIVE_SHA)
                || (native.vgprs, native.mads, native.branches, native.pc_relocs)
                    != (80, 257, 13, 0)
                || native.image_sample_adjustments != 0
                || !native.islands.is_empty()
            {
                return Err("GS907E differs from its checked native program".into());
            }
            Ok(native.code)
        })
        .clone()
}

pub(in super::super) fn validate_geometry_907e(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    retired_arena: Range<u64>,
    retired_remaps: &[Range<u64>],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs907eMeshCheck<'_>,
    select_row: &mut AceGroupedRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<u32>), String> {
    let [points, 1, 0, 0] = args else {
        return Err("GS907E requires the checked ACE grouped launch".into());
    };
    if user[10] & 0xf800_0000 != 0x3800_0000 {
        return Err("GS907E requires the checked ACE grouped selector".into());
    }
    let code = lower(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let arena = memory.descriptor(scene, 0x560, 1, RAW, "GS907E completed ACE arena")?;
    if arena.extent != retired_arena {
        return Err("GS907E scene arena does not match the completed ACE generation".into());
    }
    let tag_offset = select_row(AceGroupedRow::TagByteOffset, user[10], arena.count)?;
    let tag_range = arena.window(u64::from(tag_offset), 4, 4)?;
    let [tag] = words(memory.input(tag_range.clone(), "GS907E retired ACE tag")?);
    let mesh = memory.descriptor(local, 0x30, 1, RAW, "GS907E mesh V#")?;
    let remap = memory.descriptor(local, 0x50, 4, RECORDS, "GS907E retired remap V#")?;
    let instances = memory.descriptor(local, 0x20, 16, RECORDS, "GS907E instance V#")?;
    let (_, remap_prefix_records) = gs907e_mesh_window(points, tag, remap.count, instances.count)
        .ok_or("GS907E tag and V# counts differ from the measured remap windows")?;
    let packed = address([user[8], user[9]]);
    let packed_size = (packed >> 44) << 4;
    if mesh.extent.end - mesh.extent.start != 0x120
        || packed_size != 0x360
        || remap.extent.start < retired_arena.start
        || remap.extent.end > retired_arena.end
        || (remap.extent.start < tag_range.end && tag_range.start < remap.extent.end)
    {
        return Err("GS907E grouped inputs differ from the measured one-cluster profile".into());
    }
    let remap_range = remap.window(0, u64::from(remap_prefix_records) * 4, 4)?;
    if !retired_remaps
        .iter()
        .any(|writer| writer.start <= remap_range.start && remap_range.end <= writer.end)
    {
        return Err(format!(
            "GS907E remap {remap_range:#x?} is outside the retired ACE writes"
        ));
    }
    let mesh_input = memory.capture(mesh.extent, "GS907E complete original mesh")?;
    let packed_input = memory.capture(
        range((packed << 4) & (super::LIMIT - 1), packed_size, 16)?,
        "GS907E complete original packed geometry",
    )?;
    let remap_input = memory.capture(remap_range, "GS907E retired ACE remap prefix")?;
    let instance_input =
        memory.capture(instances.extent, "GS907E complete original instance table")?;
    let Gs907eMeshSelection {
        mut object_ids,
        mut active_object_ids,
        mut normal_rows,
        mut pixel_object_ids,
    } = check_mesh(AceGroupedMeshInput {
        points,
        tag,
        mesh: &mesh_input.bytes,
        packed: &packed_input.bytes,
        remap: &remap_input.bytes,
        remap_records: remap.count,
        instances: &instance_input.bytes,
    })?;
    // Every selected object comes from a reached remap row. Inactive lanes can
    // also export the default pixel ID.
    let max_rows = remap_prefix_records as usize;
    for (ids, max) in [
        (&mut object_ids, max_rows),
        (&mut active_object_ids, max_rows),
        (&mut normal_rows, max_rows),
        (&mut pixel_object_ids, max_rows + 1),
    ] {
        if ids.len() > max {
            return Err("GS907E mesh proof returned too many selected rows".into());
        }
        ids.sort_unstable();
        ids.dedup();
    }
    if object_ids.is_empty()
        || normal_rows.is_empty()
        || pixel_object_ids.is_empty()
        || !active_object_ids.iter().all(|id| object_ids.contains(id))
        || !pixel_object_ids
            .iter()
            .all(|id| *id == 0 || active_object_ids.contains(id))
    {
        return Err("GS907E mesh proof returned inconsistent export and input rows".into());
    }
    memory
        .inputs
        .extend([mesh_input, packed_input, remap_input, instance_input]);

    let frame = address(words(
        memory.input(at(local, 0x80, 8, 4)?, "GS907E frame pointer")?,
    ));
    for (offset, bytes) in [
        (0x54, 4),
        (0xa0, 16),
        (0xc0, 16),
        (0xd0, 16),
        (0x160, 64),
        (0x1a0, 64),
    ] {
        memory.input(at(frame, offset, bytes, 4)?, "GS907E frame constants")?;
    }
    let controls = memory.descriptor(local, 0x10, 1, RAW, "GS907E local controls")?;
    let [entity_index] =
        words(memory.input(controls.window(0x14, 4, 4)?, "GS907E entity selector")?);
    let scale = memory.descriptor(local, 0x40, 1, RAW, "GS907E local scale V#")?;
    memory.input(scale.window(0x44, 8, 4)?, "GS907E scale")?;
    let lighting = address(words(
        memory.input(at(scene, 0x11a0, 8, 4)?, "GS907E lighting pointer")?,
    ));
    memory.input(at(lighting, 0x10, 16, 4)?, "GS907E lighting constants")?;

    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GS907E entity V#")?;
    let entity = select_row(AceGroupedRow::Entity, entity_index, entities.count)?;
    let entity_row = entities.record(entity, 12)?;
    let [cfg_word] = words(memory.input(
        at(entity_row.start, 8, 4, 4)?,
        "GS907E selected entity configuration word",
    )?);
    let configs = memory.descriptor(scene, 0x1d0, 64, RECORDS, "GS907E configuration V#")?;
    let config = select_row(AceGroupedRow::Configuration, cfg_word, configs.count)?;
    let config_row = configs.record(config, 0x24)?;
    for (offset, bytes) in [(0, 16), (0x10, 8), (0x1c, 8)] {
        memory.input(
            at(config_row.start, offset, bytes, 4)?,
            "GS907E selected configuration",
        )?;
    }

    let normals = memory.descriptor(scene, 0x80, 48, RECORDS, "GS907E normal V#")?;
    if normals.count != 72 {
        return Err("GS907E measured normal modulo differs from its V#".into());
    }
    for normal in normal_rows {
        memory.input(normals.record(normal, 12)?, "GS907E selected normal vector")?;
    }
    let objects = memory.descriptor(scene, 0, 64, RECORDS, "GS907E object V#")?;
    for object in object_ids {
        let record = objects.record(object, 12)?;
        memory.input(
            record,
            "GS907E object parameters reached before lane filtering",
        )?;
    }
    for object in active_object_ids {
        let record = objects.record(object, 0x3c)?;
        for (offset, bytes) in [(0xc, 4), (0x18, 12), (0x38, 4)] {
            memory.input(
                at(record.start, offset, bytes, 4)?,
                "GS907E active object parameters",
            )?;
        }
    }

    Ok((
        GeometryPlan {
            code,
            inputs: memory.inputs,
            texture: None,
        },
        pixel_object_ids,
    ))
}
