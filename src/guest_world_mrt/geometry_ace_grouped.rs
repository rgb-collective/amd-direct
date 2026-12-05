//! Checked ACE group geometry for the authenticated DD03 world shader.

use super::{GeometryPlan, GeometryTexture, RAW, RECORDS, Reader, address, at, range, words};
use crate::{
    amdgpu::{DOMAIN_GTT, Device},
    guest_mrt_shader::matches_shader,
    guest_texture::{NativeTexture, TSharp},
    isa::{self, Format, rdna2},
    tile,
};
use std::{ops::Range, sync::OnceLock};

const ORIGINAL_DWORDS: usize = 2028;
const DEBUG_BRANCH: usize = 0x1e20 / 4;
const RETAIL_DWORDS: usize = 0x1ea4 / 4;
const TABLE_DWORDS: usize = 0x1f30 / 4;
const NATIVE_TABLE_DWORDS: usize = 0x2d30 / 4;
const ORIGINAL_SHA: [u8; 32] = [
    0x87, 0x86, 0x2d, 0x71, 0xd8, 0x25, 0x18, 0x2e, 0x9b, 0x1d, 0xee, 0x5b, 0x88, 0xd9, 0x22, 0xa5,
    0xa3, 0x70, 0xd8, 0x62, 0x61, 0x35, 0x6e, 0x4d, 0xfb, 0xcb, 0xbd, 0x49, 0xc5, 0xb2, 0x70, 0x8e,
];
const NATIVE_SHA: [u8; 32] = [
    0xbc, 0xf5, 0xf4, 0xac, 0x4a, 0x61, 0xce, 0xb8, 0x17, 0x09, 0xd4, 0x8b, 0x70, 0xb2, 0x6c, 0xb0,
    0xf2, 0xae, 0x5b, 0x74, 0xb8, 0x80, 0xb7, 0xb4, 0xd1, 0xf7, 0x9c, 0x18, 0x56, 0x3b, 0xdd, 0x36,
];
const MESH_BYTES: u64 = 0x120;
const PACKED_BYTES: u64 = 0x360;
const TEXTURE_BYTES: u64 = 0x11_0000;
pub(super) const REMAP_RECORDS_PER_ITEM: u32 = 16;
pub(super) const TABLE_RECORD_LIMIT: u32 = 0x1ff6;
pub(super) const MAX_GROUPED_ITEMS: u32 = TABLE_RECORD_LIMIT / REMAP_RECORDS_PER_ITEM;
pub const ACE_GROUPED_MAX_POINTS: u32 = MAX_GROUPED_ITEMS.div_ceil(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AceGroupedProfile {
    active_items: u32,
}

impl AceGroupedProfile {
    pub fn active_items(self) -> u32 {
        self.active_items
    }

    pub fn remap_prefix_records(self, remap: u32, instances: u32) -> Result<u32, String> {
        if !(1..=TABLE_RECORD_LIMIT).contains(&remap)
            || !(1..=TABLE_RECORD_LIMIT).contains(&instances)
        {
            return Err("DD03 remap or instance capacity exceeds its bound".into());
        }
        let reached = self.active_items * REMAP_RECORDS_PER_ITEM;
        let last_base = reached - REMAP_RECORDS_PER_ITEM;
        if remap <= last_base {
            return Err("DD03 remap table lacks the last released item's fallback row".into());
        }
        // DD03 tests the candidate against the original V# count and uses
        // the item's first remap row when the candidate is out of bounds.
        Ok(remap.min(reached))
    }
}

/// DD03 processes two active items per point. Keep the one-item inline form
/// and the fold's unallocated remap form with a full or partial final point.
pub fn ace_grouped_profile(points: u32, tag: u32) -> Option<AceGroupedProfile> {
    let active_items = tag >> 15;
    (tag & 0x7fff == 0x7fff
        && (1..=MAX_GROUPED_ITEMS).contains(&active_items)
        && active_items != 2
        && active_items.div_ceil(2) == points)
        .then_some(AceGroupedProfile { active_items })
}

/// Immutable snapshots used by the native check. Reached rows must come from this
/// original mesh, expanded packed input, retired ACE remap and instance view.
pub struct AceGroupedMeshInput<'a> {
    pub points: u32,
    pub tag: u32,
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub remap: &'a [u8],
    pub remap_records: u32,
    pub instances: &'a [u8],
}

/// Unique values reached by DD03's remap and instance accesses.
pub struct AceGroupedSelection {
    pub object_ids: Vec<u32>,
    pub normal_rows: Vec<u32>,
}

/// The Radeon callback proves the selected allocation, all reached original
/// triangle, vertex, packed, remap and instance accesses, and both ID sets.
pub type AceGroupedMeshCheck<'a> =
    dyn FnMut(AceGroupedMeshInput<'_>) -> Result<AceGroupedSelection, String> + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AceGroupedRow {
    TagByteOffset,
    Entity,
    Configuration,
    MaterialParameter,
}

/// Returns the original in-bounds offset or row, after native selection.
pub type AceGroupedRowSelector<'a> = dyn FnMut(AceGroupedRow, u32, u32) -> Result<u32, String> + 'a;

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, ORIGINAL_DWORDS, ORIGINAL_SHA) {
        return Err("world ACE geometry does not match the authenticated DD03 program".into());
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
                return Err("DD03 retail debugger branch differs from its checked boundary".into());
            }
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            // The retail PC-relative load reads eight 16-byte rows beyond the debugger tail.
            // Keep their original source position so the instruction layout can relocate them.
            let table = &text[TABLE_DWORDS..];
            retail.resize(TABLE_DWORDS, 0);
            retail.extend_from_slice(table);
            let native = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &native)?;
            if !matches_shader(&native.code, 2940, NATIVE_SHA)
                || &native.code[NATIVE_TABLE_DWORDS..NATIVE_TABLE_DWORDS + table.len()] != table
                || (native.vgprs, native.mads, native.branches, native.pc_relocs)
                    != (108, 343, 15, 1)
                || native.image_sample_adjustments != 0
                || !native.islands.is_empty()
            {
                return Err("DD03 differs from its checked native program".into());
            }
            Ok(native.code)
        })
        .clone()
}

fn inline_texture_layout(descriptor: [u32; 8]) -> Result<tile::Layout, String> {
    let view = TSharp(descriptor);
    if descriptor[1] & !0xff != 0xc380_0000
        || descriptor[2..] != [0x0080_007f, 0x9050_0f2e, 0, 0x0070_0000, 0, 0]
    {
        return Err("DD03 scene texture differs from the measured tiled RGBA8 image".into());
    }
    let format = tile::format(view.format()).ok_or("DD03 scene image format is missing")?;
    let layout = tile::Layout::new(&view.surface(format, 1, 1)?)?;
    if layout.total_size != TEXTURE_BYTES || layout.base_align != 4096 {
        return Err("DD03 scene texture has an unverified allocation layout".into());
    }
    range(
        view.base_field(),
        TEXTURE_BYTES,
        u64::from(layout.base_align),
    )?;
    Ok(layout)
}

/// Binds the checked 2D scene texture over original standard-tiled bytes.
pub(in super::super) fn bind_inline_texture<'d>(
    device: &'d Device,
    texture: &GeometryTexture,
) -> Result<NativeTexture<'d>, String> {
    let layout = inline_texture_layout(texture.descriptor)?;
    let view = TSharp(texture.descriptor);
    if texture.guest_va != view.base_field() || texture.bytes.len() as u64 != layout.total_size {
        return Err("DD03 scene texture backing differs from its checked descriptor".into());
    }
    let buffer = device.alloc_initialized(&texture.bytes, DOMAIN_GTT)?;
    range(buffer.va, layout.total_size, u64::from(layout.base_align))?;
    let mut descriptor = view.retargeted(buffer.va, tile::S_4KB).0;
    descriptor[2] |= 1 << 31;
    descriptor[5] = 4 << 20;
    Ok(NativeTexture { buffer, descriptor })
}

fn require_retired_remap(remap: &Range<u64>, retired_remaps: &[Range<u64>]) -> Result<(), String> {
    if retired_remaps
        .iter()
        .any(|writer| writer.start <= remap.start && remap.end <= writer.end)
    {
        Ok(())
    } else {
        Err(format!(
            "DD03 remap {:#x}..{:#x} is outside the retired ACE remap writes",
            remap.start, remap.end
        ))
    }
}

/// Resolves the verified grouped DD03 draw from the completed and immutable ACE arena.
pub(in super::super) fn validate_geometry_dd03(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    retired_arena: Range<u64>,
    retired_remaps: &[Range<u64>],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut AceGroupedMeshCheck<'_>,
    select_row: &mut AceGroupedRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<u32>), String> {
    let [points, 1, 0, 0] = args else {
        return Err("DD03 requires a checked ACE grouped launch".into());
    };
    if user[10] & 0xf800_0000 != 0x3800_0000 {
        return Err("DD03 requires the checked ACE grouped selector".into());
    }
    let code = lower(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);

    let arena = memory.descriptor(scene, 0x560, 1, RAW, "DD03 completed ACE arena")?;
    if arena.extent != retired_arena {
        return Err("DD03 scene arena does not match the completed ACE generation".into());
    }
    let tag_offset = select_row(AceGroupedRow::TagByteOffset, user[10], arena.count)?;
    let tag_range = arena.window(u64::from(tag_offset), 4, 4)?;
    let tag = words::<1>(memory.input(tag_range.clone(), "DD03 retired ACE tag")?)[0];
    let profile = ace_grouped_profile(points, tag)
        .ok_or("DD03 tag does not match its checked grouped launch")?;
    let mesh = memory.descriptor(local, 0x30, 1, RAW, "DD03 mesh view")?;
    let remap = memory.descriptor(local, 0x50, 4, RECORDS, "DD03 ACE remap view")?;
    let instances = memory.descriptor(local, 0x20, 16, RECORDS, "DD03 instance view")?;
    let packed_root = address([user[8], user[9]]);
    if mesh.extent.end - mesh.extent.start != MESH_BYTES
        || (packed_root >> 44) << 4 != PACKED_BYTES
        || remap.extent.start < retired_arena.start
        || remap.extent.end > retired_arena.end
        || (remap.extent.start < tag_range.end && tag_range.start < remap.extent.end)
    {
        return Err("DD03 grouped inputs differ from the bounded one-cluster profile".into());
    }
    // Stage the reached prefix while retaining the original V# count for the
    // shader's bounds and fallback checks.
    let prefix_records = profile.remap_prefix_records(remap.count, instances.count)?;
    let remap_range = remap.window(0, u64::from(prefix_records) * 4, 4)?;
    require_retired_remap(&remap_range, retired_remaps)?;
    let mesh_input = memory.capture(mesh.extent, "DD03 complete original mesh")?;
    let packed_input = memory.capture(
        range((packed_root << 4) & (super::LIMIT - 1), PACKED_BYTES, 16)?,
        "DD03 complete original packed vertices",
    )?;
    let remap_input = memory.capture(remap_range, "DD03 retired ACE remap")?;
    let instance_input =
        memory.capture(instances.extent, "DD03 complete original instance table")?;
    let AceGroupedSelection {
        mut object_ids,
        mut normal_rows,
    } = check_mesh(AceGroupedMeshInput {
        points,
        tag,
        mesh: &mesh_input.bytes,
        packed: &packed_input.bytes,
        remap: &remap_input.bytes,
        remap_records: remap.count,
        instances: &instance_input.bytes,
    })?;
    if object_ids.is_empty()
        || object_ids.len() > instances.count as usize
        || normal_rows.is_empty()
        || normal_rows.len() > instances.count.min(72) as usize
    {
        return Err("DD03 mesh proof returned an invalid set of reached instance fields".into());
    }
    object_ids.sort_unstable();
    object_ids.dedup();
    normal_rows.sort_unstable();
    normal_rows.dedup();
    memory
        .inputs
        .extend([mesh_input, packed_input, remap_input, instance_input]);

    let frame = address(words(
        memory.input(at(local, 0x80, 8, 4)?, "DD03 frame pointer")?,
    ));
    for (offset, bytes) in [
        (0x54, 4),
        (0xa0, 16),
        (0xc0, 16),
        (0xd0, 16),
        (0x160, 64),
        (0x1a0, 64),
    ] {
        memory.input(at(frame, offset, bytes, 4)?, "DD03 frame constants")?;
    }
    let local_control = memory.descriptor(local, 0x10, 1, RAW, "DD03 local controls")?;
    let entity_index =
        words::<1>(memory.input(local_control.window(0x14, 4, 4)?, "DD03 entity selector")?)[0];
    memory.input(
        local_control.window(0x28, 8, 4)?,
        "DD03 local branch and tint",
    )?;
    let scale = memory.descriptor(local, 0x40, 1, RAW, "DD03 local scale V#")?;
    memory.input(scale.window(0x44, 8, 4)?, "DD03 local scale")?;

    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "DD03 entity V#")?;
    let entity = select_row(AceGroupedRow::Entity, entity_index, entities.count)?;
    let entity_row = entities.record(entity, 12)?;
    let configuration_word = words::<1>(memory.input(
        at(entity_row.start, 8, 4, 4)?,
        "DD03 selected entity configuration word",
    )?)[0];
    let configurations = memory.descriptor(scene, 0x1d0, 64, RECORDS, "DD03 configurations V#")?;
    let configuration = select_row(
        AceGroupedRow::Configuration,
        configuration_word,
        configurations.count,
    )?;
    let config_row = configurations.record(configuration, 0x24)?;
    for (offset, bytes) in [(0, 16), (0x10, 8), (0x1c, 8)] {
        memory.input(
            at(config_row.start, offset, bytes, 4)?,
            "DD03 selected configuration",
        )?;
    }
    let lighting = address(words(
        memory.input(at(scene, 0x11a0, 8, 4)?, "DD03 scene lighting pointer")?,
    ));
    for (offset, bytes) in [(0xc, 4), (0x10, 16), (0x38, 8)] {
        memory.input(at(lighting, offset, bytes, 4)?, "DD03 lighting constants")?;
    }
    let environment = memory.descriptor(scene, 0x1c0, 0x2a8, RECORDS, "DD03 environment V#")?;
    memory.input(
        environment.window(0xa0, 24, 4)?,
        "DD03 environment constants",
    )?;
    let globals = memory.descriptor(scene, 0x370, 0x800, RECORDS, "DD03 scene options V#")?;
    memory.input(globals.window(0x608, 4, 4)?, "DD03 scene option")?;

    let normals = memory.descriptor(scene, 0x80, 48, RECORDS, "DD03 normal vectors V#")?;
    for normal in normal_rows {
        memory.input(normals.record(normal, 12)?, "DD03 selected normal vector")?;
    }
    let objects = memory.descriptor(scene, 0, 64, RECORDS, "DD03 object V#")?;
    let materials = memory.descriptor(scene, 0xf0, 4, RECORDS, "DD03 material records V#")?;
    let parameters = memory.descriptor(global, 0x20, 16, RECORDS, "DD03 material parameter V#")?;
    for &object in &object_ids {
        if object > u32::from(u16::MAX) {
            return Err("DD03 object ID exceeds the original instance field".into());
        }
        let record = objects.record(object, 0x3c)?;
        for (offset, bytes) in [(0, 16), (0x18, 12), (0x38, 4)] {
            memory.input(
                at(record.start, offset, bytes, 4)?,
                "DD03 selected object parameters",
            )?;
        }
        let material_word = words::<1>(memory.input(
            materials.window(u64::from(object) * 20 + 12, 4, 4)?,
            "DD03 selected material block word",
        )?)[0];
        let param = select_row(
            AceGroupedRow::MaterialParameter,
            material_word,
            parameters.count,
        )?;
        let [lo, hi] = words(memory.input(
            parameters.record(param, 8)?,
            "DD03 selected material parameter pointer",
        )?);
        let block_base = address([lo, hi & 0xffff]);
        // The shader sign-extends the low half of the high pointer word before adding the carry.
        if hi & 0x8000 != 0 || block_base < 4096 {
            return Err(
                "DD03 material pointer cannot be mirrored as a low-half native address".into(),
            );
        }
        let block_index = u64::from(material_word >> 20);
        // DD03 uses the decoded pointer plus 80*index and signed offsets in [-80, 0).
        let block_start = block_base
            .checked_add(80 * block_index)
            .and_then(|end| end.checked_sub(80))
            .ok_or("DD03 selected GPU material block address wraps")?;
        memory.input(range(block_start, 80, 4)?, "DD03 selected material block")?;
    }

    let descriptor = words(memory.input(at(scene, 0x930, 32, 4)?, "DD03 inline scene T#")?);
    let layout = inline_texture_layout(descriptor)?;
    let guest_va = TSharp(descriptor).base_field();
    let source = memory.capture(
        range(guest_va, layout.total_size, u64::from(layout.base_align))?,
        "DD03 inline tiled scene image",
    )?;
    let texture = GeometryTexture {
        descriptor_guest_va: scene + 0x930,
        descriptor,
        guest_va,
        bytes: source.bytes,
    };
    Ok((
        GeometryPlan {
            code,
            inputs: memory.inputs,
            texture: Some(texture),
        },
        object_ids,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_last_item_keeps_its_fallback_row() {
        let profile = ace_grouped_profile(256, 0x00ff_ffff).unwrap();
        assert_eq!(profile.active_items(), 511);
        assert_eq!(profile.remap_prefix_records(8169, 8169).unwrap(), 8169);
        assert_eq!(profile.remap_prefix_records(8161, 8169).unwrap(), 8161);
        assert_eq!(profile.remap_prefix_records(8182, 8169).unwrap(), 8176);
        assert!(profile.remap_prefix_records(8160, 8169).is_err());
    }

    #[test]
    fn dd03_grouped_profiles_check_the_reached_prefix() {
        let single = ace_grouped_profile(1, 0xffff).unwrap();
        assert_eq!(single.active_items(), 1);
        assert_eq!(single.remap_prefix_records(7, 0x1ff6).unwrap(), 7);
        assert_eq!(single.remap_prefix_records(0x1ff6, 9).unwrap(), 16);
        assert!(single.remap_prefix_records(0x1ff7, 9).is_err());
        assert!(ace_grouped_profile(1, 0x17fff).is_none());

        for (points, tag, items) in [
            (9, 0x0009_7fff, 18),
            (13, 0x000c_ffff, 25),
            (13, 0x000d_7fff, 26),
            (161, 0x00a1_7fff, 322),
            (191, 0x00be_ffff, 381),
            (ACE_GROUPED_MAX_POINTS, 0x00ff_ffff, MAX_GROUPED_ITEMS),
        ] {
            let profile = ace_grouped_profile(points, tag).unwrap();
            assert_eq!(profile.active_items(), items);
            let reached = items * REMAP_RECORDS_PER_ITEM;
            assert_eq!(
                profile.remap_prefix_records(reached, 0x1ff6).unwrap(),
                reached
            );
            assert_eq!(
                profile.remap_prefix_records(reached - 1, 0x1ff6).unwrap(),
                reached - 1
            );
            assert!(
                profile
                    .remap_prefix_records(reached - REMAP_RECORDS_PER_ITEM, 0x1ff6)
                    .is_err()
            );
            assert!(profile.remap_prefix_records(reached, 0).is_err());
            assert!(ace_grouped_profile(points - 1, tag).is_none());
            assert!(ace_grouped_profile(points + 1, tag).is_none());
            assert!(ace_grouped_profile(points, tag ^ 1).is_none());
        }
        assert!(ace_grouped_profile(ACE_GROUPED_MAX_POINTS, 0x0100_7fff).is_none());
    }

    #[test]
    fn dd03_remap_must_fit_one_retired_writer() {
        let remap = 0x1020..0x1060;
        assert!(require_retired_remap(&remap, std::slice::from_ref(&remap)).is_ok());
        assert!(require_retired_remap(&remap, &[0x1000..0x1080, 0x2000..0x2040]).is_ok());
        assert!(require_retired_remap(&remap, &[]).is_err());
        assert!(require_retired_remap(&remap, &[0x1000..0x105f]).is_err());
        assert!(require_retired_remap(&remap, &[0x1021..0x1080]).is_err());
        assert!(require_retired_remap(&remap, &[0x1000..0x1040, 0x1040..0x1080]).is_err());
    }
}
