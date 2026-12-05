//! Checked geometry for the captured GS5AAF raw compact-list draws.

use super::{
    GeometryPlan, GeometryTexture, LIMIT, LIST_RECORDS, RAW, RECORDS, Reader, View, address, at,
    finite, range, words,
};
use crate::{
    gfx::check_gs5aaf_arguments,
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    guest_world_mrt::{F7CA_COMPACT_BLOCK_WORDS, pixel::ReadKind},
    isa::rdna2,
    tile,
};
use std::{ops::Range, sync::OnceLock};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 780;
const RETAIL_END: usize = 0xba4 / 4;
const DEBUG_BRANCH: usize = 0x40c / 4;
const MAX_MESH_BYTES: u64 = 0x10000;
const MAX_PACKED_BYTES: u64 = 0x10000;
const MAX_OBJECT_ROWS: u64 = 256;
const MAX_MASK_ROWS: u32 = 256;
const ORIGINAL_SHA: [u8; 32] = [
    0xae, 0xa6, 0xba, 0x1b, 0x7a, 0x51, 0x85, 0xaa, 0x8b, 0xc2, 0xf3, 0x67, 0x1a, 0xd9, 0xe3, 0x1b,
    0x97, 0xa9, 0x0a, 0x7a, 0x73, 0x0d, 0xbc, 0x96, 0x27, 0x38, 0x30, 0x58, 0xcf, 0x92, 0x91, 0x57,
];

const NATIVE_DWORDS: usize = 1017;
const NATIVE_SHA: [u8; 32] = [
    0x8e, 0x17, 0xda, 0x56, 0xee, 0x0e, 0xc8, 0xec, 0x57, 0x2d, 0xf3, 0x61, 0xa4, 0x06, 0xaf, 0xd0,
    0xb1, 0x82, 0x71, 0x0a, 0xfd, 0x31, 0x26, 0x03, 0x0c, 0xfd, 0x00, 0x8a, 0x22, 0x8b, 0x3e, 0x7a,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SOURCE_DWORDS, ORIGINAL_SHA) {
        return Err("5AAF shader differs from the captured program".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            if text[RETAIL_END - 1] != 0xbf81_0000 || text[DEBUG_BRANCH] != 0xbf97_01e5 {
                return Err("5AAF retail/debug boundary differs from the captured program".into());
            }
            let mut source = text[..RETAIL_END].to_vec();
            source[DEBUG_BRANCH] = 0xbf80_0000;
            let native = rdna2::lower(&source)?;
            rdna2::verify(&source, &native)?;
            if native.vgprs != 52
                || native.mads != 73
                || native.branches != 19
                || !matches_shader(&native.code, NATIVE_DWORDS, NATIVE_SHA)
                || native.pc_relocs != 0
                || native.image_sample_adjustments != 0
                || !native.islands.is_empty()
            {
                return Err(format!(
                    "5AAF native allocation differs from the checked profile: {}",
                    native.vgprs
                ));
            }
            Ok(native.code)
        })
        .clone()
}

pub struct Gs5aafMeshInput<'a> {
    pub entries: &'a [u8],
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub remaps: &'a [u8],
    pub current: &'a [u8],
    pub previous: &'a [u8],
    pub mask_rows: u32,
}

impl Gs5aafMeshInput<'_> {
    /// Validated host extents for the native validation kernel.
    pub fn checked_sizes(&self) -> Result<[usize; 4], String> {
        let points = self.entries.len() / 4;
        let object_rows = self.remaps.len() / 4;
        check_capacities(
            self.mesh.len() as u64,
            self.packed.len() as u64,
            object_rows as u64,
            self.mask_rows,
        )?;
        if !(1..=2 * F7CA_COMPACT_BLOCK_WORDS as usize).contains(&points)
            || self.entries.len() != points * 4
            || self.remaps.len() != object_rows * 4
            || self.current.len() != object_rows * 64
            || self.previous.len() != object_rows * 64
        {
            return Err(
                "5AAF native proof requires matching compact, remap and transform inputs".into(),
            );
        }
        Ok([points, self.mesh.len(), self.packed.len(), object_rows])
    }
}

fn check_capacities(
    mesh_bytes: u64,
    packed_bytes: u64,
    object_rows: u64,
    mask_rows: u32,
) -> Result<(), String> {
    if !(32..=MAX_MESH_BYTES).contains(&mesh_bytes)
        || !mesh_bytes.is_multiple_of(4)
        || !(128..=MAX_PACKED_BYTES).contains(&packed_bytes)
        || !packed_bytes.is_multiple_of(16)
        || !(1..=MAX_OBJECT_ROWS).contains(&object_rows)
        || !(1..=MAX_MASK_ROWS).contains(&mask_rows)
    {
        return Err("5AAF geometry capacities exceed the compact mesh bounds".into());
    }
    Ok(())
}

pub trait Gs5aafChecks {
    fn select_group(&mut self, selector: u32, tag: Option<u32>) -> Result<u32, String>;
    fn select_table_slot(&mut self, slot: u32, count: u32) -> Result<u32, String>;
    fn check_mesh(&mut self, input: Gs5aafMeshInput<'_>) -> Result<(), String>;
    fn check_atlas_mesh(
        &mut self,
        _input: Gs5aafMeshInput<'_>,
        _atlas_width: u32,
    ) -> Result<(), String> {
        Err("9546 requires Radeon atlas and compact mesh checks".into())
    }
}

fn exact_view<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    root: u64,
    offset: u64,
    [stride, count, flags]: [u32; 3],
    role: &str,
) -> Result<View, String> {
    let view = memory.descriptor(root, offset, stride, flags, role)?;
    if view.count != count {
        return Err(format!(
            "5AAF {role} capacity differs from the captured profile"
        ));
    }
    Ok(view)
}

/// The caller must authorize the current retired tag and the exact compact list range.
pub(in crate::guest_world_mrt) fn prepare_geometry(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    published_entries: Range<u64>,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn Gs5aafChecks,
) -> Result<GeometryPlan, String> {
    prepare_compact_geometry(
        lower(text)?,
        user,
        args,
        published_entries,
        read,
        checks,
        None,
    )
}

pub(super) fn prepare_compact_geometry(
    code: Vec<u32>,
    user: &[u32; 32],
    args: [u32; 4],
    published_entries: Range<u64>,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn Gs5aafChecks,
    atlas_material: Option<u32>,
) -> Result<GeometryPlan, String> {
    let points = args[0];
    check_gs5aaf_arguments(points, user[10], args)?;
    let list_bytes = u64::from(points) * 4;
    if published_entries.end.checked_sub(published_entries.start) != Some(list_bytes) {
        return Err("5AAF requires the exact released compact list".into());
    }

    let mut memory = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let arena = exact_view(
        &mut memory,
        scene,
        0x560,
        [1, 0x0ae0_0000, RAW],
        "compact token arena",
    )?;
    let tag_offset = checks.select_group(user[10], None)?;
    let [tag] = words(memory.input(
        arena.window(u64::from(tag_offset), 4, 4)?,
        "5AAF released compact tag",
    )?);
    let first = checks.select_group(user[10], Some(tag))?;
    if !first.is_multiple_of(16) || !(0x8000_0000..=0x8000_3fff).contains(&tag) {
        return Err("5AAF requires the checked raw compact allocator block".into());
    }
    let state = exact_view(
        &mut memory,
        scene,
        0x320,
        [0x7fc, 1, RECORDS],
        "compact scene state",
    )?;
    let [slot] = words(memory.input(state.window(0x7f8, 4, 4)?, "5AAF compact descriptor slot")?);
    let tables = exact_view(
        &mut memory,
        global,
        0x20,
        [16, 0x30000, RECORDS],
        "compact table",
    )?;
    let slot = checks.select_table_slot(slot, tables.count)?;
    let descriptor = words(memory.input(tables.record(slot, 16)?, "5AAF compact list V#")?);
    let compact = View::checked(descriptor, 4, LIST_RECORDS, "5AAF compact list")?;
    if compact.count != 0x40000
        || compact.window(u64::from(first) * 4, list_bytes, 4)? != published_entries
    {
        return Err("5AAF compact list differs from the released allocation".into());
    }
    let entries = memory.capture(published_entries, "5AAF exact retired compact entries")?;

    let mesh = memory.descriptor(local, 0x40, 1, RAW, "5AAF mesh")?;
    let current = memory.descriptor(local, 0x10, 64, RECORDS, "5AAF current transforms")?;
    let previous = memory.descriptor(local, 0x30, 64, RECORDS, "5AAF previous transforms")?;
    let remaps = memory.descriptor(local, 0x60, 4, RECORDS, "5AAF object remaps")?;
    let masks = memory.descriptor(local, 0x70, 4, RECORDS, "5AAF object masks")?;
    if previous.count != current.count || remaps.count != current.count {
        return Err("5AAF transform and remap V# row counts differ".into());
    }
    let packed_pointer = address([user[8], user[9]]);
    let packed_bytes = (packed_pointer >> 44) << 4;
    let mask_rows = masks.count;
    check_capacities(
        u64::from(mesh.count),
        packed_bytes,
        u64::from(remaps.count),
        mask_rows,
    )?;
    memory.input(masks.extent, "5AAF complete object masks")?;
    let parameters = exact_view(&mut memory, local, 0x50, [1, 0x120, RAW], "draw parameters")?;
    if !finite(memory.input(parameters.window(0x44, 8, 4)?, "5AAF draw scale")?) {
        return Err("5AAF draw scale contains a nonfinite value".into());
    }
    let frame = address(words(
        memory.input(at(local, 0x90, 8, 4)?, "5AAF frame pointer")?,
    ));
    let origin = memory.input(at(frame, 0xd0, 16, 4)?, "5AAF frame origin")?;
    if !finite(&origin[..12])
        || !finite(memory.input(at(frame, 0x160, 128, 4)?, "5AAF frame transforms")?)
    {
        return Err("5AAF frame contains a nonfinite transform".into());
    }

    let mesh = memory.capture(mesh.extent, "5AAF complete mesh")?;
    let packed = memory.capture(
        range((packed_pointer << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "5AAF packed vertex streams",
    )?;
    let remaps = memory.capture(remaps.extent, "5AAF complete remaps")?;
    let current = memory.capture(current.extent, "5AAF complete current transforms")?;
    let previous = memory.capture(previous.extent, "5AAF complete previous transforms")?;
    let input = Gs5aafMeshInput {
        entries: &entries.bytes,
        mesh: &mesh.bytes,
        packed: &packed.bytes,
        remaps: &remaps.bytes,
        current: &current.bytes,
        previous: &previous.bytes,
        mask_rows,
    };
    let texture = if let Some(atlas_material) = atlas_material {
        let [slot] = words(memory.input(
            arena.window(u64::from(atlas_material) + 4, 4, 4)?,
            "9546 atlas slot",
        )?);
        let textures = exact_view(
            &mut memory,
            global,
            0x10,
            [32, 0x20000, RECORDS],
            "9546 atlas descriptor table",
        )?;
        let slot = checks.select_table_slot(slot, textures.count)?;
        let descriptor_span = textures.record(slot, 32)?;
        let descriptor_guest_va = descriptor_span.start;
        let descriptor = words(memory.input(descriptor_span, "9546 atlas T#")?);
        let image = TSharp(descriptor);
        if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
            || descriptor[2] & !0xfff != 0
            || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
            || image.width() != 37
            || image.is_null()
        {
            return Err("9546 needs its checked linear sRGB 1D atlas".into());
        }
        checks.check_atlas_mesh(input, image.width())?;
        let format = tile::format(image.format()).ok_or("9546 atlas format unavailable")?;
        let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
        let backing = memory.capture(
            range(
                image.base_field(),
                layout.total_size,
                u64::from(layout.base_align),
            )?,
            "9546 atlas storage",
        )?;
        Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: backing.guest_va,
            bytes: backing.bytes,
        })
    } else {
        checks.check_mesh(input)?;
        None
    };
    memory
        .inputs
        .extend([entries, mesh, packed, remaps, current, previous]);
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture,
    })
}
