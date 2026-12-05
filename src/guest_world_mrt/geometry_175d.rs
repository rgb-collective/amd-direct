//! Immutable inputs for the captured selector-zero GS175D draws.

use super::{GeometryPlan, LIMIT, RAW, RECORDS, Reader, View, address, at, finite, range, words};
use crate::{
    amdgpu::{DOMAIN_GTT, Device},
    guest_mrt_shader::matches_shader,
    guest_texture::{NativeTexture, TSharp},
    guest_world_mrt::{
        PaletteRowSelector, WorldPaletteRow,
        pixel::{PixelTexture, ReadKind},
    },
    isa::{self, Format, rdna2},
    tile::{self, Layout},
};
use std::{collections::BTreeMap, sync::OnceLock};

pub(in crate::guest_world_mrt) const SHADER_WORDS: usize = 6848;
pub const GS175D_MAX_POINTS: u32 = 128;
const RETAIL_END: usize = 0x677c / 4;
const EMBEDDED_TABLE: usize = 0x6800 / 4;
const NATIVE_TABLE: usize = 0x8c00 / 4;
const DEBUG_TRANSFER: usize = 0x66dc / 4;
const ORIGINAL_SHA: [u8; 32] = [
    0x29, 0x31, 0x17, 0xf4, 0xc2, 0xa3, 0xa8, 0x44, 0xca, 0x9f, 0x59, 0x9f, 0xae, 0x35, 0xee, 0xfd,
    0xd5, 0x79, 0xa2, 0xb5, 0xc2, 0xf3, 0x51, 0x01, 0xad, 0x18, 0x6f, 0x7c, 0x1f, 0x50, 0x98, 0xce,
];
const NATIVE_SHA: [u8; 32] = [
    0xa3, 0xaf, 0x1a, 0x52, 0x55, 0x1f, 0x1f, 0x8c, 0x56, 0x86, 0xae, 0xcf, 0xca, 0xcb, 0xbb, 0x24,
    0x5f, 0x34, 0x65, 0x1e, 0xbb, 0x51, 0x60, 0x58, 0xcc, 0xc4, 0xd2, 0x94, 0xa5, 0x39, 0xbf, 0xb5,
];
const BACK_EDGES: [(usize, usize); 12] = [
    (0xf98, 0xf68),
    (0x1808, 0x1740),
    (0x1b60, 0x19a0),
    (0x241c, 0x1e88),
    (0x2f60, 0x2e94),
    (0x329c, 0x30e0),
    (0x3c68, 0x3c38),
    (0x4468, 0x43a4),
    (0x47c4, 0x4614),
    (0x5088, 0x4b00),
    (0x5ba8, 0x5ae4),
    (0x5efc, 0x5d4c),
];

pub(in crate::guest_world_mrt) fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SHADER_WORDS, ORIGINAL_SHA) {
        return Err("GS175D shader differs from the captured program".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            if text[RETAIL_END - 1] != 0xbf81_0000 || text[DEBUG_TRANSFER] != 0xbf97_0027 {
                return Err("GS175D debugger and data boundaries differ".into());
            }
            let (decoded, error) = isa::decode(&text[..RETAIL_END]);
            if let Some(error) = error {
                return Err(format!("GS175D retail code does not decode: {error:?}"));
            }
            for (word, inst) in &decoded {
                if inst.format != Format::Sopp || !matches!(inst.op, 2 | 4..=9) {
                    continue;
                }
                let target = ((*word + 1) as isize + text[*word] as i16 as isize) as usize;
                if decoded
                    .binary_search_by_key(&target, |(word, _)| *word)
                    .is_err()
                    || (target < *word && !BACK_EDGES.contains(&(*word * 4, target * 4)))
                {
                    return Err("GS175D branch differs from the checked retail control flow".into());
                }
            }
            let mut source = text.to_vec();
            source[DEBUG_TRANSFER] = 0xbf80_0000;
            source[RETAIL_END..EMBEDDED_TABLE].fill(0xbf9f_0000);
            let native = rdna2::lower(&source)?;
            rdna2::verify(&source, &native)?;
            if (
                native.vgprs,
                native.mads,
                native.branches,
                native.pc_relocs,
                native.image_sample_adjustments,
            ) != (133, 901, 133, 6, 0)
                || !native.islands.is_empty()
                || !matches_shader(&native.code, 9168, NATIVE_SHA)
                || native.code[NATIVE_TABLE..NATIVE_TABLE + SHADER_WORDS - EMBEDDED_TABLE]
                    != text[EMBEDDED_TABLE..]
            {
                return Err("GS175D native lowering or embedded lookup data differs".into());
            }
            let (decoded, complete) = isa::check::program_insts(&native.code);
            let relocs = isa::layout::pc_relocs(&decoded)?;
            if !complete
                || relocs.len() != 6
                || relocs.into_iter().any(|(getpc, add)| {
                    decoded[add].1.literal.is_none_or(|offset| {
                        (decoded[getpc].0 + 1) * 4 + offset as usize != NATIVE_TABLE * 4
                    })
                })
            {
                return Err("GS175D native lookup address does not reference its own data".into());
            }
            Ok(native.code)
        })
        .clone()
}

pub struct MeshInput<'a> {
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub foliage: &'a [u8],
    pub points: u32,
    pub clusters: u32,
    pub atlas_attributes: [u32; 2],
    pub atlas_width: u32,
}

pub struct ImageTables<'a> {
    pub wind: &'a [u8],
    pub quadrants: &'a [u8],
    pub decals: &'a [u8],
    pub wind_rows: u32,
    pub texture_slots: u32,
}

pub trait Gs175dChecks {
    fn check_mesh(&mut self, input: MeshInput<'_>) -> Result<[u32; 2], String>;
    fn select_poses(
        &mut self,
        remap: u32,
        object_rows: u32,
        bases: [u32; 2],
        fallbacks: [u32; 2],
        pose_rows: u32,
        joint: u32,
    ) -> Result<[u32; 3], String>;
    fn select_images(&mut self, tables: ImageTables<'_>) -> Result<[u32; 8], String>;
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
            "GS175D {role} capacity differs from the checked profile"
        ));
    }
    Ok(view)
}

/// The caller provides the verified 2A1B-published argument at the owning GFX checkpoint.
/// The native checks traverse all potentially reached rows before graphics submission.
pub(in crate::guest_world_mrt) fn prepare_geometry(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn Gs175dChecks,
    select: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<PixelTexture>), String> {
    let points = args[0];
    if !(1..=GS175D_MAX_POINTS).contains(&points) || args != [points, 1, 0, 0] || user[10] != 0 {
        return Err("GS175D requires a bounded selector-zero point draw".into());
    }
    let code = lower(text)?;
    let mut memory = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    let root = address([user[6], user[7]]);
    let draw = address(words(
        memory.input(at(root, 0, 8, 8)?, "GS175D draw pointer")?,
    ));
    if words::<1>(memory.input(at(draw, 0x48, 4, 4)?, "GS175D draw scale")?)[0] != 0 {
        return Err("GS175D draw scale differs from the measured zero".into());
    }

    let mesh_view = memory.descriptor(frame, 0x60, 1, RAW, "GS175D mesh")?;
    let packed_pointer = address([user[8], user[9]]);
    let packed_bytes = (packed_pointer >> 44) << 4;
    if !(16..=0x10000).contains(&mesh_view.count) || !mesh_view.count.is_multiple_of(4)
        || !(0x80..=0x20000).contains(&packed_bytes)
    {
        return Err("GS175D mesh and packed vertex views must be bounded".into());
    }
    let packed_range = range((packed_pointer << 4) & (LIMIT - 1), packed_bytes, 16)?;
    let mesh = memory.capture(mesh_view.extent, "GS175D complete mesh")?;
    let clusters = words::<1>(&mesh.bytes)[0] & 0x1ffff;
    if clusters == 0 || 12 + clusters * 16 > mesh_view.count || points > clusters * 2 {
        return Err("GS175D mesh cannot cover the checked one- or two-object draw".into());
    }
    let objects = points.div_ceil(clusters);
    let packed = memory.capture(packed_range, "GS175D packed attributes")?;
    let foliage_view = memory.descriptor(frame, 0, 80, RECORDS, "GS175D foliage records")?;
    if !(1..=256).contains(&foliage_view.count) {
        return Err("GS175D foliage exceeds its byte-indexed view".into());
    }
    let foliage = memory.capture(foliage_view.extent, "GS175D foliage backing")?;

    let object_control = exact_view(&mut memory, frame, 0x10, [1, 0x80, RAW], "object controls")?;
    let control_bytes = memory.input(object_control.extent, "GS175D object controls")?;
    let [previous_mode] = words(&control_bytes[0x58..]);
    if previous_mode != 1 {
        return Err("GS175D previous pose differs from the checked branch".into());
    }
    let defaults = words(&control_bytes[0x30..]);
    let remap_view = memory.descriptor(frame, 0x90, 4, RECORDS, "GS175D object remap")?;
    let object_rows = remap_view.count;
    if !(objects..=8192).contains(&object_rows) {
        return Err("GS175D remap exceeds its checked object and mask range".into());
    }
    let model = exact_view(
        &mut memory,
        frame,
        0x50,
        [64, object_rows, RECORDS],
        "current matrix",
    )?;
    let previous_model = exact_view(
        &mut memory,
        frame,
        0x20,
        [64, object_rows, RECORDS],
        "previous matrix",
    )?;
    let current_poses = exact_view(
        &mut memory,
        frame,
        0x80,
        [4, object_rows, RECORDS],
        "current pose indices",
    )?;
    let previous_poses = exact_view(
        &mut memory,
        frame,
        0x40,
        [4, object_rows, RECORDS],
        "previous pose indices",
    )?;
    let masks = exact_view(&mut memory, frame, 0xa0, [4, 256, RECORDS], "object bitset")?;
    let mut objects_to_check = Vec::with_capacity(objects as usize);
    let mut atlas_attributes = [0; 2];
    for ordinal in 0..objects {
        let [remap] = words(memory.input(remap_view.record(ordinal, 4)?, "GS175D remap word")?);
        let object_id = select(remap, WorldPaletteRow::Fallback, object_rows)?;
        let object = memory.input(model.record(object_id, 64)?, "GS175D current matrix")?;
        atlas_attributes[ordinal as usize] = words::<1>(&object[0x34..])[0];
        if !finite(&object[..48])
            || !finite(
                &memory.input(
                    previous_model.record(object_id, 64)?,
                    "GS175D previous matrix",
                )?[..48],
            )
        {
            return Err("GS175D model matrix contains nonfinite values".into());
        }
        let [current] = words(memory.input(
            current_poses.record(object_id, 4)?,
            "GS175D current pose index",
        )?);
        let [previous] = words(memory.input(
            previous_poses.record(object_id, 4)?,
            "GS175D previous pose index",
        )?);
        memory.input(masks.record(object_id >> 5, 4)?, "GS175D object mask")?;
        objects_to_check.push((remap, object_id, [current, previous]));
    }

    let images = exact_view(&mut memory, global, 0x10, [32, 131072, RECORDS], "T# table")?;
    let materials = exact_view(
        &mut memory,
        scene,
        0x560,
        [1, 0x0ae00000, RAW],
        "material table",
    )?;
    let [atlas_slot] = words(memory.input(
        materials.window(u64::from(user[11]) + 8, 4, 4)?,
        "GS175D atlas index",
    )?);
    let atlas_slot = select(atlas_slot, WorldPaletteRow::Entity, images.count)?;
    let atlas_va = images.record(atlas_slot, 32)?.start;
    let atlas_raw = words(memory.input(at(atlas_va, 0, 32, 4)?, "GS175D atlas T#")?);
    let atlas = TSharp(atlas_raw);
    checked_image_layout(atlas, &[ATLAS])?;
    let joint_masks = checks.check_mesh(MeshInput {
        mesh: &mesh.bytes,
        packed: &packed.bytes,
        foliage: &foliage.bytes,
        points,
        clusters,
        atlas_attributes,
        atlas_width: atlas.width(),
    })?;
    memory.inputs.extend([mesh, packed, foliage]);

    let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "GS175D scene palette")?;
    for ((remap, object_id, bases), joint_mask) in objects_to_check.into_iter().zip(joint_masks) {
        if joint_mask == 0 || joint_mask & 1 != 0 {
            return Err("GS175D native mesh proof returned an invalid set of joints".into());
        }
        for joint in 1..u32::BITS {
            if joint_mask & (1 << joint) == 0 {
                continue;
            }
            let [proved_object, current_row, previous_row] =
                checks.select_poses(remap, object_rows, bases, defaults, palette.count, joint)?;
            if proved_object != object_id {
                return Err("GS175D native pose selection differs from the checked object".into());
            }
            for row in [current_row, previous_row] {
                if !finite(memory.input(palette.record(row, 48)?, "GS175D selected pose")?) {
                    return Err("GS175D selected pose contains nonfinite values".into());
                }
            }
        }
    }

    let entity_control = exact_view(&mut memory, frame, 0x30, [1, 0x44, RAW], "entity controls")?;
    let entity_args = memory.input(entity_control.extent, "GS175D entity controls")?;
    let [entity] = words(&entity_args[0x14..]);
    let entities = exact_view(
        &mut memory,
        scene,
        0x590,
        [48, 20000, RECORDS],
        "entity table",
    )?;
    let entity = select(entity, WorldPaletteRow::Entity, entities.count)?;
    let [style_word] = words(memory.input(
        entities.window(u64::from(entity) * 48 + 0x24, 4, 4)?,
        "GS175D style selector",
    )?);
    let styles = exact_view(
        &mut memory,
        scene,
        0x190,
        [76, 8000, RECORDS],
        "style table",
    )?;
    let style = select(style_word, WorldPaletteRow::Fallback, styles.count)?;
    memory.input(styles.record(style, 76)?, "GS175D selected style")?;

    let camera = address(words(
        memory.input(at(frame, 0xe0, 8, 8)?, "GS175D camera pointer")?,
    ));
    memory.input(at(camera, 0xc0, 32, 4)?, "GS175D camera controls")?;
    if !finite(memory.input(at(camera, 0x160, 128, 4)?, "GS175D camera matrices")?) {
        return Err("GS175D camera matrices contain nonfinite values".into());
    }
    let raster_constants =
        exact_view(&mut memory, frame, 0x70, [1, 0x120, RAW], "position scales")?;
    memory.input(
        raster_constants.window(0x44, 8, 4)?,
        "GS175D position scales",
    )?;
    let state = exact_view(
        &mut memory,
        scene,
        0x320,
        [0x7fc, 1, RECORDS],
        "lighting state",
    )?;
    memory.input(state.window(0, 0x7f4, 4)?, "GS175D lighting state prefix")?;
    let lights = exact_view(
        &mut memory,
        scene,
        0x370,
        [0x800, 1, RECORDS],
        "lighting constants",
    )?;
    memory.input(
        lights.window(0, 0x610, 4)?,
        "GS175D lighting constants prefix",
    )?;

    let samplers = exact_view(&mut memory, global, 0, [16, 128, RECORDS], "sampler table")?;
    for (slot, expected) in [
        (0x40, [0x92, 0x00ff_f000, 0x0a50_0000, 0]),
        (0x41, [0x92, 0x00ff_f000, 0x0650_0000, 0]),
        (0x42, [0, 0x00ff_f000, 0x0650_0000, 0]),
        (0x43, [0, 0x00ff_f000, 0x0a50_0000, 0]),
    ] {
        if words::<4>(memory.input(samplers.record(slot, 16)?, "GS175D selected sampler")?)
            != expected
        {
            return Err("GS175D sampler differs from the captured controls".into());
        }
    }
    let wind = exact_view(
        &mut memory,
        scene,
        0x1c0,
        [0x2a8, 2, RECORDS],
        "wind records",
    )?;
    let wind = memory.capture(wind.extent, "GS175D both wind records")?;
    for offset in [0x200, 0x3e0] {
        let eddies = exact_view(&mut memory, scene, offset, [60, 2, RECORDS], "wind eddies")?;
        memory.input(eddies.extent, "GS175D wind eddies")?;
    }
    let quadrants = exact_view(&mut memory, scene, 0x4a0, [24, 1, RECORDS], "quadrants")?;
    let quadrants = memory.capture(quadrants.extent, "GS175D quadrant table")?;
    let decals = exact_view(&mut memory, scene, 0x530, [0x90, 4, RECORDS], "decals")?;
    let decals = memory.capture(decals.extent, "GS175D decal table")?;
    let slots = checks.select_images(ImageTables {
        wind: &wind.bytes,
        quadrants: &quadrants.bytes,
        decals: &decals.bytes,
        wind_rows: 2,
        texture_slots: images.count,
    })?;
    memory.inputs.extend([wind, quadrants, decals]);

    let mut bindings = BTreeMap::new();
    bindings.insert(atlas_va, atlas);
    for (offset, profile) in FIXED_IMAGES {
        let location = at(scene, offset, 32, 4)?;
        let va = location.start;
        let descriptor = TSharp(words(memory.input(location, "GS175D inline texture")?));
        checked_image_layout(descriptor, &[profile])?;
        bindings.insert(va, descriptor);
    }
    let inline_atlas = at(frame, 0xc0, 32, 4)?;
    let va = inline_atlas.start;
    let descriptor = TSharp(words(memory.input(inline_atlas, "GS175D inline atlas")?));
    checked_image_layout(descriptor, &[INLINE_ATLAS])?;
    bindings.insert(va, descriptor);
    for (index, slot) in slots.into_iter().enumerate() {
        let location = images.record(slot, 32)?;
        let va = location.start;
        let descriptor = TSharp(words(memory.input(location, "GS175D selected texture")?));
        let profiles = if index < 4 {
            &QUADRANTS[..]
        } else {
            &DECALS[..]
        };
        checked_image_layout(descriptor, profiles)?;
        bindings.insert(va, descriptor);
    }

    let inputs = std::mem::take(&mut memory.inputs);
    drop(memory);
    let mut textures = Vec::with_capacity(bindings.len());
    let mut texture_bytes = 0;
    for (descriptor_va, descriptor) in bindings {
        let layout = image_layout(descriptor)?;
        texture_bytes += layout.total_size;
        if texture_bytes > 32 * 1024 * 1024 {
            return Err("GS175D sampled images exceed the checked byte budget".into());
        }
        let guest_base = descriptor.base_field();
        let mut bytes = vec![0; layout.total_size as usize];
        read(ReadKind::SampledImage, guest_base, &mut bytes)?;
        textures.push(PixelTexture {
            descriptor_va,
            guest_base,
            descriptor: descriptor.0,
            bytes,
        });
    }
    Ok((
        GeometryPlan {
            code,
            inputs,
            texture: None,
        },
        textures,
    ))
}

/// Bind only a texture already retained by the exact GS175D plan.
pub(in crate::guest_world_mrt) fn bind_texture<'d>(
    device: &'d Device,
    texture: &PixelTexture,
) -> Result<NativeTexture<'d>, String> {
    let view = TSharp(texture.descriptor);
    let layout = image_layout(view)?;
    if view.base_field() != texture.guest_base || texture.bytes.len() as u64 != layout.total_size {
        return Err("GS175D image storage differs from the checked T# and extent".into());
    }
    let buffer = device.alloc_initialized(&texture.bytes, DOMAIN_GTT)?;
    range(buffer.va, layout.total_size, u64::from(layout.base_align))?;
    let descriptor = native_image_descriptor(view, buffer.va);
    Ok(NativeTexture { buffer, descriptor })
}

fn native_image_descriptor(view: TSharp, address: u64) -> [u32; 8] {
    let mut out = view.retargeted(address, view.tile_mode()).0;
    out[1] &= !(1 << 29);
    out[2] = out[2] & (0xfff | 0x3fff << 14) | 1 << 31;
    // These authenticated 3D views retain the original depth in word 4.
    out[5] = out[5] & (0xf << 4 | 1 << 23) | 4 << 20;
    out
}

pub(super) type ImageControls = [u32; 7];

pub(super) fn checked_image_layout(view: TSharp, shapes: &[ImageControls]) -> Result<Layout, String> {
    let mut controls: ImageControls = view.0[1..].try_into().unwrap();
    controls[0] &= !0xff;
    if !shapes.contains(&controls) {
        return Err(format!(
            "GS175D sampled T# differs from its verified controls: {controls:x?}"
        ));
    }
    image_layout(view)
}

pub(super) fn image_layout(view: TSharp) -> Result<Layout, String> {
    let format =
        tile::format(view.format()).ok_or("GS175D image format is outside the tile table")?;
    let surface = view.surface(format, view.max_mip() + 1, 1)?;
    let layout = Layout::new(&surface)?;
    let base = view.base_field();
    range(base, layout.total_size, u64::from(layout.base_align))?;
    Ok(layout)
}

pub(super) const ATLAS: ImageControls = [
    0xc8200000, 0x0000003f, 0x80000fac, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
];

pub(super) const INLINE_ATLAS: ImageControls = [
    0xc4700000, 0x0000001f, 0x80000fac, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
];

pub(super) const QUADRANTS: [ImageControls; 2] = [
    [
        0xca900000, 0x00ffc0ff, 0x90580fac, 0x00000000, 0x00700080, 0x00000000, 0x00000000,
    ],
    [
        0x03800000, 0x00000000, 0x90500fac, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
    ],
];
pub(super) const DECALS: [ImageControls; 1] = [[
    0xca900000, 0x00ffc0ff, 0x905a0fac, 0x00000000, 0x007000a0, 0x00000000, 0x00000000,
]];
pub(super) const FIXED_IMAGES: [(u64, ImageControls); 14] = [
    (
        0x0650,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000001f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x07b0,
        [
            0xc0100000, 0x000fc00f, 0xa0500204, 0x0000003f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0930,
        [
            0xc3800000, 0x0080007f, 0x90500f2e, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0990,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000003f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x09d0,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000003f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0b10,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000003f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0c90,
        [
            0xc0700000, 0x01b4c17f, 0x90500204, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0d50,
        [
            0xca900000, 0x001fc01f, 0x90550fac, 0x00000000, 0x00700050, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0d90,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000001f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x0ef0,
        [
            0x03800000, 0x00000000, 0xa0500fac, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x1030,
        [
            0x03800000, 0x00000000, 0xa0500fac, 0x00000000, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x10d0,
        [
            0xcb500000, 0x007fc07f, 0x90590fac, 0x00000000, 0x00700090, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x1110,
        [
            0xcb500000, 0x000fc00f, 0x90560fac, 0x00000000, 0x00700060, 0x00000000, 0x00000000,
        ],
    ),
    (
        0x1130,
        [
            0xc4700000, 0x000fc00f, 0xa0500fac, 0x0000003f, 0x00700000, 0x00000000, 0x00000000,
        ],
    ),
];
