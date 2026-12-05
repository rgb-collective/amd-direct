//! Geometry inputs for the measured GS A209 compact and folded draws.

use super::{
    GeometryPlan, LIMIT, LIST_RECORDS, RAW, RECORDS, Reader, View, address, at, finite, range, words,
    gs175d::{ATLAS, DECALS, FIXED_IMAGES, INLINE_ATLAS, QUADRANTS, checked_image_layout, image_layout},
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    guest_world_mrt::{
        Gs175dImageTables, PaletteRowSelector, WorldPaletteRow, pixel::{PixelTexture, ReadKind},
    },
    isa::{self, Format, rdna2},
};
use std::{collections::BTreeMap, ops::Range, sync::OnceLock};

const SHADER_WORDS: usize = 6464;
const RETAIL_END: usize = 0x6174 / 4;
const EMBEDDED_TABLE: usize = 0x6200 / 4;
const NATIVE_TABLE: usize = 0x8400 / 4;
const DEBUG_TRANSFER: usize = 0x60d8 / 4;
const ORIGINAL_SHA: [u8; 32] = [
    0xea, 0x9d, 0xb9, 0xd4, 0x65, 0xfd, 0x40, 0x9f, 0xf9, 0x64, 0x0a, 0x63, 0x7b, 0x33, 0x16, 0x60,
    0xab, 0x56, 0xa8, 0xb4, 0xa3, 0x8c, 0xfe, 0xd8, 0x1f, 0xc6, 0x0a, 0xf8, 0x90, 0xe5, 0xfe, 0x58,
];
const NATIVE_SHA: [u8; 32] = [
    0x71, 0xc2, 0x37, 0xfa, 0x81, 0x6e, 0xc2, 0x27, 0x02, 0x8b, 0x21, 0x02, 0xd5, 0xc8, 0xdb, 0x15,
    0x2f, 0xda, 0x6d, 0xdc, 0xc6, 0xbd, 0xf8, 0xa1, 0x76, 0x19, 0xb2, 0xc6, 0x30, 0xa1, 0x2f, 0xd6,
];
const BACK_EDGES: [(usize, usize); 12] = [
    (0xc5c, 0xc28),
    (0x145c, 0x1390),
    (0x16f0, 0x1534),
    (0x2000, 0x1a70),
    (0x2b44, 0x2a7c),
    (0x2dcc, 0x2c14),
    (0x34f0, 0x34bc),
    (0x3cc0, 0x3bfc),
    (0x3f64, 0x3db4),
    (0x48a0, 0x431c),
    (0x5410, 0x534c),
    (0x56b4, 0x5504),
];

pub(in crate::guest_world_mrt) fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, SHADER_WORDS, ORIGINAL_SHA) {
        return Err("A209 shader differs from the captured program".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            if text[RETAIL_END - 1] != 0xbf81_0000 || text[DEBUG_TRANSFER] != 0xbf97_0026 {
                return Err("A209 debugger and data boundaries differ".into());
            }
            let (decoded, error) = isa::decode(&text[..RETAIL_END]);
            if let Some(error) = error {
                return Err(format!("A209 retail code does not decode: {error:?}"));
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
                    return Err("A209 branch differs from the checked retail control flow".into());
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
            ) != (125, 834, 127, 6, 0)
                || !native.islands.is_empty()
                || !matches_shader(&native.code, 8656, NATIVE_SHA)
                || native.code[NATIVE_TABLE..NATIVE_TABLE + SHADER_WORDS - EMBEDDED_TABLE]
                    != text[EMBEDDED_TABLE..]
            {
                return Err("A209 native lowering or embedded lookup data differs".into());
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
                return Err("A209 native lookup address does not reference its own data".into());
            }
            Ok(native.code)
        })
        .clone()
}

pub struct GsA209MeshInput<'a> {
    pub entries: &'a [u8],
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub foliage: &'a [u8],
    pub remaps: &'a [u8],
    pub current: &'a [u8],
    pub previous: &'a [u8],
    pub mask_rows: u32,
    pub atlas_width: u32,
    pub folded_three: bool,
}

pub trait GsA209Checks {
    fn select_group(&mut self, selector: u32, tag: Option<u32>) -> Result<u32, String>;
    fn check_mesh(&mut self, input: GsA209MeshInput<'_>) -> Result<(), String>;
    fn select_images(&mut self, input: Gs175dImageTables<'_>) -> Result<[u32; 8], String>;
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
        return Err(format!("A209 {role} capacity differs from the checked profile"));
    }
    Ok(view)
}

/// The enclosing draw must prove the exact released 5444 or 368F tag and 6D9F list publication.
pub(in crate::guest_world_mrt) fn prepare_geometry(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    published: Range<u64>,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn GsA209Checks,
    select: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<PixelTexture>), String> {
    let selector = user[10];
    let mode = selector & 0xf800_0000;
    let members = crate::guest_world_mrt::check_a209_arguments(args[0], selector, args)?;
    let (mesh_bytes, packed_bytes, foliage_rows, object_rows) = match (mode, args) {
        (0x1800_0000, [3, 1, 0, 0]) => (0x170, 0x600, 11, 3),
        (0x1800_0000, [14, 1, 0, 0]) => (0x2530, 0x5240, 50, 7),
        (0x1800_0000, [23, 1, 0, 0]) => (0x4210, 0x8690, 27, 5),
        (0x3800_0000, [1, 1, 0, 0]) => (0xf0, 0x490, 256, 13),
        (0x7800_0000, [1, 1, 0, 0]) => (0x70, 0x190, 11, 3),
        _ => return Err("A209 requires its checked compact point arguments".into()),
    };
    let entry_bytes = u64::from(members) * 4;
    if published.end.checked_sub(published.start) != Some(entry_bytes) {
        return Err("A209 requires the exact released compact list".into());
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

    let materials = exact_view(
        &mut memory, scene, 0x560, [1, 0x0ae00000, RAW], "material and tag table",
    )?;
    let tag_offset = checks.select_group(selector, None)?;
    let [tag] = words(memory.input(materials.window(u64::from(tag_offset), 4, 4)?,
                                  "A209 released compact tag")?);
    let first = checks.select_group(selector, Some(tag))?;
    if !first.is_multiple_of(16) {
        return Err("A209 compact list does not start at its verified allocator block".into());
    }
    let state = exact_view(
        &mut memory, scene, 0x320, [0x7fc, 1, RECORDS], "lighting and compact state",
    )?;
    let [slot] = words(memory.input(state.window(0x7f8, 4, 4)?, "A209 compact descriptor slot")?);
    let tables = exact_view(
        &mut memory, global, 0x20, [16, 0x30000, RECORDS], "compact table",
    )?;
    let slot = select(slot, WorldPaletteRow::Entity, tables.count)?;
    let raw = words(memory.input(tables.record(slot, 16)?, "A209 compact V#")?);
    let compact = View::checked(raw, 4, LIST_RECORDS, "A209 compact list")?;
    if compact.count != 0x40000 || compact.window(u64::from(first) * 4, entry_bytes, 4)? != published {
        return Err("A209 compact list differs from the released allocation".into());
    }
    let entries = memory.capture(published, "A209 exact retired compact entries")?;

    let draw = address(words(memory.input(at(root, 0, 8, 8)?, "A209 draw pointer")?));
    memory.input(at(draw, 0x48, 4, 4)?, "A209 draw scale")?;
    let mesh_view = exact_view(&mut memory, frame, 0x50, [1, mesh_bytes, RAW], "mesh")?;
    let packed_pointer = address([user[8], user[9]]);
    if (packed_pointer >> 44) << 4 != packed_bytes {
        return Err("A209 packed vertices differ from the checked extent".into());
    }
    let mesh = memory.capture(mesh_view.extent, "A209 complete mesh")?;
    let packed = memory.capture(
        range((packed_pointer << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "A209 packed vertex streams",
    )?;
    let foliage_view = exact_view(&mut memory, frame, 0, [80, foliage_rows, RECORDS], "foliage")?;
    let foliage = memory.capture(foliage_view.extent, "A209 complete foliage table")?;
    let current_view = exact_view(&mut memory, frame, 0x40, [64, object_rows, RECORDS], "current matrices")?;
    let previous_view = exact_view(&mut memory, frame, 0x20, [64, object_rows, RECORDS], "previous matrices")?;
    let remap_view = exact_view(&mut memory, frame, 0x70, [4, object_rows, RECORDS], "object remap")?;
    let mask_view = memory.descriptor(frame, 0x80, 4, RECORDS, "A209 object mask")?;
    if !(1..=256).contains(&mask_view.count) {
        return Err("A209 object mask exceeds its checked extent".into());
    }
    let mask_rows = mask_view.count;
    memory.input(mask_view.extent, "A209 complete object mask")?;
    let current = memory.capture(current_view.extent, "A209 complete current matrices")?;
    let previous = memory.capture(previous_view.extent, "A209 complete previous matrices")?;
    let remaps = memory.capture(remap_view.extent, "A209 complete object remaps")?;

    let images = exact_view(&mut memory, global, 0x10, [32, 131072, RECORDS], "T# table")?;
    let [atlas_slot] = words(memory.input(
        materials.window(u64::from(user[11]) + 8, 4, 4)?, "A209 atlas index",
    )?);
    let atlas_slot = select(atlas_slot, WorldPaletteRow::Entity, images.count)?;
    let atlas_va = images.record(atlas_slot, 32)?.start;
    let atlas = TSharp(words(memory.input(at(atlas_va, 0, 32, 4)?, "A209 atlas T#")?));
    checked_image_layout(atlas, &[ATLAS])?;
    checks.check_mesh(GsA209MeshInput {
        entries: &entries.bytes,
        mesh: &mesh.bytes,
        packed: &packed.bytes,
        foliage: &foliage.bytes,
        remaps: &remaps.bytes,
        current: &current.bytes,
        previous: &previous.bytes,
        mask_rows,
        atlas_width: atlas.width(),
        folded_three: mode == 0x7800_0000,
    })?;
    memory.inputs.extend([entries, mesh, packed, foliage, remaps, current, previous]);

    let entity_control = exact_view(&mut memory, frame, 0x30, [1, 0x44, RAW], "entity controls")?;
    let entity_args = memory.input(entity_control.extent, "A209 entity controls")?;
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
        "A209 style selector",
    )?);
    let styles = exact_view(
        &mut memory,
        scene,
        0x190,
        [76, 8000, RECORDS],
        "style table",
    )?;
    let style = select(style_word, WorldPaletteRow::Fallback, styles.count)?;
    memory.input(styles.record(style, 76)?, "A209 selected style")?;

    let camera = address(words(
        memory.input(at(frame, 0xc0, 8, 8)?, "A209 camera pointer")?,
    ));
    memory.input(at(camera, 0xc0, 32, 4)?, "A209 camera controls")?;
    if !finite(memory.input(at(camera, 0x160, 128, 4)?, "A209 camera matrices")?) {
        return Err("A209 camera matrices contain nonfinite values".into());
    }
    let raster_constants =
        exact_view(&mut memory, frame, 0x60, [1, 0x120, RAW], "position scales")?;
    memory.input(
        raster_constants.window(0x44, 8, 4)?,
        "A209 position scales",
    )?;
    memory.input(state.window(0, 0x7f4, 4)?, "A209 lighting state prefix")?;
    let lights = exact_view(
        &mut memory,
        scene,
        0x370,
        [0x800, 1, RECORDS],
        "lighting constants",
    )?;
    memory.input(
        lights.window(0, 0x610, 4)?,
        "A209 lighting constants prefix",
    )?;

    let samplers = exact_view(&mut memory, global, 0, [16, 128, RECORDS], "sampler table")?;
    for (slot, expected) in [
        (0x40, [0x92, 0x00ff_f000, 0x0a50_0000, 0]),
        (0x41, [0x92, 0x00ff_f000, 0x0650_0000, 0]),
        (0x42, [0, 0x00ff_f000, 0x0650_0000, 0]),
        (0x43, [0, 0x00ff_f000, 0x0a50_0000, 0]),
    ] {
        if words::<4>(memory.input(samplers.record(slot, 16)?, "A209 selected sampler")?)
            != expected
        {
            return Err("A209 sampler differs from the captured controls".into());
        }
    }
    let wind = exact_view(
        &mut memory,
        scene,
        0x1c0,
        [0x2a8, 2, RECORDS],
        "wind records",
    )?;
    let wind = memory.capture(wind.extent, "A209 both wind records")?;
    for offset in [0x200, 0x3e0] {
        let eddies = exact_view(&mut memory, scene, offset, [60, 2, RECORDS], "wind eddies")?;
        memory.input(eddies.extent, "A209 wind eddies")?;
    }
    let quadrants = exact_view(&mut memory, scene, 0x4a0, [24, 1, RECORDS], "quadrants")?;
    let quadrants = memory.capture(quadrants.extent, "A209 quadrant table")?;
    let decals = exact_view(&mut memory, scene, 0x530, [0x90, 4, RECORDS], "decals")?;
    let decals = memory.capture(decals.extent, "A209 decal table")?;
    let slots = checks.select_images(Gs175dImageTables {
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
        let descriptor = TSharp(words(memory.input(location, "A209 inline texture")?));
        checked_image_layout(descriptor, &[profile])?;
        bindings.insert(va, descriptor);
    }
    let inline_atlas = at(frame, 0xa0, 32, 4)?;
    let va = inline_atlas.start;
    let descriptor = TSharp(words(memory.input(inline_atlas, "A209 inline atlas")?));
    checked_image_layout(descriptor, &[INLINE_ATLAS])?;
    bindings.insert(va, descriptor);
    for (index, slot) in slots.into_iter().enumerate() {
        let location = images.record(slot, 32)?;
        let va = location.start;
        let descriptor = TSharp(words(memory.input(location, "A209 selected texture")?));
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
            return Err("A209 sampled images exceed the checked byte budget".into());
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
