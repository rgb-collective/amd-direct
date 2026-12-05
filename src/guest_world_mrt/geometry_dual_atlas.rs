//! Ordered geometry for GS5789's two independently checked atlas texels.

use super::{
    GeometryPlan, GeometryTexture, LIMIT, MAX_POINTS, RAW, RECORDS, Reader, address, at,
    checked_list, finite, range, words,
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    guest_world_mrt::{DualAtlasMeshCheck, PaletteRowSelector, WorldPaletteRow},
    isa::{self, Format, rdna2},
    tile,
};
use std::{ops::Range, sync::OnceLock};

const GS_DWORDS: usize = 828;
const DEBUG_BRANCH: usize = 0x1f8 / 4;
const RETAIL_DWORDS: usize = 0xc68 / 4;
const NATIVE_DWORDS: usize = 1130;
const MAX_PACKED_BYTES: u64 = 0x90000;
const ORIGINAL_SHA: [u8; 32] = [
    0x1c, 0x57, 0x51, 0x89, 0xe2, 0xb9, 0x69, 0x5d, 0x24, 0x8e, 0x0d, 0x78, 0xc0, 0xe9, 0x47, 0xdc,
    0x83, 0xa2, 0xf4, 0xfa, 0xde, 0xf2, 0x43, 0x2d, 0xb2, 0xca, 0x51, 0x84, 0x42, 0x88, 0xd0, 0x1d,
];
const NATIVE_SHA: [u8; 32] = [
    0xce, 0x5a, 0x80, 0x26, 0xa9, 0x7a, 0x23, 0xbf, 0xb5, 0x19, 0x21, 0x74, 0xb2, 0x23, 0x66, 0x91,
    0x2b, 0x2d, 0xd5, 0x18, 0x5b, 0x28, 0x1a, 0x45, 0x19, 0x51, 0x11, 0x98, 0x83, 0x2d, 0xe7, 0xa1,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, GS_DWORDS, ORIGINAL_SHA) {
        return Err("GS5789 world geometry shader differs from the verified program".into());
    }
    NATIVE
        .get_or_init(|| {
            let prefix = &text[..RETAIL_DWORDS];
            let (instructions, decode_error) = isa::decode(prefix);
            if let Some(error) = decode_error {
                return Err(format!(
                    "GS5789 world geometry retail decode failed: {error:?}"
                ));
            }
            if prefix.last() != Some(&0xbf81_0000)
                || prefix[DEBUG_BRANCH] != 0xbf97_029b
                || DEBUG_BRANCH + 1 + 0x29b != RETAIL_DWORDS
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("GS5789 world geometry debugger boundary differs".into());
            }
            for &(offset, ref inst) in &instructions {
                if offset == DEBUG_BRANCH {
                    continue;
                }
                match (inst.format, inst.op) {
                    (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09) => {
                        let target = (offset as isize + 1) + prefix[offset] as i16 as isize;
                        if target <= offset as isize
                            || instructions
                                .binary_search_by_key(&(target as usize), |(at, _)| *at)
                                .is_err()
                        {
                            return Err(
                                "GS5789 world geometry branch escapes its retail instructions"
                                    .into(),
                            );
                        }
                    }
                    (Format::Sopp, 0x01) if offset + 1 == RETAIL_DWORDS => {}
                    (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
                    (Format::Sopp, _)
                    | (Format::Sop1, 0x1f..=0x22)
                    | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                        return Err(
                            "GS5789 world geometry has unexpected retail control flow".into()
                        );
                    }
                    _ => {}
                }
            }
            // CDBG_SYS alone enters the system debugger path. The retail prefix
            // retains all ordinary shader operations and never calls the tail.
            let mut retail = prefix.to_vec();
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let lowered = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &lowered)?;
            if (
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
                lowered.pc_relocs,
                lowered.image_sample_adjustments,
            ) != (57, 109, 18, 0, 0)
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, NATIVE_DWORDS, NATIVE_SHA)
            {
                return Err("world native geometry differs from verified retail lowering".into());
            }
            Ok(lowered.code)
        })
        .clone()
}
/// Retains the exact original ordered list and stages only rows selected by
/// the Radeon resource proof.
pub(in super::super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut DualAtlasMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = expected_args else {
        return Err("GS5789 geometry requires one bounded ordered point list".into());
    };
    let code = lower(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let draw_root = address([user[6], user[7]]);
    let ordered = checked_list(
        &mut memory,
        global,
        user[10],
        points,
        published_list,
        Some(&mut *select_row),
    )?
    .to_vec();

    let mesh = memory.descriptor(local, 0x20, 1, RAW, "GS5789 mesh")?;
    let scale = memory.descriptor(local, 0x30, 1, RAW, "GS5789 scale")?;
    let model = memory.descriptor(local, 0x40, 1, RAW, "GS5789 model")?;
    let frame = address(words(
        memory.input(at(local, 0x50, 8, 8)?, "GS5789 frame pointer")?,
    ));
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "GS5789 scale scalars")?)
        || !finite(memory.input(model.window(0, 128, 4)?, "GS5789 model matrices")?)
        || !finite(memory.input(at(frame, 0x160, 128, 4)?, "GS5789 frame matrices")?)
    {
        return Err("GS5789 transform contains a nonfinite value".into());
    }
    let draw = address(words(
        memory.input(range(draw_root, 8, 8)?, "GS5789 draw pointer")?,
    ));
    let [draw_atlas] = words(memory.input(range(draw, 4, 4)?, "GS5789 draw atlas selector")?);
    let object = memory.descriptor(local, 0x10, 1, RAW, "GS5789 object")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "GS5789 entities")?;
    let [entity] = words(memory.input(object.window(0x14, 4, 4)?, "GS5789 entity index")?);
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let [flags] = words(memory.input(entities.record(entity, 4)?, "GS5789 selected entity")?);
    let fallback = memory.descriptor(scene, 0x490, 8, RECORDS, "GS5789 atlas selectors")?;
    let row = select_row(flags, WorldPaletteRow::Fallback, fallback.count)?;
    let [fallback_bits] =
        words(memory.input(fallback.record(row, 4)?, "GS5789 selected atlas row")?);

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "GS5789 materials")?;
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "GS5789 textures")?;
    let offset = user[11]
        .checked_add(4)
        .ok_or("GS5789 material offset wraps in the shader")?;
    let [slot] = words(memory.input(
        materials.window(u64::from(offset), 4, 4)?,
        "GS5789 atlas T# slot",
    )?);
    let slot = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let texel_descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = texel_descriptor_span.start;
    let descriptor = words(memory.input(texel_descriptor_span, "GS5789 atlas T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("GS5789 requires a verified linear RGBA8 sRGB 1D atlas".into());
    }
    let selector = select_row(
        fallback_bits,
        WorldPaletteRow::Atlas {
            fallback_bits: draw_atlas,
        },
        image.width(),
    )?;

    let packed_words = address([user[8], user[9]]);
    let packed_bytes = (packed_words >> 44) << 4;
    if !(128..=MAX_PACKED_BYTES).contains(&packed_bytes) {
        return Err("GS5789 packed stream exceeds its bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed = memory.capture(range(packed_va, packed_bytes, 16)?, "GS5789 packed stream")?;
    memory.inputs.push(packed);
    let mesh = memory.capture(mesh.extent, "GS5789 complete mesh")?;
    check_mesh(
        &ordered,
        &mesh.bytes,
        &memory.inputs.last().unwrap().bytes,
        image.width(),
        f32::from_bits(selector),
    )?;
    memory.inputs.push(mesh);

    let format = tile::format(image.format()).ok_or("GS5789 atlas format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let source = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "GS5789 atlas backing",
    )?;
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: source.guest_va,
            bytes: source.bytes,
        }),
    })
}
