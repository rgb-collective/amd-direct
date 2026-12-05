//! Ordered resource validation and retail lowering for GS8166.

use super::{
    GeometryPlan, GeometryTexture, LIMIT, MAX_PACKED_BYTES, MAX_POINTS, RAW, RECORDS, Reader,
    address, at, checked_list, finite, range, words,
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    guest_world_mrt::{IndexedOrderedMeshCheck, PaletteRowSelector, WorldPaletteRow},
    isa::{self, Format, rdna2},
    tile,
};
use std::{ops::Range, sync::OnceLock};

const GS_DWORDS: usize = 852;
const DEBUG_BRANCH: usize = 0x25c / 4;
const RETAIL_DWORDS: usize = 0xcd0 / 4;
const NATIVE_DWORDS: usize = 1092;
const ORIGINAL_SHA: [u8; 32] = [
    0xd9, 0xf2, 0xdd, 0x81, 0xb2, 0x8e, 0x40, 0xe8, 0x00, 0x1e, 0xdf, 0x63, 0x6d, 0x2e, 0x91, 0xd8,
    0xec, 0x44, 0x84, 0x1f, 0x33, 0xec, 0xfa, 0x84, 0xd9, 0x83, 0x65, 0x41, 0x88, 0x88, 0x41, 0xcb,
];
const NATIVE_SHA: [u8; 32] = [
    0x79, 0xb6, 0x4e, 0x67, 0xa4, 0x63, 0x6e, 0x29, 0x81, 0x97, 0xa3, 0x82, 0x09, 0x6e, 0xa7, 0xd6,
    0x77, 0xa8, 0x5d, 0xc1, 0xf5, 0x10, 0x2f, 0x07, 0xc3, 0xcb, 0x21, 0x18, 0x7c, 0xac, 0xa2, 0xf2,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, GS_DWORDS, ORIGINAL_SHA) {
        return Err("GS8166 world geometry shader differs from the verified program".into());
    }
    NATIVE
        .get_or_init(|| {
            let prefix = &text[..RETAIL_DWORDS];
            let (instructions, decode_error) = isa::decode(prefix);
            if let Some(error) = decode_error {
                return Err(format!(
                    "GS8166 world geometry retail decode failed: {error:?}"
                ));
            }
            if prefix.last() != Some(&0xbf81_0000)
                || prefix[DEBUG_BRANCH] != 0xbf97_029c
                || DEBUG_BRANCH + 1 + 0x29c != RETAIL_DWORDS
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("GS8166 world geometry debugger boundary differs".into());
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
                                "GS8166 world geometry branch escapes its retail instructions"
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
                            "GS8166 world geometry has unexpected retail control flow".into()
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
            ) != (33, 88, 16, 0, 0)
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, NATIVE_DWORDS, NATIVE_SHA)
            {
                return Err("world native geometry differs from verified retail lowering".into());
            }
            Ok(lowered.code)
        })
        .clone()
}
/// Retains the ordered B266 bytes used by the draw. The native proof derives the
/// selected transform rows and checks the mesh, packed streams and 1D atlas.
pub(in super::super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut IndexedOrderedMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<GeometryPlan, String> {
    let code = lower(text)?;
    validate_indexed_geometry(
        code,
        IndexedGeometry::Dither,
        user,
        expected_args,
        published_list,
        read,
        check_mesh,
        select_row,
    )
    .map(|(plan, _)| plan)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IndexedGeometry {
    Dither,
    Decal,
    ExtendedDecal,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_indexed_geometry(
    code: Vec<u32>,
    profile: IndexedGeometry,
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut IndexedOrderedMeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<u32>), String> {
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = expected_args else {
        return Err("indexed world geometry requires one bounded ordered point list".into());
    };
    let extra_uv_streams = match profile {
        IndexedGeometry::Dither => 0,
        IndexedGeometry::Decal => 1,
        IndexedGeometry::ExtendedDecal => 2,
    };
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
    let mesh = memory.descriptor(local, 0x20, 1, RAW, "indexed world mesh")?;
    let transforms = memory.descriptor(local, 0x30, 128, RECORDS, "indexed world transforms")?;

    let frame = address(words(
        memory.input(at(local, 0x60, 8, 8)?, "indexed world frame pointer")?,
    ));
    let origin = memory.input(at(frame, 0xd0, 16, 4)?, "indexed world frame origin")?;
    // The fourth word stores packed integer origin offsets.
    if !finite(&origin[..12])
        || !finite(memory.input(at(frame, 0x160, 128, 4)?, "indexed world frame matrices")?)
    {
        return Err("indexed world frame has nonfinite transform inputs".into());
    }
    let scale = memory.descriptor(local, 0x40, 1, RAW, "indexed world scale controls")?;
    if !finite(memory.input(scale.window(0x44, 8, 4)?, "indexed world scale scalars")?) {
        return Err("indexed world scale has a nonfinite value".into());
    }
    let draw = address(words(
        memory.input(range(draw_root, 8, 8)?, "indexed world draw pointer")?,
    ));
    let (draw_bytes, scale_words) = match profile {
        IndexedGeometry::Dither => (0x34, [6, 8, 9, 10, 11]),
        IndexedGeometry::Decal => (0x64, [18, 20, 21, 22, 23]),
        IndexedGeometry::ExtendedDecal => (0x64, [19, 20, 21, 22, 23]),
    };
    let draw_selectors =
        memory.input(range(draw, draw_bytes, 4)?, "indexed world draw controls")?;
    let [draw_atlas, _, uv_mode] = words(draw_selectors);
    for index in scale_words {
        if !finite(&draw_selectors[index * 4..index * 4 + 4]) {
            return Err("indexed world draw has a nonfinite scale control".into());
        }
    }

    let object = memory.descriptor(local, 0x10, 1, RAW, "indexed world object")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "indexed world entity records")?;
    let [entity] = words(memory.input(object.window(0x14, 4, 4)?, "indexed world entity index")?);
    let entity = select_row(entity, WorldPaletteRow::Entity, entities.count)?;
    let [flags, uv_index] =
        words(memory.input(entities.record(entity, 8)?, "indexed world selected entity")?);
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "indexed world UV coefficients")?;
    let uv_offset = select_row(
        uv_index,
        WorldPaletteRow::Uv { mode_bits: uv_mode },
        uv.count,
    )?;
    if uv_offset != u32::MAX {
        let offset = u64::from(uv_offset);
        if !finite(memory.input(uv.window(offset, 12, 4)?, "indexed world current UV")?)
            || !finite(memory.input(uv.window(offset + 48, 12, 4)?, "indexed world previous UV")?)
        {
            return Err("indexed world selected nonfinite UV coefficients".into());
        }
    }

    let fallback = memory.descriptor(
        scene,
        0x490,
        8,
        RECORDS,
        "indexed world atlas fallback table",
    )?;
    let fallback_row = select_row(flags, WorldPaletteRow::Fallback, fallback.count)?;
    let [fallback_bits] = words(memory.input(
        fallback.record(fallback_row, 4)?,
        "indexed world selected atlas fallback",
    )?);
    let materials = memory.descriptor(scene, 0x560, 1, RAW, "indexed world materials")?;
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "indexed world texture table")?;
    let material_offset = user[11]
        .checked_add(8)
        .ok_or("indexed world material offset wraps in the shader")?;
    let [slot] = words(memory.input(
        materials.window(u64::from(material_offset), 4, 4)?,
        "indexed world atlas T# slot",
    )?);
    let slot = select_row(slot, WorldPaletteRow::Material, textures.count)?;
    let descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "indexed world 1D atlas T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("indexed world requires a verified linear RGBA8 sRGB 1D atlas".into());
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
        return Err("indexed world packed stream exceeds its bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed = memory.capture(
        range(packed_va, packed_bytes, 16)?,
        "indexed world packed stream",
    )?;
    memory.inputs.push(packed);
    let mesh = memory.capture(mesh.extent, "indexed world complete mesh")?;
    let rows = check_mesh(
        &ordered,
        &mesh.bytes,
        &memory.inputs.last().unwrap().bytes,
        image.width(),
        f32::from_bits(selector),
        transforms.count,
        extra_uv_streams,
    )?;
    if rows.is_empty() || rows.len() > points as usize {
        return Err(
            "indexed world native mesh proof returned an invalid transform row count".into(),
        );
    }
    memory.inputs.push(mesh);
    let mut decal_flags = Vec::new();
    for row in rows {
        let transform = memory.input(
            transforms.record(row, 128)?,
            "indexed world selected transform",
        )?;
        // Both matrices occupy the first 96 bytes. The remaining record
        // contains mixed integer controls and packed floating-point fields.
        if !finite(&transform[..96]) {
            return Err("indexed world selected transform contains a nonfinite value".into());
        }
        if extra_uv_streams != 0 {
            // Decal pixels read this original control word from the same checked row.
            decal_flags.push(words::<1>(&transform[0x74..])[0]);
        }
    }

    let format = tile::format(image.format()).ok_or("indexed world atlas format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let source = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "indexed world atlas backing",
    )?;
    let plan = GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: source.guest_va,
            bytes: source.bytes,
        }),
    };
    Ok((plan, decal_flags))
}
