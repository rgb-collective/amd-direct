//! Checked resource closure for the captured PS92AE and PSC957 profiles.

use super::super::{
    FORMATTED, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, capture_array,
    describe_texture, material_tables, pointer, require, valid_range, words,
};
use super::Program;
use crate::{
    guest_texture::TextureUpload,
    guest_world_mrt::{PaletteRowSelector, WorldMaterialSelector, WorldPaletteRow},
};

const MATERIAL_FIELDS: [u64; 5] = [0, 4, 0xc, 0x14, 0x18];
const MATERIAL_ARRAY_FIELD: u64 = 0x10;
const BC7_UNORM_RECTANGULAR: [u32; 7] =
    [0xcb50_0000, 0x007f_c03f, 0x9056_3fac, 0, 0x0070_0060, 0, 0];
const BC7_UNORM_SQUARE_TAIL: [u32; 7] =
    [0xcb50_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0];
const C957_BC7_UNORM_128_TAIL: [u32; 7] =
    [0xcb50_0000, 0x001f_c01f, 0x9055_1fac, 0, 0x0070_0050, 0, 0];

/// The caller validates the matching GS and the measured one-sample raster state.
pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_program(
        Program::Ps92ae,
        text,
        user,
        read,
        select_materials,
        select_row,
    )
}

/// The caller validates the matching GS and the measured one-sample raster state.
pub(in crate::guest_world_mrt) fn validate_pixel_c957(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_program(
        Program::PsC957,
        text,
        user,
        read,
        select_materials,
        select_row,
    )
}

fn validate_program(
    program: Program,
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = super::lower(text, program)?;
    let (coefficient_offset, matrix_offset) = match program {
        Program::Ps92ae => (0x50, 0x90),
        Program::PsC957 => (0x60, 0xb0),
    };
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x20),
        (scene, 0xe90),
        (frame, matrix_offset + 8),
        (draw_root, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw_root)?;
    let controls = reader.take(draw, 0x15c)?;
    let scales = words::<2>(&controls[0x118..]);
    let array_enabled = scales != [24.0_f32.to_bits(); 2];
    if array_enabled {
        let (array_scales, projection_scales) = match program {
            Program::Ps92ae => ([0.75_f32; 2], [5.0_f32, 10.0_f32]),
            Program::PsC957 => ([1.0_f32; 2], [15.0_f32; 2]),
        };
        let array_mapping = words::<2>(&controls[0x110..]);
        let layer_controls = words::<4>(&controls[0x120..]);
        let remap_words = words::<3>(&controls[0x150..]);
        // A negative layer uses the packed selector, whose zero high word limits
        // the result to layers 0 through 15. The measured explicit layer bypasses
        // the selector and truncates to 7. Both use zero gradient and rotation.
        let remapped_layer = scales == projection_scales.map(f32::to_bits)
            && array_mapping == array_scales.map(f32::to_bits)
            && layer_controls == [(-1.0_f32).to_bits(), (-1.0_f32).to_bits(), 0, 0]
            && remap_words == [0xe4e4_e4e4, 0xffaa_5500, 0];
        let explicit_layer_seven = matches!(program, Program::Ps92ae)
            && scales == [5.0_f32, 20.0_f32].map(f32::to_bits)
            && array_mapping == [1.2_f32; 2].map(f32::to_bits)
            && layer_controls == [(-1.0_f32).to_bits(), 7.0_f32.to_bits(), 0, 0];
        require(
            remapped_layer || explicit_layer_seven,
            "PS92AE material array controls differ from the checked implicit profile",
        )?;
    }
    let remap = f32::from_bits(words::<1>(&controls[0x6c..])[0]);
    let variance = f32::from_bits(words::<1>(&controls[0xe0..])[0]);
    require(
        remap.is_finite() && variance.is_finite(),
        "PS92AE remap or variance control is nonfinite",
    )?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "PS92AE comparison shadow requires a checked depth texture",
    )?;
    state.read(
        &mut reader,
        &[
            (0xac, 0x18),
            (0xe8, 4),
            (0x1d4, 8),
            (0x1f8, 4),
            (0x218, 4),
            (0x224, 4),
        ],
    )?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0x130, 0x18), (0x5f0, 4), (0x6c0, 8)])?;
    if variance > 0.0 {
        lighting.read(&mut reader, &[(0x620, 4)])?;
    }
    let object = reader.buffer(frame, 1, 0x80, RAW)?;
    object.read(&mut reader, &[(0x20, 4)])?;
    let scalar = reader.buffer(frame + 0x20, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0x24, 4)])?;
    let coefficients = reader.buffer(frame + coefficient_offset, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 16)])?;
    let matrix = reader.pointer(frame + matrix_offset)?;
    reader.take(matrix + 0xc0, 16)?;

    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity_index = reader.word(scalar.window(0x14, 4)?)?;
    let entity = u64::from(select_row(entity_index, WorldPaletteRow::Entity, 20_000)?) * 48;
    let fallback_table = reader.buffer(scene + 0xe0, 32, 14_000, FORMATTED)?;
    let fallback_word = reader.word(entities.window(entity + 0xc, 4)?)?;
    let fallback = select_row(fallback_word, WorldPaletteRow::SecondaryTextureRow, 14_000)?;
    fallback_table.read(&mut reader, &[(u64::from(fallback) * 32, 4)])?;
    if remap != 0.0 {
        let remap_table = reader.buffer(scene + 0x230, 8, 13_000, FORMATTED)?;
        let packed = reader.word(entities.window(entity + 0x10, 4)?)?;
        let remap_row = select_row(packed, WorldPaletteRow::Fallback, 13_000)?;
        let coefficient_word = reader.word(remap_table.window(u64::from(remap_row) * 8, 4)?)?;
        let coefficient = select_row(coefficient_word, WorldPaletteRow::ColorCoefficientRow, 256)?;
        if coefficient != u32::MAX {
            let coefficient_table = reader.buffer(scene + 0x330, 36, 256, FORMATTED)?;
            coefficient_table.read(&mut reader, &[(u64::from(coefficient) * 36, 36)])?;
        }
    }

    let tables = material_tables(&mut reader, [global, scene], false)?;
    let slots = tables.select(
        &mut reader,
        user[11],
        MATERIAL_FIELDS
            .into_iter()
            .chain(array_enabled.then_some(MATERIAL_ARRAY_FIELD)),
        Some(select_materials),
    )?;
    let mut textures = Vec::with_capacity(7 + usize::from(array_enabled));
    for (field, slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        let va = tables.textures.window(u64::from(slot) * 32, 32)?;
        let descriptor = words(&reader.take(va, 32)?);
        let texture = match field {
            0 => describe_texture(descriptor, va, ImageRole::MaterialSrgb),
            4 if bc7_view_controls(descriptor) == BC7_UNORM_RECTANGULAR => {
                bc7_texture(descriptor, va, [256, 512], 0x1000)
            }
            4 if bc7_view_controls(descriptor) == BC7_UNORM_SQUARE_TAIL => {
                bc7_texture(descriptor, va, [512; 2], 0x2000)
            }
            4 if matches!(program, Program::PsC957)
                && bc7_view_controls(descriptor) == C957_BC7_UNORM_128_TAIL =>
            {
                bc7_texture(descriptor, va, [128; 2], 0x2000)
            }
            0xc => bc7_srgb_texture(descriptor, va),
            _ => describe_texture(descriptor, va, ImageRole::MaterialBc1),
        }?;
        if !textures
            .iter()
            .any(|prior: &PixelTexture| prior.descriptor_va == va)
        {
            textures.push(texture);
        }
    }
    for (offset, role) in [(0xe70, ImageRole::Shadow), (0x670, ImageRole::LateScene)] {
        let va = scene + offset;
        let descriptor = words(&reader.take(va, 32)?);
        textures.push(describe_texture(descriptor, va, role)?);
    }
    let array = if array_enabled {
        let va = tables
            .textures
            .window(u64::from(slots[MATERIAL_FIELDS.len()]) * 32, 32)?;
        Some((va, words(&reader.take(va, 32)?)))
    } else {
        None
    };
    let Reader { inputs, .. } = reader;
    let array = array
        .map(|(va, descriptor)| capture_array(descriptor, va, ImageRole::MaterialArray, &mut read))
        .transpose()?;
    for texture in &mut textures {
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )
        .map_err(|error| format!("PS92AE image at {:#x}: {error}", texture.descriptor_va))?;
        texture.upload()?;
    }
    textures.extend(array);
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

fn bc7_view_controls(descriptor: [u32; 8]) -> [u32; 7] {
    let [_, base_hi, size, levels, array, perf, aux, metadata] = descriptor;
    [base_hi & !0xff, size & !(1 << 31), levels, array, perf, aux, metadata]
}

fn bc7_srgb_texture(descriptor: [u32; 8], va: u64) -> Result<PixelTexture, String> {
    let (extent, expected_bytes) = match bc7_view_controls(descriptor) {
        [0xcb60_0000, 0x007f_c07f, 0x9057_0fac, 0, 0x0070_0070, 0, 0] => ([512; 2], 0x56000),
        [0xcb60_0000, 0x007f_c07f, 0x9057_1fac, 0, 0x0070_0070, 0, 0] => ([512; 2], 0x16000),
        [0xcb60_0000, 0x007f_c07f, 0x9057_2fac, 0, 0x0070_0070, 0, 0] => ([512; 2], 0x6000),
        [0xcb60_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0] => ([512; 2], 0x2000),
        [0xcb60_0000, 0x00ff_c0ff, 0x9098_0fac, 0, 0x0070_0080, 0, 0] => ([1024; 2], 0x160000),
        [0xcb60_0000, 0x00ff_c0ff, 0x9098_1fac, 0, 0x0070_0080, 0, 0] => ([1024; 2], 0x60000),
        [0xcb60_0000, 0x00ff_c0ff, 0x9098_3fac, 0, 0x0070_0080, 0, 0] => ([1024; 2], 0x10000),
        _ => return Err("PS92AE material +0xc differs from the checked BC7 sRGB mip views".into()),
    };
    bc7_texture(descriptor, va, extent, expected_bytes)
}

fn bc7_texture(
    descriptor: [u32; 8],
    va: u64,
    extent: [u32; 2],
    expected_bytes: u64,
) -> Result<PixelTexture, String> {
    let guest_base = TSharp(descriptor).base_field();
    let bytes = TextureUpload::bc7_capture_bytes(descriptor, guest_base, extent)?;
    require(
        bytes == expected_bytes,
        "PS92AE BC7 visible mip prefix differs",
    )?;
    Ok(PixelTexture {
        descriptor_va: va,
        guest_base,
        descriptor,
        bytes: vec![0; bytes as usize],
    })
}
