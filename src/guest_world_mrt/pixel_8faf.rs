//! Authenticates the PS8FAF standalone world pixel program and its resource reads.

use super::super::{PaletteRowSelector, WorldPaletteRow};
use super::{
    FORMATTED, Format, ImageRole, PixelPlan, RAW, ReadKind, Reader, WorldMaterialSelector,
    capture_array, code_digest, material_tables, pointer, program_insts, rdna2, require, texture,
    valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1648;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 70;
const SOURCE_SHA: &str = "9a6ecc3f7768a655ec980ad3ca929803d24768a6be644184f272d6a7272fbcd7";
const NATIVE_SHA: &str = "6c09693577a9b6b588f83ba4bf8e28d62934910747f3db25fb5ea08c9b5849bc";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 13] = [
    (0x140, [0xf080_0f09, 0x0225_0505]),
    (0x270, [0xf080_0809, 0x00e5_0516]),
    (0x2dc, [0xf080_0f09, 0x0247_0618]),
    (0x438, [0xf080_0f09, 0x022b_0a18]),
    (0x64c, [0xf080_0729, 0x0249_0e0e]),
    (0x708, [0xf080_0309, 0x024b_0a18]),
    (0x740, [0xf080_0309, 0x022b_1218]),
    (0x944, [0xf080_0f09, 0x0245_0516]),
    (0x998, [0xf080_0f09, 0x0225_0816]),
    (0xbb0, [0xf080_0729, 0x0249_0c0c]),
    (0xcb0, [0xf080_0309, 0x0245_0816]),
    (0xcec, [0xf080_0309, 0x0225_0816]),
    (0xfb0, [0xf080_0f09, 0x0244_0514]),
];
const FIRST_MATERIAL_FIELDS: [(u64, ImageRole); 6] = [
    (0, ImageRole::LegacyMaterialSrgb),
    (8, ImageRole::LegacyMaterialUnorm),
    (0xc, ImageRole::MaterialArray),
    (0x10, ImageRole::LegacyMaterialSrgb),
    (0x14, ImageRole::LegacyMaterialUnorm),
    (0x18, ImageRole::LegacyMaterialUnorm),
];
const SECOND_MATERIAL_FIELDS: [(u64, ImageRole); 5] = [
    (0x1c, ImageRole::LegacyMaterialUnorm),
    (0x20, ImageRole::LegacyMaterialSrgb),
    (0x24, ImageRole::LegacyMaterialUnorm),
    (0x28, ImageRole::LegacyMaterialUnorm),
    (0x2c, ImageRole::LegacyMaterialUnorm),
];

#[derive(Clone, Copy)]
enum Variant {
    Ps8faf,
    PsCb5a,
}

fn lower_pixel(text: &[u32], variant: Variant) -> Result<Vec<u32>, String> {
    let (source_sha, native_sha) = match variant {
        Variant::Ps8faf => (SOURCE_SHA, NATIVE_SHA),
        Variant::PsCb5a => (
            "eb02ae811fcde0aae2044a0efc82431a67240a97de1b81bb9578f3dbf5d21f9d",
            "40b208ee41a4753cc7d200f5b5c51483c0b12dc1e9522b3eba79183dff276c95",
        ),
    };
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == source_sha,
        "unsupported PS8FAF/PSCB5A identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(ADJUSTED_SAMPLES.map(|(offset, words)| (offset, words, true))),
        "PS8FAF sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // The verified single-sample WQM raster supplies zero ancillary adjustment.
    // GPU validation of the immutable S# rows supplies zero sampler word three.
    for (offset, _) in ADJUSTED_SAMPLES {
        source[offset / 4] &= !1;
    }
    let native = rdna2::lower(&source)?;
    rdna2::verify(&source, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.image_sample_adjustments,
            native.pc_relocs,
        ) == (2176, NATIVE_VGPRS, 192, 27, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == native_sha,
        "native PS8FAF/PSCB5A lowering differs from the audited program",
    )?;
    Ok(native.code)
}

/// The caller must validate the authenticated single-sample WQM raster before issuing this PS.
pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_pixel_variant(
        text,
        user,
        read,
        select_materials,
        select_row,
        Variant::Ps8faf,
    )
}

pub(in crate::guest_world_mrt) fn validate_pixel_cb5a(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_pixel_variant(
        text,
        user,
        read,
        select_materials,
        select_row,
        Variant::PsCb5a,
    )
}

fn validate_pixel_variant(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
    variant: Variant,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, variant)?;
    let (coefficient_offset, matrix_offset, u_scale) = match variant {
        Variant::Ps8faf => (0x60, 0xa0, 6.0_f32),
        Variant::PsCb5a => (0x50, 0x80, 12.0_f32),
    };
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe10), (frame, 0xa8), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let controls = reader.take(draw, 0x1fc)?;
    let word = |offset| words::<1>(&controls[offset..])[0];
    let use_coefficients = matches!(variant, Variant::PsCb5a);
    require(
        word(0xe4)
            == if use_coefficients {
                1.0_f32.to_bits()
            } else {
                0
            },
        "PS8FAF/PSCB5A secondary entity control differs from the checked profile",
    )?;
    // The measured implicit samples use their packed layer selections. The
    // third selector word is zero, so the packed indices stay within layers 0..15.
    for base in [0x160, 0x1b0] {
        require(
            words::<2>(&controls[base + 8..]) == [u_scale.to_bits(), 12.0_f32.to_bits()]
                && word(base + 0x14) == (-1.0_f32).to_bits()
                && words::<2>(&controls[base + 0x18..]) == [0; 2]
                && words::<3>(&controls[base + 0x40..]) == [0xe4e4_e4e4, 0xffaa_5500, 0],
            "PS8FAF material array controls differ from the checked implicit profile",
        )?;
    }
    let variance = f32::from_bits(word(0x118));
    require(variance.is_finite(), "PS8FAF variance control is nonfinite")?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(
        &mut reader,
        &[(0xe8, 4), (0x160, 4), (0x1f8, 4), (0x218, 4), (0x224, 4)],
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
    coefficients.read(&mut reader, &[(0x44, 8)])?;
    let matrix = reader.pointer(frame + matrix_offset)?;
    reader.take(matrix + 0xc0, 8)?;

    let entities = reader.buffer(scene + 0x590, 48, 20000, FORMATTED)?;
    let entity = reader.word(scalar.window(0x14, 4)?)?;
    let row = select_row(entity, WorldPaletteRow::Entity, 20000)?;
    let color = reader.word(entities.window(u64::from(row) * 48 + 0xc, 4)?)?;
    let fallbacks = reader.buffer(scene + 0xe0, 32, 14000, FORMATTED)?;
    let fallback = select_row(color, WorldPaletteRow::SecondaryTextureRow, 14000)?;
    reader.take(fallbacks.window(u64::from(fallback) * 32, 4)?, 4)?;
    if use_coefficients {
        let packed_remap = reader.word(entities.window(u64::from(row) * 48 + 0x10, 4)?)?;
        let remap = select_row(packed_remap, WorldPaletteRow::Fallback, 13000)?;
        let remaps = reader.buffer(scene + 0x230, 8, 13000, FORMATTED)?;
        let selected = reader.word(remaps.window(u64::from(remap) * 8, 4)?)?;
        let coefficient = select_row(selected, WorldPaletteRow::ColorCoefficientRow, 256)?;
        if coefficient != u32::MAX {
            let coefficients = reader.buffer(scene + 0x330, 36, 256, FORMATTED)?;
            reader.take(coefficients.window(u64::from(coefficient) * 36, 36)?, 36)?;
        }
    }

    let tables = material_tables(&mut reader, [global, scene], false)?;
    let first = tables.select(
        &mut reader,
        user[11],
        FIRST_MATERIAL_FIELDS.into_iter().map(|(field, _)| field),
        Some(&mut *select_materials),
    )?;
    let second = tables.select(
        &mut reader,
        user[11],
        SECOND_MATERIAL_FIELDS.into_iter().map(|(field, _)| field),
        Some(select_materials),
    )?;
    let gradient_va = scene + 0xdf0;
    let gradient = words(&reader.take(gradient_va, 32)?);
    let material_array_va = tables.textures.window(u64::from(first[2]) * 32, 32)?;
    let material_array = words(&reader.take(material_array_va, 32)?);
    let mut textures = vec![texture(&mut reader, scene + 0x670, ImageRole::LateScene)?];
    let fields = FIRST_MATERIAL_FIELDS
        .into_iter()
        .zip(first)
        .chain(SECOND_MATERIAL_FIELDS.into_iter().zip(second));
    for ((field, role), slot) in fields {
        if field == 0xc {
            continue;
        }
        let va = tables.textures.window(u64::from(slot) * 32, 32)?;
        let image = texture(&mut reader, va, role)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == image.descriptor && prior.bytes == image.bytes,
                "PS8FAF aliased texture bindings differ",
            )?;
        } else {
            textures.push(image);
        }
    }
    let Reader { inputs, .. } = reader;
    textures.push(capture_array(
        material_array,
        material_array_va,
        ImageRole::MaterialArray,
        &mut read,
    )?);
    textures.push(capture_array(
        gradient,
        gradient_va,
        ImageRole::GradientArray,
        &mut read,
    )?);
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
