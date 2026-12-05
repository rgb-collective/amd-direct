//! Authenticated PS2D3F layered world material with checked guest V#s and T#s.

use super::super::{PaletteRowSelector, WorldPaletteRow};
use super::{
    FORMATTED, Format, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp,
    WorldMaterialSelector, capture_array, code_digest, describe_texture, material_tables, pointer,
    program_insts, rdna2, require, texture, valid_range, words,
};

const SOURCE_SHA: &str = "a27bdd8f6afe20825a8d5958921f16425240d63b37999bd0b948897e418c36d6";
const NATIVE_SHA: &str = "755dfb5687cfa7f42540d6f8660c335b087a75b71bbc763fbfa9e0145b0702d8";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 13] = [
    (0x128, [0xf080_0f09, 0x0207_0505]),
    (0x21c, [0xf080_0809, 0x00a9_0515]),
    (0x288, [0xf080_0f09, 0x0225_0917]),
    (0x3dc, [0xf080_0f09, 0x020b_0517]),
    (0x5f0, [0xf080_0729, 0x0227_0d0d]),
    (0x6b4, [0xf080_0309, 0x022b_0517]),
    (0x6ec, [0xf080_0309, 0x020b_1317]),
    (0x8ec, [0xf080_0f09, 0x0229_0d15]),
    (0x940, [0xf080_0f09, 0x0209_0915]),
    (0xb58, [0xf080_0729, 0x0227_0505]),
    (0xc58, [0xf080_0309, 0x0225_0515]),
    (0xcac, [0xf080_0309, 0x0205_0515]),
    (0xfb8, [0xf080_0f09, 0x0224_090a]),
];
const FIRST_MATERIAL_FIELDS: [u64; 6] = [0, 8, 0xc, 0x10, 0x14, 0x18];
const SECOND_MATERIAL_FIELDS: [u64; 5] = [0x1c, 0x20, 0x24, 0x28, 0x2c];
const ARRAY_FIELD: u64 = 0xc;

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == 1608 && code_digest(text) == SOURCE_SHA,
        "unsupported PS2D3F identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(ADJUSTED_SAMPLES.map(|(offset, words)| (offset, words, true))),
        "PS2D3F sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // Every adjusted sample uses an immutable S# at slot 0x43 or 0x4b.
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
        ) == (2136, 72, 188, 24, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS2D3F lowering differs from the audited program",
    )?;
    Ok(native.code)
}

fn material_texture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    va: u64,
    field: u64,
) -> Result<PixelTexture, String> {
    let descriptor = words(&reader.take(va, 32)?);
    // The shader samples ordinary 2D views at these sites. Accept layouts
    // already checked by the world texture uploader and retain their T# fields.
    let mut image = [
        ImageRole::MaterialSrgb,
        ImageRole::MaterialNormal,
        ImageRole::MaterialProperties,
        ImageRole::MaterialBc1,
        ImageRole::LegacyMaterialSrgb,
        ImageRole::LegacyMaterialUnorm,
    ]
    .into_iter()
    .find_map(|role| describe_texture(descriptor, va, role).ok())
    .ok_or_else(|| {
        let view = TSharp(descriptor);
        format!(
            "PS2D3F material +{field:#x} has no checked texture layout (format {}, tile {}, {}x{}, mips {}..{}/{})",
            view.format(),
            view.tile_mode(),
            view.width(),
            view.height(),
            view.base_level(),
            view.last_level(),
            view.max_mip(),
        )
    })?;
    (reader.read)(image.guest_base, &mut image.bytes)?;
    image.upload()?;
    Ok(image)
}

fn needs_material_gradient(controls: &[u8]) -> Result<bool, String> {
    let scales = words::<2>(&controls[8..]);
    if scales == [24.0_f32.to_bits(); 2] {
        return Ok(false);
    }
    let [weight, layer, gradient, rotation] = words::<4>(&controls[0x10..]);
    let weight = f32::from_bits(weight);
    require(
        [[6.0_f32, 1.5], [4.5, 4.5], [10.0, 10.0]]
            .into_iter()
            .any(|pair| pair.map(f32::to_bits) == scales)
            && (-1.0..=1.0).contains(&weight)
            && gradient == 1.0_f32.to_bits()
            && [0, 180.0_f32.to_bits()].contains(&rotation),
        "PS2D3F material array controls differ from the checked gradient profile",
    )?;
    // The shader truncates a direct slice or assembles three two-bit fields
    // from the remap table using the same even bit offset for all three words.
    // Every upper field must fit one bit for the 32-layer material array.
    let layer = f32::from_bits(layer);
    let remap_high = words::<1>(&controls[0x48..])[0];
    require(
        (0.0..=31.0).contains(&layer) || (layer == -1.0 && remap_high & 0xaaaa_aaaa == 0),
        "PS2D3F material array layer exceeds the checked 32-layer view",
    )?;
    Ok(true)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe10), (frame, 0x58), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let constants = reader.take(draw, 0x1ec)?;
    let first_gradient = needs_material_gradient(&constants[0x150..])?;
    let second_gradient = needs_material_gradient(&constants[0x1a0..])?;
    let sample_arrays = first_gradient || second_gradient;
    let remap_gate = f32::from_bits(words::<1>(&constants[0xd8..])[0]);
    let variance = f32::from_bits(words::<1>(&constants[0x10c..])[0]);
    require(
        remap_gate.is_finite() && variance.is_finite(),
        "PS2D3F remap or variance controls are nonfinite",
    )?;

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
    let scalar = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4)])?;
    let coefficients = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x44, 8)])?;
    let matrix = reader.pointer(frame + 0x50)?;
    reader.take(matrix + 0xc0, 8)?;

    let entities = reader.buffer(scene + 0x590, 48, 20000, FORMATTED)?;
    let entity = reader.word(scalar.window(0x14, 4)?)?;
    let row = u64::from(select_row(entity, WorldPaletteRow::Entity, 20000)?) * 48;
    let colors = reader.buffer(scene + 0xe0, 32, 14000, FORMATTED)?;
    let packed_color = reader.word(entities.window(row + 0xc, 4)?)?;
    let color_row = select_row(packed_color, WorldPaletteRow::SecondaryTextureRow, 14000)?;
    reader.take(colors.window(u64::from(color_row) * 32, 4)?, 4)?;
    if remap_gate != 0.0 {
        // The per-lane blend can skip this branch. Bound its resources whenever
        // the draw control allows any lane to use them.
        let packed_remap = reader.word(entities.window(row + 0x10, 4)?)?;
        let remap = select_row(packed_remap, WorldPaletteRow::Fallback, 13000)?;
        let remaps = reader.buffer(scene + 0x230, 8, 13000, FORMATTED)?;
        let selected = reader.word(remaps.window(u64::from(remap) * 8, 4)?)?;
        let coefficient = select_row(selected, WorldPaletteRow::ColorCoefficientRow, 256)?;
        if coefficient != u32::MAX {
            let coefficients = reader.buffer(scene + 0x330, 36, 256, FORMATTED)?;
            reader.take(coefficients.window(u64::from(coefficient) * 36, 36)?, 36)?;
        }
    }

    // The array descriptors are scalar-loaded before the sampling gates.
    let gradient_va = scene + 0xdf0;
    let gradient = words(&reader.take(gradient_va, 32)?);
    let tables = material_tables(&mut reader, [global, scene], false)?;
    let first = tables.select(
        &mut reader,
        user[11],
        FIRST_MATERIAL_FIELDS.into_iter(),
        Some(&mut *select_materials),
    )?;
    let second = tables.select(
        &mut reader,
        user[11],
        SECOND_MATERIAL_FIELDS.into_iter(),
        Some(select_materials),
    )?;
    let mut textures = vec![texture(&mut reader, scene + 0x670, ImageRole::LateScene)?];
    let fields = FIRST_MATERIAL_FIELDS
        .into_iter()
        .zip(first)
        .chain(SECOND_MATERIAL_FIELDS.into_iter().zip(second));
    let mut material_array = None;
    for (field, slot) in fields {
        let va = tables.textures.window(u64::from(slot) * 32, 32)?;
        if field == ARRAY_FIELD {
            let descriptor = words(&reader.take(va, 32)?);
            if sample_arrays {
                material_array = Some((descriptor, va));
            }
            continue;
        }
        let image = material_texture(&mut reader, va, field)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == image.descriptor && prior.bytes == image.bytes,
                "PS2D3F aliased texture bindings differ",
            )?;
        } else {
            textures.push(image);
        }
    }
    let Reader { inputs, .. } = reader;
    if let Some((descriptor, va)) = material_array {
        textures.push(capture_array(
            descriptor,
            va,
            ImageRole::MaterialArray,
            &mut read,
        )?);
        textures.push(capture_array(
            gradient,
            gradient_va,
            ImageRole::GradientArray,
            &mut read,
        )?);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
