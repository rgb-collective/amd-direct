//! Instruction lowering and resource checks for the ABC5 and 0F54 pixel shaders.

use super::{
    ArraySampling, FORMATTED, Format, ImageRole, MATERIAL_ARRAY_FIELD, PixelPlan, RAW, ReadKind,
    Reader, WorldMaterialSelector, array_sampling, capture_array, code_digest, material_bindings,
    pointer, program_insts, rdna2, require, texture, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1104;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 37;
const SOURCE_SHA: &str = "b48d07b118c50710e3d87e99f78f749343061aa74a7776698b348db2be4e7e94";
const NATIVE_SHA: &str = "d9473b54d8b0e533d0097ed4034d22df667c46233c79733bf3c4c810935a1d17";
const SOURCE_0F54_SHA: &str = "64987cadee7bf2a0a9b68bd7d590f134030f90065ee4fd1282ed87f22cb2f410";
const NATIVE_0F54_SHA: &str = "6ac5b13d01b3c77d992ac5c9674a69137edcb917129ed18382440334e9fd53a8";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0f4, [0xf080_0109, 0x00a6_080a]),
    (0x23c, [0xf080_0f09, 0x0185_050e]),
    (0x4d4, [0xf080_0729, 0x00e5_0808]),
    (0x5ac, [0xf080_0309, 0x01a5_050e]),
    (0x974, [0xf080_0309, 0x0185_050e]),
    (0xe98, [0xf080_0709, 0x0060_020e]),
];
const SAMPLER_WORD3_OR: [(usize, u32, u32); 5] = [
    (0x0ec, 0x8817_6aff, 0x8817_80ff),
    (0x22c, 0x8833_4333, 0x8833_8033),
    (0x4c0, 0x881f_4337, 0x881f_8037),
    (0x544, 0x8837_4337, 0x8837_8037),
    (0xc24, 0x880f_430f, 0x880f_800f),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 4] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialNormal),
    (0x10, ImageRole::MaterialProperties),
    (0x14, ImageRole::MaterialBc1),
];

#[derive(Clone, Copy)]
enum PixelVariant {
    Abc5,
    Ps0f54,
}

/// The draw planner must authenticate the four global S# records and all active resource
/// accesses before submitting the result. The adjusted sites use an inline opaque-white
/// sampler or the fourth word from global rows 0x43, 0x4b and 0x52. Unadjusted samples
/// also use row 0x42 and the inline compare sampler.
fn lower_pixel(text: &[u32], variant: PixelVariant) -> Result<Vec<u32>, String> {
    let (source_sha, native_sha) = match variant {
        PixelVariant::Abc5 => (SOURCE_SHA, NATIVE_SHA),
        PixelVariant::Ps0f54 => (SOURCE_0F54_SHA, NATIVE_0F54_SHA),
    };
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == source_sha,
        "unsupported dither pixel shader identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(ADJUSTED_SAMPLES)
            && SAMPLER_WORD3_OR
                .iter()
                .all(|&(pc, expected, _)| text[pc / 4] == expected),
        "ABC5 sample or sampler adjustment sites differ",
    )?;
    let mut lowerable = text.to_vec();
    for (pc, _) in ADJUSTED_SAMPLES {
        lowerable[pc / 4] &= !1;
    }
    // The console quad mask occupies only reserved sampler bits 12..27. The other
    // source of each OR is the complete native fourth word. The SCC results are dead.
    for (pc, _, native_word) in SAMPLER_WORD3_OR {
        lowerable[pc / 4] = native_word;
    }
    let native = rdna2::lower(&lowerable)?;
    rdna2::verify(&lowerable, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.image_sample_adjustments,
            native.pc_relocs,
        ) == (1440, NATIVE_VGPRS, 107, 13, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == native_sha,
        "native ABC5 lowering differs from the audited program",
    )?;
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_variant(text, user, read, select_materials, PixelVariant::Abc5)
}

pub(in crate::guest_world_mrt) fn validate_0f54(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_variant(text, user, read, select_materials, PixelVariant::Ps0f54)
}

fn validate_pixel_variant(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    variant: PixelVariant,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, variant)?;
    let (coefficient_offset, matrix_offset) = match variant {
        PixelVariant::Abc5 => (0x50, 0x90),
        PixelVariant::Ps0f54 => (0x60, 0xb0),
    };
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x20),
        (scene, 0xe90),
        (frame, matrix_offset + 8),
        (draw, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    valid_range(draw, 0x110, 4)?;
    let controls = reader.take(draw, 0x110)?;
    let sampling = array_sampling(&mut reader, draw + 0xd0)?;
    let variance = f32::from_bits(words::<1>(&controls[0x9c..])[0]);
    require(variance.is_finite(), "ABC5 variance control is nonfinite")?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "ABC5 comparison shadow requires a checked depth texture",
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
    scalar.read(&mut reader, &[(0, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + coefficient_offset, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + matrix_offset)?;
    reader.take(matrix + 0xc0, 16)?;

    let array_field = (sampling != ArraySampling::Disabled).then_some(MATERIAL_ARRAY_FIELD);
    let (images, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        array_field,
        select_materials,
    )?;
    let mut textures = vec![
        texture(&mut reader, scene + 0xe70, ImageRole::Shadow)?,
        texture(&mut reader, scene + 0x670, ImageRole::LateScene)?,
    ];
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        let va = images.window(u64::from(slot) * 32, 32)?;
        let sampled = texture(&mut reader, va, role)?;
        if let Some(previous) = textures
            .iter()
            .find(|previous| previous.descriptor_va == va)
        {
            require(
                previous.descriptor == sampled.descriptor && previous.bytes == sampled.bytes,
                "ABC5 aliased sampled textures differ",
            )?;
        } else {
            textures.push(sampled);
        }
    }
    let mut arrays = Vec::new();
    if array_field.is_some() {
        let slot = slots[MATERIAL_FIELDS.len()];
        let va = images.window(u64::from(slot) * 32, 32)?;
        arrays.push((words(&reader.take(va, 32)?), va, ImageRole::MaterialArray));
        if sampling == ArraySampling::Gradient {
            let va = scene + 0xdf0;
            arrays.push((words(&reader.take(va, 32)?), va, ImageRole::GradientArray));
        }
    }
    let Reader { inputs, .. } = reader;
    for (descriptor, va, role) in arrays {
        textures.push(capture_array(descriptor, va, role, &mut read)?);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
