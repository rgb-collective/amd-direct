//! Authenticated PS5C68 lowering for the checked single-sample world raster.

use super::{
    ArraySampling, BufferView, FORMATTED, Format, ImageRole, MATERIAL_ARRAY_FIELD, MATERIAL_FIELDS,
    PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, TextureUpload, WorldMaterialSelector,
    array_sampling, capture_array, code_digest, describe_texture, material_tables, pointer,
    program_insts, rdna2, require, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1160;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 41;
const SOURCE_SHA: &str = "fb151c0975aae6f7dd5daff1f4f223b188476a8df5424447b061ba0021239336";
const NATIVE_SHA: &str = "c6865a33c399de919de75abade8c5e5ab687af3b127e45b84a8349193967f6dd";

pub(in crate::guest_world_mrt) const SAMPLER_SLOTS: [u32; 5] = [0x40, 0x42, 0x43, 0x4b, 0x52];
const SAMPLERS: [[u32; 4]; 5] = [
    [0x92, 0x00ff_f000, 0x0a50_0000, 0],
    [0, 0x00ff_f000, 0x0650_0000, 0],
    [0, 0x00ff_f000, 0x0a50_0000, 0],
    [0x400, 0x00ff_f000, 0x0af0_0000, 0],
    [0x400, 0x00ff_f000, 0x0af0_0000, 0],
];
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 5] = [
    (0x0b4, [0xf080_0f09, 0x0125_050e]),
    (0x2e4, [0xf080_0729, 0x0145_0808]),
    (0x360, [0xf080_0309, 0x0145_050e]),
    (0x8a0, [0xf080_0309, 0x0127_080e]),
    (0xb38, [0xf080_0709, 0x0162_040e]),
];

/// The caller must establish zero ancillary adjustment for the checked raster
/// and bind these same immutable S# rows in the order of `SAMPLER_SLOTS`.
pub(in crate::guest_world_mrt) fn lower_pixel(
    text: &[u32],
    samplers: &[[u32; 4]; 5],
) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PS5C68 identity",
    )?;
    require(
        samplers == &SAMPLERS,
        "PS5C68 S# differs from the verified sampler controls",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(ADJUSTED_SAMPLES.map(|(offset, words)| (offset, words, true))),
        "PS5C68 sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // The five original samples use S#43, S#4b, S#4b, S#43 and S#52.
    // Their zero sampler word three and zero ancillary adjustment permit
    // removing only the retail OPM bit of each instruction.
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
        ) == (1496, NATIVE_VGPRS, 106, 12, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS5C68 lowering differs from the audited program",
    )?;
    Ok(native.code)
}

struct CheckedMaterialBindings {
    code: Vec<u32>,
    textures: BufferView,
    slots: [u32; 6],
    array: ArraySampling,
}

fn checked_material_bindings<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    text: &[u32],
    user: &[u32; 32],
    draw_constants: u64,
    reader: &mut Reader<F>,
    select_materials: &mut WorldMaterialSelector<'_>,
) -> Result<CheckedMaterialBindings, String> {
    valid_range(draw_constants, 0xfc, 4)?;
    let array = array_sampling(reader, draw_constants + 0xb0)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    valid_range(global, 0x20, 8)?;
    valid_range(scene, 0x570, 8)?;
    let tables = material_tables(reader, [global, scene], false)?;
    let sampler_40 = tables
        .sampler_table
        .window(u64::from(SAMPLER_SLOTS[0]) * 16, 16)?;
    let mut samplers = [[0; 4]; 5];
    samplers[0] = words(&reader.take(sampler_40, 16)?);
    for (sampler, row) in samplers[1..]
        .iter_mut()
        .zip(tables.samplers.chunks_exact(16))
    {
        *sampler = words(row);
    }
    let code = lower_pixel(text, &samplers)?;
    let material_fields = MATERIAL_FIELDS
        .into_iter()
        .map(|(field, _)| field)
        .chain((array != ArraySampling::Disabled).then_some(MATERIAL_ARRAY_FIELD));
    let slots = tables.select(reader, user[11], material_fields, Some(select_materials))?;
    Ok(CheckedMaterialBindings {
        code,
        textures: tables.textures,
        slots,
        array,
    })
}

fn describe_scene_views<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    scene: u64,
) -> Result<[PixelTexture; 2], String> {
    valid_range(scene, 0xaf0, 8)?;
    let mut view = |offset, format| {
        let descriptor_va = scene + offset;
        let descriptor = words(&reader.take(descriptor_va, 32)?);
        let image = TSharp(descriptor);
        require(
            image.format() == format,
            "PS5C68 scene image role differs from its checked format",
        )?;
        let bytes = TextureUpload::world_scene_plane_capture_bytes(image)?;
        Ok::<_, String>(PixelTexture {
            descriptor_va,
            guest_base: image.base_field(),
            descriptor,
            bytes: vec![0; bytes as usize],
        })
    };
    Ok([view(0xa90, 169)?, view(0xad0, 1)?])
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
) -> Result<PixelPlan, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PS5C68 identity",
    )?;
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    valid_range(scene, 0xe10, 8)?;
    valid_range(local, 0x58, 8)?;
    valid_range(draw, 8, 8)?;
    let mut reader = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let CheckedMaterialBindings {
        code,
        textures,
        slots,
        array,
    } = checked_material_bindings(text, user, draw, &mut reader, select_materials)?;
    for (offset, bytes) in [
        (0xc, 0x18),
        (0x6c, 8),
        (0x80, 8),
        (0x90, 0x1c),
        (0xc0, 0x3c),
    ] {
        reader.take(draw + offset, bytes)?;
    }
    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(
        &mut reader,
        &[
            (0xe8, 4),
            (0x160, 4),
            (0x180, 32),
            (0x1f8, 4),
            (0x218, 16),
            (0x2fc, 0x64),
        ],
    )?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(
        &mut reader,
        &[(0x130, 0x18), (0x5f0, 4), (0x620, 4), (0x6c0, 8)],
    )?;
    let scalar = reader.buffer(local + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(local + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(local + 0x50)?;
    reader.take(matrix + 0xc0, 8)?;

    let mut sampled = Vec::from(describe_scene_views(&mut reader, scene)?);
    let late = scene + 0x670;
    sampled.push(describe_texture(
        words(&reader.take(late, 32)?),
        late,
        ImageRole::LateScene,
    )?);
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        let va = textures.window(u64::from(slot) * 32, 32)?;
        let view = describe_texture(words(&reader.take(va, 32)?), va, role)?;
        if !sampled.iter().any(|prior| prior.descriptor_va == va) {
            sampled.push(view);
        }
    }
    let mut arrays = Vec::new();
    if array != ArraySampling::Disabled {
        let va = textures.window(u64::from(slots[MATERIAL_FIELDS.len()]) * 32, 32)?;
        arrays.push((words(&reader.take(va, 32)?), va, ImageRole::MaterialArray));
        if array == ArraySampling::Gradient {
            let va = scene + 0xdf0;
            arrays.push((words(&reader.take(va, 32)?), va, ImageRole::GradientArray));
        }
    }
    let Reader { inputs, .. } = reader;
    for texture in &mut sampled {
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )
        .map_err(|error| format!("PS5C68 image at {:#x}: {error}", texture.descriptor_va))?;
        texture.upload()?;
    }
    for (descriptor, va, role) in arrays {
        sampled.push(capture_array(descriptor, va, role, &mut read)?);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures: sampled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn checks_genuine_archived_scene_descriptors() {
        let Ok(scene) = std::env::var("PS5C68_ARCHIVED_SCENE") else {
            return;
        };
        let archive = fs::read(scene).unwrap();
        for (offset, expected_base, expected_bytes) in [
            (0xa90, 0x0806_110c_6000, 0xbd000),
            (0xad0, 0x0806_11db_c000, 0x16000),
        ] {
            let mut descriptor = words::<8>(&archive[offset..offset + 32]);
            let image = TSharp(descriptor);
            assert_eq!(image.base_field(), expected_base);
            let bytes = TextureUpload::world_scene_plane_capture_bytes(image).unwrap();
            assert_eq!(bytes, expected_bytes);
            descriptor[3] ^= 1 << 16;
            assert!(TextureUpload::world_scene_plane_capture_bytes(TSharp(descriptor)).is_err());
        }
    }

    #[test]
    fn exact_5c68_all_seven_captures_and_guards() {
        let Ok(captures) = std::env::var("PS5C68_REJECTED") else {
            return;
        };
        let sampler_path = std::env::var("PS5C68_SAMPLERS").unwrap();
        let sampler_bytes = fs::read(sampler_path).unwrap();
        assert_eq!(sampler_bytes.len(), SAMPLER_SLOTS.len() * 16);
        let samplers = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                u32::from_le_bytes(
                    sampler_bytes[i * 16 + j * 4..i * 16 + (j + 1) * 4]
                        .try_into()
                        .unwrap(),
                )
            })
        });
        let mut validated = 0;
        for f in fs::read_dir(captures).unwrap() {
            let shader = f.unwrap().path().join("PS_5c683d906c7e3cc2.bin");
            let Ok(original) = fs::read(shader) else {
                continue;
            };
            let mut code: Vec<_> = original
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            assert_eq!(lower_pixel(&code, &samplers).unwrap().len(), 1496);
            for row in 0..SAMPLER_SLOTS.len() {
                let mut altered = samplers;
                altered[row][3] = 1;
                assert!(lower_pixel(&code, &altered).is_err());
            }
            code[0xb4 / 4] ^= 1;
            assert!(lower_pixel(&code, &samplers).is_err());
            validated += 1;
        }
        assert_eq!(validated, 7);
    }
}
