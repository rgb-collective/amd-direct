//! Original PSD450 sampled inputs for the ordered ACE indexed world draw.

use super::{
    FORMATTED, Format, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader,
    WorldMaterialSelector, code_digest, describe_texture, material_bindings, pointer,
    program_insts, rdna2, require, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 852;
const SOURCE_SHA: &str = "3a19a133763a33db7ed36abe8796bd6dec8c4ffe60b8ac2ec278d49f3d438a11";
const NATIVE_SHA: &str = "c9741bf509072cc08f6ed34d3b37ed93e483d8f2012e3b9d3dac47ba4d3ea3d5";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 5] = [
    (0x0f4, [0xf080_0109, 0x00a9_080a]),
    (0x264, [0xf080_0309, 0x0125_0705]),
    (0x330, [0xf080_0c09, 0x018f_0905]),
    (0x6b0, [0xf080_0309, 0x0185_0705]),
    (0xa20, [0xf080_0709, 0x00c2_1f05]),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 4] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialProperties),
    (0xc, ImageRole::MaterialBc1),
    (0x10, ImageRole::MaterialNormal),
];

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PSD450 identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(ADJUSTED_SAMPLES)
            && text[0xec / 4..0xf4 / 4] == [0x8817_6aff, 0x8000_0000]
            && text[0x21c / 4] == 0x8f08_8c6a,
        "PSD450 adjusted sample or mask producer differs",
    )?;
    let mut source = text.to_vec();
    // Retain the inline opaque-white sampler. The other QUADMASK addend feeds
    // only the three ORs into table sampler word 3. The GPU material check
    // proves those original word-3 values are zero before the plan can run.
    // The +0xec OR still sets SCC. The +0x21c shift's SCC is overwritten at +0x238.
    source[0xec / 4] = 0x8817_80ff;
    source[0x21c / 4] = 0x8f08_8c80;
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
        ) == (1124, 37, 79, 8, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "PSD450 native lowering differs from the audited program",
    )?;
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut WorldMaterialSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x20),
        (scene, 0xeb0),
        (frame, 0x98),
        (draw_root, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw_root)?;
    reader.take(draw + 0x28, 0xbc - 0x28)?;

    let dither = reader.buffer(frame, 1, 0x80, RAW)?;
    dither.read(&mut reader, &[(0x20, 4)])?;
    let controls = reader.buffer(frame + 0x20, 1, 0x44, RAW)?;
    controls.read(&mut reader, &[(0, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + 0x50, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x90)?;
    reader.take(matrix + 0xc0, 16)?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(&mut reader, &[(0x94, 0x228 - 0x94)])?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(
        &mut reader,
        &[(0x130, 24), (0x5f0, 4), (0x620, 4), (0x6c0, 8)],
    )?;

    let (table, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        None,
        Some(select),
    )?;
    let mut addresses = vec![
        (scene + 0xe70, ImageRole::Shadow),
        (scene + 0xe90, ImageRole::Shadow),
        (scene + 0x670, ImageRole::LateScene),
    ];
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        addresses.push((table.window(u64::from(slot) * 32, 32)?, role));
    }
    let mut descriptors = Vec::with_capacity(addresses.len());
    for (va, role) in addresses {
        descriptors.push((va, role, words(&reader.take(va, 32)?)));
    }
    let Reader { inputs, .. } = reader;
    let mut textures: Vec<PixelTexture> = Vec::with_capacity(descriptors.len());
    for (va, role, descriptor) in descriptors {
        let mut texture = describe_texture(descriptor, va, role)?;
        if textures.iter().any(|prior| prior.descriptor_va == va) {
            continue;
        }
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )?;
        texture.upload()?;
        textures.push(texture);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
