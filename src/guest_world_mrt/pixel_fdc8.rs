//! Resource checks for the FDC8 fixed-scale material path.

use super::{
    FORMATTED, Format, ImageRole, PixelPlan, RAW, ReadKind, Reader, WorldMaterialSelector,
    code_digest, material_bindings, pointer, program_insts, rdna2, require, texture, valid_range,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1096;
const SOURCE_SHA: &str = "9bdee22386ab1235c07311202580f97799444b2a42dd38de63fb0f1a34260dff";
const NATIVE_SHA: &str = "9ebc3ca5d8133f74aaa47c7dcecd684e700fd96f02077dd9ee1365c26339c105";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 7] = [
    (0x0f4, [0xf080_0109, 0x00a6_080a]),
    (0x23c, [0xf080_0f09, 0x01a5_050e]),
    (0x26c, [0xf080_0109, 0x0167_110e]),
    (0x504, [0xf080_0729, 0x00e5_0808]),
    (0x5e4, [0xf080_0309, 0x01c5_050e]),
    (0x9a8, [0xf080_0309, 0x01a5_050e]),
    (0xe90, [0xf080_0709, 0x0162_020e]),
];
const SAMPLER_WORD3_OR: [(usize, u32, u32); 5] = [
    (0x0ec, 0x8817_6aff, 0x8817_80ff),
    (0x22c, 0x8837_0837, 0x8837_8037),
    (0x25c, 0x882f_082f, 0x882f_802f),
    (0x4f0, 0x881f_083b, 0x881f_803b),
    (0x574, 0x883b_083b, 0x883b_803b),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 5] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialBc1),
    (0x10, ImageRole::MaterialProperties),
    (0x14, ImageRole::MaterialNormal),
    (0x18, ImageRole::Fdc8MaterialBc1),
];

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported FDC8 shader identity",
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
        "FDC8 sampler adjustment sites differ",
    )?;
    let mut normalized = text.to_vec();
    for (pc, _) in ADJUSTED_SAMPLES {
        normalized[pc / 4] &= !1;
    }
    // The quad mask occupies reserved sampler bits. Keep the fourth word from
    // the native sampler, which the material proof authenticates before drawing.
    for (pc, _, replacement) in SAMPLER_WORD3_OR {
        normalized[pc / 4] = replacement;
    }
    let native = rdna2::lower(&normalized)?;
    rdna2::verify(&normalized, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.image_sample_adjustments,
            native.pc_relocs,
        ) == (1368, 39, 99, 13, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native FDC8 differs from the audited program",
    )?;
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut WorldMaterialSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (local, 0x98), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let parameters = reader.pointer(draw)?;
    let controls = reader.take(parameters + 0x24, 0xe8)?;
    let control = |offset: usize| super::words::<1>(&controls[offset - 0x24..])[0];
    require(
        control(0xc8) == 24f32.to_bits() && control(0xcc) == 24f32.to_bits(),
        "FDC8 requires the measured inactive material array",
    )?;
    let variance = f32::from_bits(control(0x8c));
    require(variance.is_finite(), "FDC8 variance control is nonfinite")?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "FDC8 requires its sampled shadow path",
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
    let object = reader.buffer(local, 1, 0x80, RAW)?;
    object.read(&mut reader, &[(0x20, 4)])?;
    let entity = reader.buffer(local + 0x20, 1, 0x44, RAW)?;
    entity.read(&mut reader, &[(0, 4), (0x14, 4)])?;
    let model = reader.buffer(local + 0x50, 1, 0x120, RAW)?;
    model.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(local + 0x90)?;
    reader.take(matrix + 0xc0, 16)?;

    let (images, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        None,
        Some(select_materials),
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
                "FDC8 aliased sampled textures differ",
            )?;
        } else {
            textures.push(sampled);
        }
    }
    Ok(PixelPlan {
        code,
        inputs: reader.inputs,
        textures,
    })
}
