//! Authenticated PS4A9B for ordered five-target world draws.

use super::{
    FORMATTED, Format, ImageRole, MATERIAL_FIELDS, PixelPlan, PixelTexture, RAW, ReadKind, Reader,
    WorldMaterialSelector, code_digest, material_bindings, pointer, program_insts, rdna2, require,
    texture, valid_range, words,
};

const SOURCE_SHA: &str = "6e77a57f22a8114ce588b39086cabcdafef2ff39b0dd9d01172e0b05dc8c2074";
const NATIVE_SHA: &str = "bc881c464d15bddad0afa9341c1c863fa94d1d90ec2d62f8a71aa5b0ae5bc062";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0f4, [0xf080_0109, 0x00a6_080a]),
    (0x23c, [0xf080_0f09, 0x0185_050e]),
    (0x4d4, [0xf080_0729, 0x00e5_0808]),
    (0x58c, [0xf080_0309, 0x01a5_050e]),
    (0x974, [0xf080_0309, 0x0185_050e]),
    (0xeb0, [0xf080_0709, 0x0060_020e]),
];

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == 1088 && code_digest(text) == SOURCE_SHA,
        "unsupported PS4A9B identity",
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
            && text[0x218 / 4] == 0x8f43_8c6a,
        "PS4A9B sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // The two QUADMASK results each set up to sixteen guest Adjust bits at
    // word-3 offset 12. Keep the inline border type and the table S# fields.
    // The second replacement's SCC is overwritten at +0x228 before any use.
    source[0xec / 4] = 0x8817_80ff; // s_or_b32 s23, 0x80000000, 0
    source[0x218 / 4] = 0x8f43_8c80; // s_lshl_b32 s67, 0, 12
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
        ) == (1360, 37, 99, 13, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS4A9B lowering differs from the audited program",
    )?;
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (frame, 0x68), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    valid_range(draw, 0x11c, 4)?;
    let [_, _, u, v] = words(&reader.take(draw + 0xd0, 16)?);
    require(
        [u, v] == [24.0_f32.to_bits(); 2],
        "PS4A9B requires the checked disabled material array",
    )?;
    let variance = f32::from_bits(reader.word(draw + 0xa0)?);
    require(variance.is_finite(), "PS4A9B variance control is nonfinite")?;
    for (offset, len) in [
        (0x0c, 12),
        (0x38, 12),
        (0x8c, 4),
        (0xb4, 8),
        (0xc0, 12),
        (0xf0, 12),
        (0x10c, 4),
    ] {
        reader.take(draw + offset, len)?;
    }

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "PS4A9B comparison shadow branch needs a checked depth texture",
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
    let dither = reader.buffer(frame, 1, 0x80, RAW)?;
    dither.read(&mut reader, &[(0x20, 4)])?;
    let scalar = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + 0x40, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x60)?;
    reader.take(matrix + 0xc0, 16)?;

    let (texture_table, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        None,
        select_materials,
    )?;
    let mut descriptors = vec![
        (scene + 0xe70, ImageRole::Shadow),
        (scene + 0x670, ImageRole::LateScene),
    ];
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        descriptors.push((texture_table.window(u64::from(slot) * 32, 32)?, role));
    }
    let mut textures = Vec::<PixelTexture>::with_capacity(descriptors.len());
    for (va, role) in descriptors {
        let texture = texture(&mut reader, va, role)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == texture.descriptor && prior.bytes == texture.bytes,
                "PS4A9B aliased texture bindings differ",
            )?;
        } else {
            textures.push(texture);
        }
    }
    Ok(PixelPlan {
        code,
        inputs: reader.inputs,
        textures,
    })
}
