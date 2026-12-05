use super::{
    FORMATTED, Format, ImageRole, MATERIAL_ARRAY_FIELD, MATERIAL_FIELDS, PixelPlan, RAW, ReadKind,
    Reader, Sha256, WorldMaterialSelector, capture_array, material_bindings, pointer,
    program_insts, rdna2, require, texture, valid_range, words,
};
use sha2::Digest;

const CODE_SHA: &str = "9aa4c217ae4640d7ddc9cd7204c0bb7c3d1db6e68e22e265c1fd26d2d34423b3";
const NATIVE_SHA: &str = "6e20c9c2aef5935b7c5e1d7617c2ca4e22e3bb6b5b803c66619ed94d6ea3552e";
const FFD6_CODE_SHA: &str = "4bd6267cb188d682165fae75759edb4bb1af97e483e956b72e1413a0464f2532";
const FFD6_NATIVE_SHA: &str = "00150c2d343401a481fabee5cef7610a43e5d47b0dcb749e82fa8c67c8b9dcd2";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0b0, [0xf080_0109, 0x00c3_0606]),
    (0x210, [0xf080_0f09, 0x0165_050e]),
    (0x494, [0xf080_0729, 0x01a5_0808]),
    (0x510, [0xf080_0309, 0x01a5_050e]),
    (0x8b0, [0xf080_0b09, 0x0165_080e]),
    (0x988, [0xf080_0709, 0x0044_0b0e]),
];
const FFD6_ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0b0, [0xf080_0109, 0x00c3_0606]),
    (0x210, [0xf080_0309, 0x00e5_0f11]),
    (0x2d0, [0xf080_0f09, 0x00e5_0511]),
    (0x520, [0xf080_0729, 0x0185_0909]),
    (0x59c, [0xf080_0309, 0x0185_0511]),
    (0xe08, [0xf080_0709, 0x01a2_0411]),
];
const FFD6_MATERIAL_FIELDS: [(u64, ImageRole); 4] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialNormal),
    (0x18, ImageRole::MaterialProperties),
    (0x14, ImageRole::MaterialBc1),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum PixelProfile {
    Standard,
    Ffd6,
}

fn code_digest(text: &[u32]) -> String {
    let mut digest = Sha256::new();
    for word in text {
        digest.update(word.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn lower_pixel(text: &[u32], profile: PixelProfile) -> Result<Vec<u32>, String> {
    let (dwords, digest, samples, native_dwords, native_digest, vgprs) = match profile {
        PixelProfile::Standard => (1152, CODE_SHA, &ADJUSTED_SAMPLES, 1488, NATIVE_SHA, 41),
        PixelProfile::Ffd6 => (
            1168,
            FFD6_CODE_SHA,
            &FFD6_ADJUSTED_SAMPLES,
            1504,
            FFD6_NATIVE_SHA,
            45,
        ),
    };
    require(
        text.len() == dwords && code_digest(text) == digest,
        "unsupported six-target world pixel shader identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(samples.map(|(offset, words)| (offset, words, true))),
        "six-target world PS sample-adjustment instructions differ",
    )?;
    let mut lowerable = text.to_vec();
    // Lowering verifies the inline opaque-white sampler at +0xb0.
    // The remaining samples use the canonical sampler table rows proved
    // during material binding.
    for &(offset, _) in samples.iter().skip(1) {
        lowerable[offset / 4] &= !1;
    }
    let native = rdna2::lower(&lowerable)?;
    rdna2::verify(&lowerable, &native)?;
    require(
        native.code.len() == native_dwords
            && native.vgprs == vgprs
            && native.image_sample_adjustments == 1
            && code_digest(&native.code) == native_digest,
        "native six-target world PS lowering differs from the audited program",
    )?;
    if profile == PixelProfile::Ffd6 {
        require(
            (native.mads, native.branches, native.pc_relocs) == (116, 13, 0)
                && native.islands.is_empty(),
            "native FFD6 world PS control flow differs from the audited program",
        )?;
    }
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(text, user, read, select_materials, PixelProfile::Standard)
}

pub(in crate::guest_world_mrt) fn validate_pixel_ffd6(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(text, user, read, select_materials, PixelProfile::Ffd6)
}

fn validate_pixel_profile(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    profile: PixelProfile,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, profile)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (frame, 0x58), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let (draw_bytes, array_scale, variance_offset, material_fields, array_field) = match profile {
        PixelProfile::Standard => (0x11c, 0xd8, 0xa0, &MATERIAL_FIELDS, MATERIAL_ARRAY_FIELD),
        PixelProfile::Ffd6 => (0x14c, 0x108, 0x80, &FFD6_MATERIAL_FIELDS, 0x10),
    };
    valid_range(draw, draw_bytes, 4)?;
    let constants = reader.take(draw, draw_bytes as usize)?;
    let sample_array = match words::<2>(&constants[array_scale..]) {
        scales if scales == [24.0f32.to_bits(); 2] => false,
        scales if scales == [10.0f32.to_bits(); 2] => {
            // Both shaders choose explicit layer three and skip the separate
            // scene gradient array with these controls.
            require(
                words::<4>(&constants[array_scale + 8..])
                    == [(-1.0f32).to_bits(), 3.0f32.to_bits(), 0, 0],
                "six-target world PS implicit material array controls differ",
            )?;
            true
        }
        _ => {
            return Err(
                "six-target world PS material array scales differ from checked values".into(),
            );
        }
    };
    let variance = f32::from_bits(words::<1>(&constants[variance_offset..])[0]);
    require(
        variance.is_finite(),
        "six-target world PS variance control is nonfinite",
    )?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "six-target world PS comparison shadow branch needs a checked depth texture",
    )?;
    state.read(&mut reader, &[(0xac, 0x18), (0xe8, 4)])?;
    if profile == PixelProfile::Standard {
        state.read(&mut reader, &[(0x134, 4)])?;
    }
    state.read(
        &mut reader,
        &[(0x1d4, 8), (0x1f8, 4), (0x218, 4), (0x224, 4)],
    )?;
    if profile == PixelProfile::Ffd6 {
        let modulation = f32::from_bits(words::<1>(&constants[0x28..])[0]);
        require(
            modulation.is_finite(),
            "FFD6 world PS modulation control is nonfinite",
        )?;
        if modulation != 0.0 {
            state.read(&mut reader, &[(0x3dc, 8)])?;
        }
    }
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0x130, 0x18), (0x5f0, 4), (0x6c0, 8)])?;
    if variance > 0.0 {
        lighting.read(&mut reader, &[(0x620, 4)])?;
    }
    let scalar = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x50)?;
    valid_range(matrix, 0xd0, 4)?;
    reader.take(matrix + 0xc0, 16)?;

    let (texture_table, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        material_fields,
        sample_array.then_some(array_field),
        select_materials,
    )?;
    let mut textures = vec![
        texture(&mut reader, scene + 0xe70, ImageRole::Shadow)?,
        texture(&mut reader, scene + 0x670, ImageRole::LateScene)?,
    ];
    for ((_, role), slot) in material_fields.iter().copied().zip(slots) {
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        let image = texture(&mut reader, va, role)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == image.descriptor && prior.bytes == image.bytes,
                "six-target world PS aliased texture bindings differ",
            )?;
        } else {
            textures.push(image);
        }
    }
    let array = if sample_array {
        let slot = slots[material_fields.len()];
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        Some((words(&reader.take(va, 32)?), va))
    } else {
        None
    };
    let Reader { inputs, .. } = reader;
    if let Some((descriptor, va)) = array {
        textures.push(capture_array(
            descriptor,
            va,
            ImageRole::MaterialArray,
            &mut read,
        )?);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
