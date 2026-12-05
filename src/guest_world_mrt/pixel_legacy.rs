//! PS317A inputs for the audited world draw with six interpolants.

use super::{
    ArraySampling, BufferView, FORMATTED, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind,
    Reader, WorldMaterialSelector, capture_array, material_bindings, pointer, require, texture,
    valid_range, words,
};
use crate::isa::{Format, check::program_insts, rdna2};
use sha2::{Digest, Sha256};

const ORIGINAL_SHA: &str = "25d4255238d36deedd9d3175b5123b0720af37f84ab8fb0df6b2542e6897208f";
const NATIVE_SHA: &str = "d0dcc5444c6c233bab500618b3ba5074354fe744133727dec1313508193a18c6";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 7] = [
    (0x0b0, [0xf080_0109, 0x00c3_0606]),
    (0x210, [0xf080_0f09, 0x0165_050f]),
    (0x470, [0xf080_0729, 0x01a5_0909]),
    (0x550, [0xf080_0309, 0x01a5_050f]),
    (0x830, [0xf080_0f09, 0x01a5_0909]),
    (0xac4, [0xf080_0709, 0x0105_0c0f]),
    (0xd7c, [0xf080_0309, 0x0161_050f]),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 5] = [
    (0, ImageRole::LegacyMaterialSrgb),
    (4, ImageRole::MaterialBc1),
    (0xc, ImageRole::LegacyMaterialSrgb),
    (0x14, ImageRole::LegacyMaterialUnorm),
    (0x18, ImageRole::LegacyMaterialUnorm),
];
const MATERIAL_ARRAY_FIELD: u64 = 0x10;

fn digest_matches(code: &[u32], expected: &str) -> bool {
    let mut hash = Sha256::new();
    for word in code {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize()) == expected
}

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == 1304 && digest_matches(text, ORIGINAL_SHA),
        "unsupported PS317A identity",
    )?;
    let (insts, complete) = program_insts(text);
    require(
        complete
            && insts
                .iter()
                .filter(|(_, i)| i.format == Format::Mimg && i.op == 0xa0)
                .map(|(at, i)| (at * 4, i.w))
                .eq(ADJUSTED_SAMPLES),
        "PS317A adjusted sample sites differ",
    )?;
    let mut source = text.to_vec();
    // The inline opaque-white operation is proved by the generic lowerer.
    // The checked resource profile below verifies a zero word 3 at all live
    // table sampler sites, including the implicit array sample at +0x470.
    for (at, _) in ADJUSTED_SAMPLES.into_iter().skip(1) {
        source[at / 4] &= !1;
    }
    let lowered = rdna2::lower(&source)?;
    rdna2::verify(&source, &lowered)?;
    require(
        (
            lowered.code.len(),
            lowered.vgprs,
            lowered.mads,
            lowered.branches,
            lowered.image_sample_adjustments,
            lowered.pc_relocs,
        ) == (1640, 37, 130, 21, 1, 0)
            && lowered.islands.is_empty()
            && digest_matches(&lowered.code, NATIVE_SHA),
        "native PS317A lowering differs from the audited program",
    )?;
    Ok(lowered.code)
}

fn table_word<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    table: &BufferView,
    row: u32,
    stride: u32,
    offset: u64,
) -> Result<u32, String> {
    let field = u64::from(row) * u64::from(stride) + offset;
    reader.word(table.window(field, 4)?)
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
    let local = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (frame, 0x58), (local, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(local)?;
    valid_range(draw, 0x14c, 4)?;
    let [_, _, array_u, array_v] = words(&reader.take(draw + 0x100, 16)?);
    let sampling = match [array_u, array_v] {
        scales if scales == [24.0_f32.to_bits(); 2] => ArraySampling::Disabled,
        scales if scales == [7.5_f32.to_bits(); 2] => ArraySampling::Implicit,
        scales if scales == [3.0_f32.to_bits(), 6.0_f32.to_bits()] => ArraySampling::Gradient,
        _ => return Err("PS317A material array scales differ from the checked profiles".into()),
    };
    let array_field = (sampling != ArraySampling::Disabled).then_some(MATERIAL_ARRAY_FIELD);
    if array_field.is_some() {
        let [weight, layer, gradient, angle] = words(&reader.take(draw + 0x110, 16)?);
        let gradient_controls = match sampling {
            ArraySampling::Gradient => [1.0_f32.to_bits(), 0],
            _ => [0, 90.0_f32.to_bits()],
        };
        require(
            [weight, layer] == [(-1.0_f32).to_bits(); 2] && [gradient, angle] == gradient_controls,
            "PS317A material array controls differ",
        )?;
        require(
            words::<3>(&reader.take(draw + 0x140, 12)?) == [0xe4e4_e4e4, 0xffaa_5500, 0],
            "PS317A material array layer table differs",
        )?;
    }
    for (offset, len) in [
        (0x0c, 0x3c),
        (0x60, 0x14),
        (0xbc, 4),
        (0xd4, 4),
        (0xe8, 0x14),
        (0x120, 0x0c),
        (0x13c, 4),
    ] {
        reader.take(draw + offset, len)?;
    }
    let remap_gate = f32::from_bits(reader.word(draw + 0x44)?);
    let variance = f32::from_bits(reader.word(draw + 0xd4)?);
    require(
        remap_gate.is_finite() && variance.is_finite(),
        "PS317A remap or variance controls are nonfinite",
    )?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "PS317A comparison shadow branch requires a different checked depth view",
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
    let scalar = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4)])?;
    let entity = reader.word(scalar.window(0x14, 4)?)?;
    let coeffs = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    coeffs.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let frame_constant_root = reader.pointer(frame + 0x50)?;
    valid_range(frame_constant_root, 0xd0, 4)?;
    reader.take(frame_constant_root + 0xc0, 16)?;

    let entities = reader.buffer(scene + 0x590, 48, 20000, FORMATTED)?;
    let attribute = table_word(&mut reader, &entities, entity, 48, 0xc)? >> 16;
    let attributes = reader.buffer(scene + 0xe0, 32, 14000, FORMATTED)?;
    table_word(&mut reader, &attributes, attribute, 32, 0)?;
    if remap_gate != 0.0 {
        let selector = table_word(&mut reader, &entities, entity, 48, 0x10)? & 0xffff;
        let remaps = reader.buffer(scene + 0x230, 8, 13000, FORMATTED)?;
        let coefficient = table_word(&mut reader, &remaps, selector, 8, 0)?;
        if (coefficient as i32) >= 0 {
            let coefficients = reader.buffer(scene + 0x330, 36, 256, FORMATTED)?;
            coefficients.read(&mut reader, &[(u64::from(coefficient) * 36, 36)])?;
            reader.take(draw + 0x50, 12)?;
        }
    }
    let (images, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        array_field,
        select_materials,
    )?;
    let mut descriptors = vec![
        (scene + 0xe70, ImageRole::Shadow),
        (scene + 0x670, ImageRole::LateScene),
    ];
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        descriptors.push((images.window(u64::from(slot) * 32, 32)?, role));
    }
    let mut textures = Vec::<PixelTexture>::new();
    for (descriptor_va, role) in descriptors {
        let texture = texture(&mut reader, descriptor_va, role)?;
        if let Some(prior) = textures
            .iter()
            .find(|prior| prior.descriptor_va == descriptor_va)
        {
            require(
                prior.descriptor == texture.descriptor && prior.bytes == texture.bytes,
                "PS317A aliased texture bindings differ",
            )?;
        } else {
            textures.push(texture);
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
