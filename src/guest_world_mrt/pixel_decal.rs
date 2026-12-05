//! Authenticated pixel programs for six-target instanced world decal draws.

use super::super::{PaletteRowSelector, WorldPaletteRow};
use super::{
    FORMATTED, Format, ImageRole, PixelPlan, RAW, ReadKind, Reader, WorldMaterialSelector,
    code_digest, material_bindings, pointer, program_insts, rdna2, require, texture, valid_range,
    words,
};

const PS129B_SOURCE_SHA: &str = "f4283091ba912a2c1f3afa898f50f28e6c49b1b42f0180e23aff1f17f96febc6";
const PS129B_NATIVE_SHA: &str = "1487cef2f30686ccb0b02e2cd626985096f62cce0bb34144bc4fdf5ce0c9cc05";
const D851_SOURCE_SHA: &str = "8c7223ae621aa06faf9d8593148f3208d046037a6d906c8c9656076d2fb537df";
const D851_NATIVE_SHA: &str = "ab689bc74f3e014625a7539497d27b9535bff18688cd20f60db4db24bc4bb917";
type Sample = (usize, [u32; 2], &'static [u32]);
const PS129B_ADJUSTED_SAMPLES: [Sample; 7] = [
    (0x164, [0xf080_0109, 0x0105_0608], &[]),
    (0x5a0, [0xf080_0709, 0x0205_0506], &[]),
    (0x6f4, [0xf080_0f09, 0x0225_050e], &[]),
    (0xa30, [0xf080_0729, 0x01e5_0808], &[]),
    (0xab4, [0xf080_0309, 0x01e5_050e], &[]),
    (0xb24, [0xf080_0709, 0x0212_080e], &[]),
    (0xcfc, [0xf080_0b09, 0x0224_0b0e], &[]),
];
const D851_ADJUSTED_SAMPLES: [Sample; 7] = [
    (0x0b0, [0xf080_0109, 0x00c3_0605], &[]),
    (0xbf4, [0xf080_070b, 0x0229_0506], &[0xf]),
    (0xd0c, [0xf080_0f09, 0x01e5_050e], &[]),
    (0xf94, [0xf080_0729, 0x0125_0808], &[]),
    (0x100c, [0xf080_0309, 0x0125_050e], &[]),
    (0x1088, [0xf080_0709, 0x0234_080e], &[]),
    (0x1330, [0xf080_0309, 0x01e4_040e], &[]),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 5] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialNormal),
    (0x10, ImageRole::MaterialProperties),
    (0x14, ImageRole::MaterialBc1),
    (0x18, ImageRole::MaterialSrgb),
];
const FALLBACK_RECORDS: u32 = 384;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Ps129b,
    D851,
}

fn lower_pixel(text: &[u32], profile: Profile) -> Result<Vec<u32>, String> {
    let (source_len, source_sha, samples, native_sha, stats) = match profile {
        Profile::Ps129b => (
            1652,
            PS129B_SOURCE_SHA,
            &PS129B_ADJUSTED_SAMPLES,
            PS129B_NATIVE_SHA,
            (2052, 56, 142, 26),
        ),
        Profile::D851 => (
            1716,
            D851_SOURCE_SHA,
            &D851_ADJUSTED_SAMPLES,
            D851_NATIVE_SHA,
            (2116, 53, 139, 38),
        ),
    };
    require(
        text.len() == source_len && code_digest(text) == source_sha,
        "unsupported world decal PS identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.as_slice()))
                .eq(samples.iter().copied()),
        "world decal PS sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // The first site uses an inline opaque-white shadow sampler. The remaining
    // sites use the four immutable S# rows checked by material_bindings.
    for &(offset, _, _) in samples {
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
        ) == stats
            && native.image_sample_adjustments == 0
            && native.pc_relocs == 0
            && native.islands.is_empty()
            && code_digest(&native.code) == native_sha,
        "native world decal PS lowering differs from the audited program",
    )?;
    Ok(native.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    transform_flags: &[u32],
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(
        text,
        user,
        read,
        select_materials,
        transform_flags,
        select_row,
        Profile::Ps129b,
    )
}

pub(in crate::guest_world_mrt) fn validate_pixel_d851(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    transform_flags: &[u32],
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(
        text,
        user,
        read,
        select_materials,
        transform_flags,
        select_row,
        Profile::D851,
    )
}

fn validate_pixel_profile(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    transform_flags: &[u32],
    select_row: &mut PaletteRowSelector<'_>,
    profile: Profile,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, profile)?;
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
    let (draw_bytes, array_scale, light_offset, variance_offset) = match profile {
        Profile::Ps129b => (0x15c, 0x118, 0x1c, 0xe0),
        Profile::D851 => (0x16c, 0x128, 0x20, 0xe8),
    };
    let constants = reader.take(draw, draw_bytes)?;
    require(
        words::<2>(&constants[array_scale..]) == [24.0_f32.to_bits(); 2],
        "world decal PS requires the checked disabled material array",
    )?;
    let light_bias = f32::from_bits(words::<1>(&constants[light_offset..])[0]);
    let variance = f32::from_bits(words::<1>(&constants[variance_offset..])[0]);
    require(
        light_bias.is_finite() && variance.is_finite(),
        "world decal PS lighting or variance control is nonfinite",
    )?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "world decal PS comparison shadow branch needs a checked depth texture",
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
            (0x22c, 4),
        ],
    )?;
    if profile == Profile::D851 {
        // The parallax loop samples the same checked material normal map.
        state.read(&mut reader, &[(0x3c4, 4)])?;
    }
    let modes = reader.buffer(scene + 0x290, 16, 1, FORMATTED)?;
    modes.read(&mut reader, &[(4, 4)])?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0x130, 0x18), (0x5f0, 4)])?;
    if variance > 0.0 {
        lighting.read(&mut reader, &[(0x620, 4)])?;
    }
    if light_bias >= 0.0 || light_bias.is_subnormal() {
        lighting.read(&mut reader, &[(0x628, 4)])?;
    }
    let scalar = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    scalar.read(&mut reader, &[(0, 4), (0xc, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + 0x40, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x60)?;
    reader.take(matrix + 0xc0, 16)?;

    // The GS forwards the GPU-proven transform index as a flat parameter.
    // The palette proof rejects textured decal rows before collecting the
    // corresponding untextured fallback colors.
    require(
        !transform_flags.is_empty(),
        "world decal PS has no proven transform rows",
    )?;
    let mut fallback_rows = Vec::new();
    for &flags in transform_flags {
        let row = select_row(flags, WorldPaletteRow::DecalFallback, FALLBACK_RECORDS)?;
        if row != u32::MAX {
            fallback_rows.push(row);
        }
    }
    if !fallback_rows.is_empty() {
        let fallback = reader.buffer(scene + 0x410, 16, FALLBACK_RECORDS, FORMATTED)?;
        for row in fallback_rows {
            reader.take(fallback.window(u64::from(row) * 16, 16)?, 16)?;
        }
    }

    let (texture_table, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        None,
        select_materials,
    )?;
    let mut textures = vec![
        texture(&mut reader, scene + 0xe70, ImageRole::Shadow)?,
        texture(&mut reader, scene + 0x670, ImageRole::LateScene)?,
    ];
    if profile == Profile::Ps129b {
        textures.push(texture(&mut reader, scene + 0xb70, ImageRole::DecalScene)?);
    }
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        let image = texture(&mut reader, va, role)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == image.descriptor && prior.bytes == image.bytes,
                "world decal PS aliased texture bindings differ",
            )?;
        } else {
            textures.push(image);
        }
    }
    Ok(PixelPlan {
        code,
        inputs: reader.inputs,
        textures,
    })
}
