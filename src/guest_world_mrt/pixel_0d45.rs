//! Authenticated PS0D45 and PS2120 for ordered five-target compact draws.

use super::{
    FORMATTED, ImageRole, PixelPlan, RAW, ReadKind, Reader, code_digest, describe_texture, pointer,
    rdna2, require, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 532;
pub(in crate::guest_world_mrt) const PS2120_DWORDS: usize = 520;

struct CompactPixelProfile {
    source_dwords: usize,
    source_digest: &'static str,
    native_digest: &'static str,
    native_dwords: usize,
    native_vgprs: u32,
    native_mads: usize,
    parameter_offsets: [u64; 5],
}

const PS0D45: CompactPixelProfile = CompactPixelProfile {
    source_dwords: SOURCE_DWORDS,
    source_digest: "992851825dd1ec0a97492f70a7ffbe7d6520befc52dc0e35405fe97f2aa5e78e",
    native_digest: "34bea9d43796ec7c9b79f5ac7d674324a052ad39e0a58fcad0377d840f217181",
    native_dwords: 676,
    native_vgprs: 25,
    native_mads: 49,
    parameter_offsets: [0x2c, 0x30, 0x34, 0x3c, 0x40],
};

const PS2120: CompactPixelProfile = CompactPixelProfile {
    source_dwords: PS2120_DWORDS,
    source_digest: "9da8e7c052be652ebe83decf4a673d64432dca72cd8b9140e09f4647cfebefa8",
    native_digest: "af19f4a776d175db45defb90e676e0aceea1d68ff0e041185b679b713f05e7ea",
    native_dwords: 664,
    native_vgprs: 23,
    native_mads: 46,
    parameter_offsets: [0x24, 0x28, 0x2c, 0x34, 0x38],
};

fn lower_pixel(
    text: &[u32],
    sample_count: u32,
    profile: &CompactPixelProfile,
) -> Result<Vec<u32>, String> {
    require(
        sample_count == 1,
        "compact world PS needs the checked single-sample raster",
    )?;
    require(
        text.len() == profile.source_dwords && code_digest(text) == profile.source_digest,
        "unsupported compact world PS identity",
    )?;
    require(
        text[0xec / 4..0xf4 / 4] == [0x881b_6aff, 0x8000_0000]
            && text[0x100 / 4..0x108 / 4] == [0xf080_0109, 0x00c9_060a],
        "compact world PS sampler adjustment site differs",
    )?;
    let mut source = text.to_vec();
    // Single-sample ancillary v5 has bit 8 clear. Its per-quad mask is
    // therefore zero, leaving the inline opaque-white border in sampler s27.
    source[0xec / 4] = 0x881b_80ff;
    let lowered = rdna2::lower(&source)?;
    rdna2::verify(&source, &lowered)?;
    require(
        (
            lowered.code.len(),
            lowered.vgprs,
            lowered.mads,
            lowered.branches,
            lowered.pc_relocs,
            lowered.image_sample_adjustments,
        ) == (
            profile.native_dwords,
            profile.native_vgprs,
            profile.native_mads,
            4,
            0,
            1,
        ) && lowered.islands.is_empty()
            && code_digest(&lowered.code) == profile.native_digest,
        "native compact world PS differs from its verified program",
    )?;
    Ok(lowered.code)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    sample_count: u32,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelPlan, String> {
    validate_profile(text, user, sample_count, &PS0D45, read)
}

pub(in crate::guest_world_mrt) fn validate_2120(
    text: &[u32],
    user: &[u32; 32],
    sample_count: u32,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelPlan, String> {
    validate_profile(text, user, sample_count, &PS2120, read)
}

fn validate_profile(
    text: &[u32],
    user: &[u32; 32],
    sample_count: u32,
    profile: &CompactPixelProfile,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, sample_count, profile)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    let parameters = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x10),
        (scene, 0xe90),
        (local, 0x98),
        (parameters, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "compact world PS requires the checked ordinary shadow branch",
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

    let frame = reader.pointer(local + 0x90)?;
    valid_range(frame, 0xd0, 4)?;
    reader.take(frame + 0xc0, 16)?;
    let coefficients = reader.buffer(local + 0x50, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x20), (0x30, 4), (0x44, 16)])?;
    let dither = reader.buffer(local, 1, 0x80, RAW)?;
    dither.read(&mut reader, &[(0x20, 4)])?;
    let scalars = reader.buffer(local + 0x20, 1, 0x44, RAW)?;
    scalars.read(&mut reader, &[(0, 4), (0x14, 4)])?;

    let parameters = reader.pointer(parameters)?;
    valid_range(parameters, 0x8c, 4)?;
    for offset in profile.parameter_offsets {
        reader.take(parameters + offset, 4)?;
    }
    let variance = f32::from_bits(reader.word(parameters + 0x88)?);
    require(
        variance.is_finite(),
        "compact world PS variance is nonfinite",
    )?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0x5f0, 4), (0x6c0, 8)])?;
    if variance > 0.0 {
        lighting.read(&mut reader, &[(0x620, 4)])?;
    }

    let samplers = reader.buffer(global, 16, 128, FORMATTED)?;
    require(
        words::<4>(&reader.take(samplers.window(0x420, 16)?, 16)?)
            == [0, 0x00ff_f000, 0x0650_0000, 0],
        "compact world PS scene sampler differs from the checked S#",
    )?;
    let mut textures = Vec::with_capacity(2);
    for (address, role) in [
        (scene + 0xe70, ImageRole::Shadow),
        (scene + 0x670, ImageRole::LateScene),
    ] {
        let descriptor = words(&reader.take(address, 32)?);
        textures.push(describe_texture(descriptor, address, role)?);
    }
    let Reader { inputs, .. } = reader;
    for texture in &mut textures {
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )?;
        texture.upload()?;
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
