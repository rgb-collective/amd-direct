//! Bounds for the original C222 pixel program on its checked single-sample raster.

use super::super::{PaletteRowSelector, WorldPaletteRow};
use super::{
    FORMATTED, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, TextureUpload,
    code_digest, describe_texture, pointer, rdna2, require, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 796;
const SOURCE_SHA: &str = "938ad039087a22e2f64d217424461156ea84cc8391db1bafc59ab8f753c98d3d";
const NATIVE_SHA: &str = "696f8df4e70409c8cfa30e374e50eb97a5dd8541b20b5a359cea32248e7178bd";
const MATERIAL_FIELDS: [u64; 4] = [0, 4, 8, 0x10];
const TEXTURE_RECORDS: u32 = 131_072;

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PSC222 identity",
    )?;
    let native = rdna2::lower(text)?;
    rdna2::verify(text, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.image_sample_adjustments,
            native.pc_relocs,
        ) == (1004, 45, 77, 5, 4, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PSC222 lowering differs from the audited program",
    )?;
    Ok(native.code)
}

fn scene_image(descriptor: [u32; 8], va: u64, format: u32) -> Result<PixelTexture, String> {
    let view = TSharp(descriptor);
    require(
        view.format() == format,
        "PSC222 scene texture format differs",
    )?;
    let bytes = TextureUpload::world_scene_plane_capture_bytes(view)?;
    Ok(PixelTexture {
        descriptor_va: va,
        guest_base: view.base_field(),
        descriptor,
        bytes: vec![0; bytes as usize],
    })
}

fn material_image(descriptor: [u32; 8], address: u64) -> Result<PixelTexture, String> {
    // The shader samples the original T# directly. Admit only image layouts
    // already checked by the renderer's world material upload profiles.
    let roles: &[ImageRole] = match TSharp(descriptor).format() {
        170 | 174 | 182 => &[ImageRole::MaterialSrgb, ImageRole::LegacyMaterialSrgb],
        169 | 177 | 181 => &[
            ImageRole::MaterialNormal,
            ImageRole::MaterialProperties,
            ImageRole::MaterialBc1,
            ImageRole::LegacyMaterialUnorm,
        ],
        56 => &[ImageRole::DecalScene],
        _ => &[],
    };
    roles
        .iter()
        .find_map(|&role| describe_texture(descriptor, address, role).ok())
        .ok_or_else(|| format!("PSC222 material texture at {address:#x} has no checked view"))
}

/// The caller supplies the checked raster and the original ordered read windows.
pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (root, bytes) in [(global, 0x20), (scene, 0xaf0), (local, 0x58), (draw, 8)] {
        valid_range(root, bytes, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    valid_range(draw, 0x30, 4)?;
    reader.take(draw + 8, 16)?;
    reader.take(draw + 0x20, 16)?;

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
    let flags = reader.buffer(local + 0x10, 1, 0x44, RAW)?;
    flags.read(&mut reader, &[(0xc, 4)])?;
    let coefficients = reader.buffer(local + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x44, 8)])?;
    let frame = reader.pointer(local + 0x50)?;
    reader.take(frame + 0xc0, 8)?;

    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let table = reader.buffer(global + 0x10, 32, TEXTURE_RECORDS, FORMATTED)?;
    let mut textures = Vec::with_capacity(7);
    for offset in MATERIAL_FIELDS {
        let slot = reader.word(materials.window(u64::from(user[11]) + offset, 4)?)?;
        let slot = select_row(slot, WorldPaletteRow::Material, TEXTURE_RECORDS)?;
        let va = table.window(u64::from(slot) * 32, 32)?;
        if !textures
            .iter()
            .any(|prior: &PixelTexture| prior.descriptor_va == va)
        {
            textures.push(material_image(words(&reader.take(va, 32)?), va)?);
        }
    }
    let late = scene + 0x670;
    textures.push(describe_texture(
        words(&reader.take(late, 32)?),
        late,
        ImageRole::LateScene,
    )?);
    for (offset, format) in [(0xa90, 169), (0xad0, 1)] {
        let va = scene + offset;
        textures.push(scene_image(words(&reader.take(va, 32)?), va, format)?);
    }
    let Reader { inputs, .. } = reader;
    for texture in &mut textures {
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )
        .map_err(|error| format!("PSC222 image {:#x}: {error}", texture.descriptor_va))?;
        texture.upload()?;
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
