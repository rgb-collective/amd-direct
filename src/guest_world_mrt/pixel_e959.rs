//! Authenticated PSE959 resources for the ordered five-target raster.

use super::{
    FORMATTED, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, TextureUpload,
    code_digest, describe_texture, pointer, rdna2, require, valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1236;
const SOURCE_SHA: &str = "eddc619dca879bbb7cd947da8936e7b2226c82a0c79c568f3c87f7193a0819bb";
const NATIVE_SHA: &str = "27ec5774345d3eb2a69f95a9c00a5f774eeb579f9f53327011824d892dec9866";
const TEXTURE_RECORDS: u32 = 0x20_000;
const LAYER_RECORDS: u32 = 4;
const LAYER_BYTES: usize = 0x90;

/// Returns the four original material slots followed by each active layer's
/// texture slot. The selector runs on Radeon using these same retained bytes.
pub type TextureSelector<'a> = dyn FnMut(&[u8; 16], &[u8], u32) -> Result<Vec<u32>, String> + 'a;

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PSE959 identity",
    )?;
    // The native lowerer verifies the original four synthesized sampler words.
    let native = rdna2::lower(text)?;
    rdna2::verify(text, &native)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.pc_relocs,
            native.image_sample_adjustments,
        ) == (1700, 41, 169, 9, 0, 4)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "PSE959 differs from its verified native program",
    )?;
    Ok(native.code)
}

fn scene_image(
    descriptor: [u32; 8],
    descriptor_va: u64,
    format: u32,
) -> Result<PixelTexture, String> {
    let view = TSharp(descriptor);
    let base = view.base_field();
    require(
        view.format() == format,
        "PSE959 scene image format differs from its checked role",
    )?;
    let bytes = if format == 181 {
        let mut controls: [u32; 7] = descriptor[1..].try_into().unwrap();
        controls[0] &= !0xff;
        require(
            controls == [0xcb50_0000, 0x003f_c03f, 0x9050_0fac, 0, 0x0070_0000, 0, 0],
            "PSE959 scene BC7 image differs from its checked descriptor",
        )?;
        TextureUpload::block_compressed_capture_bytes(descriptor, base, [256, 256])?
    } else {
        TextureUpload::world_scene_plane_capture_bytes(view)?
    };
    Ok(PixelTexture {
        descriptor_va,
        guest_base: base,
        descriptor,
        bytes: vec![0; bytes as usize],
    })
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut TextureSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    for (root, extent) in [(global, 0x20), (scene, 0xcb0), (local, 0x58)] {
        valid_range(root, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };

    let draw = reader.buffer(scene + 0x1c0, 0x2a8, 2, FORMATTED)?;
    draw.read(&mut reader, &[(0xa0, 0x18), (0xe0, 0x18), (0x100, 0x1c)])?;
    let layer_count = reader.word(draw.window(0, 4)?)?;
    require(
        layer_count <= LAYER_RECORDS,
        "PSE959 layer count exceeds its checked V#",
    )?;

    let lighting = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    lighting.read(
        &mut reader,
        &[
            (0x160, 4),
            (0x180, 0x20),
            (0x1f4, 8),
            (0x218, 0x10),
            (0x2fc, 0x18),
            (0x320, 4),
            (0x338, 0x14),
            (0x354, 0xc),
        ],
    )?;
    let surface = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    surface.read(
        &mut reader,
        &[
            (0x130, 0x18),
            (0x5f0, 4),
            (0x620, 4),
            (0x6c0, 8),
            (0x73c, 0x38),
            (0x78c, 0x24),
        ],
    )?;

    let controls = reader.buffer(local + 0x10, 1, 0x44, RAW)?;
    controls.read(&mut reader, &[(0xc, 4)])?;
    let viewport = reader.buffer(local + 0x30, 1, 0x120, RAW)?;
    viewport.read(&mut reader, &[(0x44, 8)])?;
    let frame = reader.pointer(local + 0x50)?;
    valid_range(frame, 0xd0, 4)?;
    reader.take(frame + 0xc0, 16)?;

    let images = reader.buffer(global + 0x10, 32, TEXTURE_RECORDS, FORMATTED)?;
    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let material = reader.take(materials.window(u64::from(user[11]), 16)?, 16)?;
    let layer_table = reader.buffer(scene + 0x530, LAYER_BYTES as u32, LAYER_RECORDS, FORMATTED)?;
    let layer_bytes = layer_count as usize * LAYER_BYTES;
    let layers = if layer_bytes == 0 {
        Vec::new()
    } else {
        reader.take(layer_table.window(0, layer_bytes as u64)?, layer_bytes)?
    };
    let slots = select(
        material.as_slice().try_into().unwrap(),
        &layers,
        TEXTURE_RECORDS,
    )?;
    require(
        slots.len() == 4 + layer_count as usize && slots.iter().all(|&slot| slot < TEXTURE_RECORDS),
        "PSE959 native texture selection exceeds its checked tables",
    )?;

    let mut sampled = Vec::new();
    let late = scene + 0x670;
    sampled.push(describe_texture(
        words(&reader.take(late, 32)?),
        late,
        ImageRole::LateScene,
    )?);
    for (offset, format) in [(0xa90, 169), (0xad0, 1), (0xb50, 181), (0xc90, 7)] {
        let va = scene + offset;
        sampled.push(scene_image(words(&reader.take(va, 32)?), va, format)?);
    }
    for (index, slot) in slots.into_iter().enumerate() {
        let va = images.window(u64::from(slot) * 32, 32)?;
        let role = if index == 1 {
            ImageRole::MaterialSrgb
        } else {
            ImageRole::MaterialBc1
        };
        let view = describe_texture(words(&reader.take(va, 32)?), va, role)?;
        if !sampled.iter().any(|prior| prior.descriptor_va == va) {
            sampled.push(view);
        }
    }
    let Reader { inputs, .. } = reader;
    for texture in &mut sampled {
        read(
            ReadKind::SampledImage,
            texture.guest_base,
            &mut texture.bytes,
        )
        .map_err(|error| format!("PSE959 image at {:#x}: {error}", texture.descriptor_va))?;
        texture.upload()?;
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures: sampled,
    })
}
