//! Authenticated PS86BC for the directly submitted world dither draw.

use super::super::DitherMaterialSelector;
use super::{
    FORMATTED, Format, PixelPlan, PixelTexture, RAW, Reader, Sha256, TSharp, TextureUpload,
    pointer, program_insts, rdna2, require, tile, valid_range, words,
};
use sha2::Digest;

const SOURCE_SHA: &str = "c9efe219d39aacfab41e912548c274cef2fd21eb15f52fb9089b9b9216afbb01";
const NATIVE_SHA: &str = "f94938ea52f60be779a42c40ec73c6cd61f1b8b6becc9fdff6b9af63d0953253";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 2] = [
    (0x1dc, [0xf080_0309, 0x0002_0604]),
    (0x420, [0xf080_0709, 0x0002_0404]),
];
const SAMPLER_WORD3: usize = 0x1bc / 4;

fn digest(code: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in code {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == 428 && digest(text) == SOURCE_SHA,
        "unsupported PS86BC identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(ADJUSTED_SAMPLES)
            && text[0x1a4 / 4] == 0xbeea_2d6a
            && text[SAMPLER_WORD3] == 0x8f03_8c6a,
        "PS86BC inline sampler or sample sites differ",
    )?;
    let mut source = text.to_vec();
    // The two 2D sites use one inline wrapping sampler. S_QUADMASK_B64
    // compacts VCC into sixteen bits, shifted left twelve into Adjust's
    // reserved field. The next scalar shift overwrites SCC before any use.
    source[SAMPLER_WORD3] = 0xbe83_0380; // s_mov_b32 s3, 0
    for (offset, _) in ADJUSTED_SAMPLES {
        source[offset / 4] &= !1;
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
        ) == (636, 29, 73, 1, 0, 0)
            && lowered.islands.is_empty()
            && digest(&lowered.code) == NATIVE_SHA,
        "native PS86BC lowering differs from the audited program",
    )?;
    Ok(lowered.code)
}

fn material_texture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    descriptor_va: u64,
    format: u32,
) -> Result<PixelTexture, String> {
    let descriptor = words(&reader.take(descriptor_va, 32)?);
    let view = TSharp(descriptor);
    let extent = [view.width(), view.height()];
    require(
        view.format() == format
            && view.tile_mode() == tile::S_4KB
            && extent == [64, 1024]
            && matches!(view.base_level(), 0 | 3)
            && [view.last_level(), view.max_mip()] == [4; 2]
            && view.dst_sel() == 0xfac,
        "PS86BC material T# differs from the checked 64x1024 BC1 mip view",
    )?;
    let guest_base = view.base_field();
    let size = TextureUpload::block_compressed_capture_bytes(descriptor, guest_base, extent)?;
    let mut texture = PixelTexture {
        descriptor_va,
        guest_base,
        descriptor,
        bytes: vec![0; size as usize],
    };
    (reader.read)(guest_base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select: Option<&mut DitherMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    for (base, extent) in [(global, 0x20), (scene, 0x570), (local, 0x30)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read,
        inputs: Vec::new(),
    };
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0x5f0, 4)])?;
    let strength = reader.word(lighting.window(0x620, 4)?)?;
    let [low, high] = words(&reader.take(lighting.window(0x6c0, 8)?, 8)?);
    require(
        [strength, low, high]
            .into_iter()
            .all(|bits| f32::from_bits(bits).is_finite()),
        "PS86BC dither controls are nonfinite",
    )?;
    let local = reader.buffer(local + 0x20, 1, 0x120, RAW)?;
    let scale = words::<2>(&reader.take(local.window(0x44, 8)?, 8)?);
    require(
        scale == [2560.0_f32.to_bits(), 1440.0_f32.to_bits()],
        "PS86BC expected its checked output extent",
    )?;
    let material = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let images = reader.buffer(global + 0x10, 32, 131072, FORMATTED)?;
    let offset = u64::from(user[11]);
    let material = reader.take(material.window(offset, 8)?, 8)?;
    let slots = if let Some(select) = select {
        select(material.as_slice().try_into().unwrap())?
    } else {
        words(&material)
    };
    let mut textures = Vec::with_capacity(slots.len());
    for (slot, format) in slots.into_iter().zip([169, 170]) {
        let address = images.window(u64::from(slot) * 32, 32)?;
        textures.push(material_texture(&mut reader, address, format)?);
    }
    Ok(PixelPlan {
        code,
        inputs: reader.inputs,
        textures,
    })
}
