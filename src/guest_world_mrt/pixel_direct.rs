use super::{
    FORMATTED, Format, ImageRole, PixelPlan, PixelTexture, RAW, Reader, SAMPLERS, Sha256, TSharp,
    TextureUpload, pointer, program_insts, rdna2, require, texture, tile, valid_range, words,
};
use sha2::Digest;

const CODE_SHA: &str = "1e4ed820a75f1bce8f92fad2f4b8b90520d758cd4aa0b2ce09c9f25c65bd2049";
const NATIVE_SHA: &str = "6b4db1bba8c4c2726e7d7192ba153a69d8d3d8eb3ee009741f244958f52b0439";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0b0, [0xf080_0109, 0x00c3_0606]),
    (0x210, [0xf080_0f09, 0x0185_050e]),
    (0x494, [0xf080_0729, 0x01a5_0808]),
    (0x540, [0xf080_0309, 0x01a5_050e]),
    (0x934, [0xf080_0309, 0x0185_050e]),
    (0xe08, [0xf080_0709, 0x0002_020e]),
];

fn code_digest(text: &[u32]) -> String {
    let mut digest = Sha256::new();
    for word in text {
        digest.update(word.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == 1036 && code_digest(text) == CODE_SHA,
        "unsupported direct world pixel shader identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(ADJUSTED_SAMPLES),
        "direct world PS sample-adjustment instructions differ",
    )?;
    let mut lowerable = text.to_vec();
    // The inline opaque-white sampler at +0xb0 retains its native proof.
    // +0x494 is dormant for the validated U6 scale pair. All other sites
    // use the exact checked native sampler records.
    for (offset, _) in ADJUSTED_SAMPLES.into_iter().skip(1) {
        lowerable[offset / 4] &= !1;
    }
    let native = rdna2::lower(&lowerable)?;
    rdna2::verify(&lowerable, &native)?;
    require(
        native.code.len() == 1308
            && native.vgprs == 37
            && native.image_sample_adjustments == 1
            && code_digest(&native.code) == NATIVE_SHA,
        "native direct world PS lowering differs from the audited program",
    )?;
    Ok(native.code)
}

fn material_texture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    descriptor_va: u64,
    format: u32,
    tile_mode: u32,
) -> Result<PixelTexture, String> {
    let descriptor = words(&reader.take(descriptor_va, 32)?);
    let view = TSharp(descriptor);
    let extent = [view.width(), view.height()];
    require(
        view.format() == format
            && view.tile_mode() == tile_mode
            && extent == [1024, 1024]
            && [view.base_level(), view.last_level(), view.max_mip()] == [1, 8, 8]
            && view.dst_sel() == 0xfac
            && descriptor[1] & !(0xff | 0x1ff << 20 | 3 << 30) == 0
            && descriptor[2] & !(0xfff | 0x3fff << 14 | 1 << 31) == 0
            && descriptor[5] & (1 << 23) == 0,
        "direct world PS material T# differs from the checked active mip view",
    )?;
    let guest_base = view.base_field();
    let bytes = TextureUpload::block_compressed_capture_bytes(descriptor, guest_base, extent)?;
    require(
        bytes == if format == 181 { 0x60000 } else { 0x2b000 },
        "direct world PS material T# active mip storage differs",
    )?;
    valid_range(guest_base, bytes, 4)?;
    let mut texture = PixelTexture {
        descriptor_va,
        guest_base,
        descriptor,
        bytes: vec![0; bytes as usize],
    };
    (reader.read)(guest_base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (frame, 0x78), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read,
        inputs: Vec::new(),
    };

    let draw = reader.pointer(draw)?;
    valid_range(draw, 0xfc, 4)?;
    let [_, _, u, v] = words(&reader.take(draw + 0xb0, 16)?);
    require(
        [u, v] == [24.0f32.to_bits(); 2],
        "direct world PS material array and gradient branches require checked 24.0 scales",
    )?;
    let variance = f32::from_bits(reader.word(draw + 0x84)?);
    require(
        variance.is_finite(),
        "direct world PS variance control is nonfinite",
    )?;
    for (offset, len) in [
        (0x0c, 12),
        (0x1c, 12),
        (0x6c, 4),
        (0x98, 20),
        (0xd0, 12),
        (0xec, 4),
    ] {
        reader.take(draw + offset, len)?;
    }

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "direct world PS comparison shadow branch needs a checked depth texture",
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
    scalar.read(&mut reader, &[(0, 4), (0xc, 4), (0x14, 4)])?;
    let coefficients = reader.buffer(frame + 0x50, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x70)?;
    valid_range(matrix, 0xd0, 4)?;
    reader.take(matrix + 0xc0, 16)?;

    let sampler_table = reader.buffer(global, 16, 128, FORMATTED)?;
    for (slot, expected) in SAMPLERS {
        let address = sampler_table.window(u64::from(slot) * 16, 16)?;
        require(
            words::<4>(&reader.take(address, 16)?) == expected,
            "direct world PS sampler differs from the checked native controls",
        )?;
    }
    let texture_table = reader.buffer(global + 0x10, 32, 131072, FORMATTED)?;
    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let mut textures = vec![
        texture(&mut reader, scene + 0xe70, ImageRole::Shadow)?,
        texture(&mut reader, scene + 0x670, ImageRole::LateScene)?,
    ];
    for (field, format, tile_mode) in [
        (0, 170, tile::S_4KB),
        (4, 181, tile::S_64KB),
        (0x10, 169, tile::S_4KB),
        (0x14, 169, tile::S_4KB),
    ] {
        let slot = reader.word(materials.window(u64::from(user[11]) + field, 4)?)?;
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        let texture = material_texture(&mut reader, va, format, tile_mode)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == texture.descriptor && prior.bytes == texture.bytes,
                "direct world PS aliased texture bindings differ",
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
