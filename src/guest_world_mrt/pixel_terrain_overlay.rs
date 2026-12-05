//! Authenticated native lowering of the PS3448 terrain overlay program.

use super::super::{PaletteRowSelector, TerrainMaterialSelector, WorldPaletteRow};
use super::{Format, code_digest, program_insts, rdna2, require};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 2216;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 41;
const SOURCE_SHA: &str = "606db04fbf5464b5ef45a0c6aec3b0a7cb2b324699f79945458837f1dabfc009";
const NATIVE_SHA: &str = "3f89049152c4ddd6d782e787bbcc1d44b7fc187862f24aaaf9ecca40d40aae78";
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 13] = [
    (0x016c, [0xf080_0f09, 0x01c5_0514]),
    (0x01ac, [0xf080_0309, 0x01d5_1214]),
    (0x01b4, [0xf080_0709, 0x0247_0914]),
    (0x035c, [0xf080_0709, 0x0245_0814]),
    (0x04bc, [0xf080_0f09, 0x0247_081a]),
    (0x0a48, [0xf080_0309, 0x01e5_081a]),
    (0x0b78, [0xf080_0f09, 0x0207_0818]),
    (0x1104, [0xf080_0309, 0x01e5_0818]),
    (0x11c8, [0xf080_0709, 0x0285_0f16]),
    (0x13dc, [0xf080_0f09, 0x0285_0816]),
    (0x16c0, [0xf080_0309, 0x00e5_0814]),
    (0x1ac8, [0xf080_0129, 0x00e5_0608]),
    (0x1b30, [0xf080_0329, 0x00e2_0808]),
];

/// Translates the exact captured program. Before dispatch, the caller must prove
/// the original immutable scalar and table reads, all reached texture views,
/// and the sampler controls consumed at slots 0x4b, 0x50 and 0x52.
pub(in crate::guest_world_mrt) fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PS3448 identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w, inst.nsa.is_empty()))
                .eq(ADJUSTED_SAMPLES.map(|(offset, words)| (offset, words, true))),
        "PS3448 sampler adjustment sites differ",
    )?;
    let mut source = text.to_vec();
    // The shader constructs its inline samplers with a zero fourth word.
    // The same condition must be checked for table samplers before submission.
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
        ) == (3000, NATIVE_VGPRS, 292, 61, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS3448 lowering differs from the audited program",
    )?;
    Ok(native.code)
}

use super::{
    FORMATTED, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, pointer, valid_range, words,
};
use crate::guest_texture::TextureUpload;

type TextureProfile = [u32; 7];
const TINY_BC1: TextureProfile = [0xca90_0000, 0x0000_c000, 0x9050_0fac, 0, 0x0070_0000, 0, 0];
const BC1_MIP_TAIL: TextureProfile = [0xca90_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0];
const BC1_256_MIP_TAIL: TextureProfile =
    [0xca90_0000, 0x003f_c03f, 0x9056_1fac, 0, 0x0070_0060, 0, 0];
const BC7_256_MIP_TAIL: TextureProfile =
    [0xcb50_0000, 0x003f_c03f, 0x9056_1fac, 0, 0x0070_0060, 0, 0];
const MATERIAL_FIELDS: [(u64, &[TextureProfile]); 6] = [
    (
        0,
        &[[0xcb10_0000, 0x003f_c03f, 0xd098_022c, 47, 0x0070_0080, 0, 0]],
    ),
    (
        4,
        &[[0xcb50_0000, 0x003f_c03f, 0xd098_0fac, 47, 0x0070_0080, 0, 0]],
    ),
    (8, &[TINY_BC1, BC1_256_MIP_TAIL, BC7_256_MIP_TAIL]),
    (
        0x10,
        &[
            [0xcb50_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0],
            [0xcb60_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0],
            BC1_MIP_TAIL,
        ],
    ),
    (
        0x14,
        &[
            [0xcb10_0000, 0x007f_c07f, 0x9057_322c, 0, 0x0070_0070, 0, 0],
            [0xcb10_0000, 0x003f_c03f, 0x9056_122c, 0, 0x0070_0060, 0, 0],
            BC1_MIP_TAIL,
        ],
    ),
    (0x18, &[TINY_BC1, BC1_256_MIP_TAIL, BC7_256_MIP_TAIL]),
];
const SAMPLERS: [(u64, [u32; 4]); 3] = [
    (0x4b, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x50, [0x7b6, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x52, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
];
const FRAME_IMAGE: &[TextureProfile] = &[
    [0xc820_0000, 0x003f_c00f, 0x9050_0fac, 0, 0x0070_0000, 0, 0],
    [0x0380_0000, 0x0000_0000, 0x9050_0fac, 0, 0x0070_0000, 0, 0],
];
const SCENE_IMAGES: [(u64, &[TextureProfile]); 3] = [
    (
        0x7f0,
        &[[0xcaf0_0000, 0x0000_c001, 0x9050_0204, 0, 0x0070_0000, 0, 0]],
    ),
    (
        0x950,
        &[[0xcb50_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0, 0, 0]],
    ),
    (
        0xb30,
        &[[0xca90_0000, 0x007f_c07f, 0x9057_0fac, 0, 0x0070_0070, 0, 0]],
    ),
];

fn select_row(
    raw: u32,
    row: WorldPaletteRow,
    bound: u32,
    selector: &mut Option<&mut PaletteRowSelector<'_>>,
) -> Result<u32, String> {
    let selected = match selector.as_deref_mut() {
        Some(select) => select(raw, row, bound)?,
        None => match row {
            WorldPaletteRow::SecondaryTextureRow => raw >> 16,
            WorldPaletteRow::Fallback => raw & 0xffff,
            _ => raw,
        },
    };
    let valid = match row {
        WorldPaletteRow::DisabledOverlay => selected == u32::MAX,
        _ => selected < bound,
    };
    require(
        valid,
        "PS3448 entity, material or dormant overlay selector differs",
    )?;
    Ok(selected)
}

fn describe_terrain_texture(
    descriptor_va: u64,
    descriptor: [u32; 8],
    profiles: &[TextureProfile],
) -> Result<(PixelTexture, ReadKind), String> {
    let [
        _,
        high,
        width_height,
        view_control,
        layers,
        mip_control,
        compression,
        meta,
    ] = descriptor;
    let controls = [
        high & !0xff,
        width_height,
        view_control,
        layers,
        mip_control,
        compression,
        meta,
    ];
    if !profiles.contains(&controls) {
        return Err(format!(
            "PS3448 sampled texture at {descriptor_va:#x} has unsupported controls {controls:#x?}"
        ));
    }
    let view = TSharp(descriptor);
    let guest_base = view.base_field();
    let extent = [view.width(), view.height()];
    let (size, kind) = if view.ty() == 13 {
        (
            TextureUpload::standard_array_capture_bytes(descriptor, guest_base, extent)?,
            ReadKind::Array,
        )
    } else {
        let size = match view.format() {
            56 => 4096,
            130 => {
                TextureUpload::standard_uncompressed_capture_bytes(descriptor, guest_base, extent)?
            }
            169 => TextureUpload::world_bc1_capture_bytes(view, guest_base, extent)?,
            _ => TextureUpload::block_compressed_capture_bytes(descriptor, guest_base, extent)?,
        };
        (size, ReadKind::Ordinary)
    };
    Ok((
        PixelTexture {
            descriptor_va,
            guest_base,
            descriptor,
            bytes: vec![0; size as usize],
        },
        kind,
    ))
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut TerrainMaterialSelector<'_>>,
    mut select_rows: Option<&mut PaletteRowSelector<'_>>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xb50), (frame, 0x80), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let controls = reader.take(draw, 0xdc)?;
    // No texture at the dormant +0xc material field. Negative +0xc4
    // constructs the array layer from three two-bit fields, limiting the
    // dependent lighting V# byte offset to 12 + 4 * 63.
    require(
        words::<1>(&controls[0xa4..])[0] == 0
            && words::<1>(&controls[0xc4..])[0] == (-1.0_f32).to_bits(),
        "PS3448 uses an unchecked material or array layer branch",
    )?;
    let selectors = reader.pointer(frame + 0x78)?;
    reader.take(selectors, 8)?;
    let frame_object = reader.buffer(frame, 1, 0x80, RAW)?;
    let frame_entity = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    let frame_scalar = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    frame_scalar.read(&mut reader, &[(0x44, 8)])?;
    let entity = select_row(
        reader.word(frame_entity.window(0x14, 4)?)?,
        WorldPaletteRow::Entity,
        20_000,
        &mut select_rows,
    )?;
    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let record = u64::from(entity) * 48;
    let material_row = select_row(
        reader.word(entities.window(record + 0x1c, 4)?)?,
        WorldPaletteRow::SecondaryTextureRow,
        2400,
        &mut select_rows,
    )?;
    let overlay_group = select_row(
        reader.word(entities.window(record + 0x04, 4)?)?,
        WorldPaletteRow::Fallback,
        600,
        &mut select_rows,
    )?;
    let entity_materials = reader.buffer(scene + 0x10, 416, 2400, FORMATTED)?;
    entity_materials.read(&mut reader, &[(u64::from(material_row) * 416, 416)])?;
    let overlay_index = select_row(
        reader.word(frame_object.window(0x48, 4)?)?,
        WorldPaletteRow::Entity,
        64,
        &mut select_rows,
    )?;
    let overlay_map = reader.buffer(scene + 0x520, 256, 600, FORMATTED)?;
    let map_offset = u64::from(overlay_group) * 256 + u64::from(overlay_index) * 4;
    select_row(
        reader.word(overlay_map.window(map_offset, 4)?)?,
        WorldPaletteRow::DisabledOverlay,
        0,
        &mut select_rows,
    )?;
    // The layout is read even when both overlay texture branches are disabled.
    reader.buffer(scene + 0x180, 100, 3000, FORMATTED)?;
    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(
        &mut reader,
        &[(0x178, 4), (0x1a0, 8), (0x1b0, 16), (0x1f8, 4)],
    )?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(
        &mut reader,
        &[
            (0x0c, 256),
            (0x130, 0x18),
            (0x374, 0x0c),
            (0x5d0, 0x0c),
            (0x5f0, 4),
            (0x620, 4),
            (0x6c0, 8),
        ],
    )?;
    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let images = reader.buffer(global + 0x10, 32, 131072, FORMATTED)?;
    let sampler_table = reader.buffer(global, 16, 128, FORMATTED)?;
    let mut sampler_bytes = [0; 48];
    for ((slot, expected), destination) in
        SAMPLERS.into_iter().zip(sampler_bytes.chunks_exact_mut(16))
    {
        let original = reader.take(sampler_table.window(slot * 16, 16)?, 16)?;
        if select_materials.is_none() {
            require(
                words::<4>(&original) == expected,
                "PS3448 sampler differs from the checked native controls",
            )?;
        }
        destination.copy_from_slice(&original);
    }
    let mut material_bytes = [0; 24];
    for ((offset, _), destination) in MATERIAL_FIELDS
        .into_iter()
        .zip(material_bytes.chunks_exact_mut(4))
    {
        destination
            .copy_from_slice(&reader.take(materials.window(u64::from(user[11]) + offset, 4)?, 4)?);
    }
    let slots = match select_materials {
        Some(select) => select(&material_bytes, &sampler_bytes)?,
        None => words(&material_bytes),
    };
    let mut views = vec![(frame + 0x50, FRAME_IMAGE)];
    views.extend(
        SCENE_IMAGES
            .into_iter()
            .map(|(offset, profile)| (scene + offset, profile)),
    );
    for ((_, profile), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        views.push((images.window(u64::from(slot) * 32, 32)?, profile));
    }
    let textures = views
        .into_iter()
        .map(|(address, profile)| {
            describe_terrain_texture(address, words(&reader.take(address, 32)?), profile)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let Reader { inputs, .. } = reader;
    let textures = textures
        .into_iter()
        .map(|(mut texture, kind)| {
            read(kind, texture.guest_base, &mut texture.bytes)?;
            texture.upload()?;
            Ok(texture)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
