//! Authenticated instruction lowering for the original PSA93A program.

use super::{
    FORMATTED, Format, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, TextureUpload,
    code_digest, pointer, program_insts, rdna2, require, valid_range, words,
};

use crate::guest_texture::WorldSparseTailArray;
use crate::guest_world_mrt::{
    A93aDynamicSelector, A93aFrameRecordSelector, PaletteRowSelector, TerrainMaterialSelector,
    WorldPaletteRow,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 8172;
pub(in crate::guest_world_mrt) const NATIVE_VGPRS: u32 = 93;
const SOURCE_SHA: &str = "0a798d9e321ad303a679c7b4fec02658995bd5cbc69bff88307bd4716f3267ee";
const NATIVE_SHA: &str = "bbfbab3946e29f40fc75c41c357adce971dd080c022ac87867b0eac3ecb9d9c1";
const BIASED_SAMPLE_OFFSET: usize = 0x7574 / 4;
const BIASED_SAMPLE_WORDS: [u32; 2] = [0xf094_0109, 0x01c4_2839];
const NON_SEQUENTIAL_ADDRESSES: [(usize, u32); 5] = [
    (0x0804, 0x0000_1005),
    (0x0810, 0x0000_0805),
    (0x081c, 0x0000_0705),
    (0x70f4, 0x0000_0c2b),
    (0x7100, 0x0000_0c2b),
];

// The exact inline scene texture profile captured at +0xa89.
// WORD0 and the low byte of WORD1 carry the guest VA and are checked separately.
const SCENE_VIEWS: [(u64, [u32; 7]); 5] = [
    (
        0x5d0,
        [0xcb10_0000, 0x00ff_c0ff, 0x9058_022c, 0, 0x0070_0080, 0, 0],
    ),
    (
        0x870,
        [0xcaf0_0000, 0x00ff_c0ff, 0x9058_0204, 0, 0x0070_0080, 0, 0],
    ),
    (
        0x950,
        [0xcb50_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0, 0, 0],
    ),
    (
        0xb30,
        [0xca90_0000, 0x007f_c07f, 0x9057_0fac, 0, 0x0070_0070, 0, 0],
    ),
    (
        0xcf0,
        [0xcb50_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0, 0, 0],
    ),
];

pub(in crate::guest_world_mrt) const SAMPLER_ROWS: [(u64, [u32; 4]); 3] = [
    (0x4b, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x50, [0x7b6, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x52, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
];

fn authenticate(text: &[u32]) -> Result<(), String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "unsupported PSA93A identity",
    )
}

/// Produces the audited instruction image. The caller must authenticate all
/// reached resource views and sampler words before any native submission.
pub(in crate::guest_world_mrt) fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    authenticate(text)?;
    let (instructions, complete) = program_insts(text);
    let samples = instructions
        .iter()
        .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0);
    require(
        complete
            && samples.clone().count() == 63
            && samples.clone().all(|(_, inst)| inst.w[0] & 1 != 0)
            && samples
                .clone()
                .filter(|(_, inst)| !inst.nsa.is_empty())
                .map(|(offset, inst)| (offset * 4, inst.nsa.as_slice()))
                .eq(NON_SEQUENTIAL_ADDRESSES
                    .iter()
                    .map(|(offset, word)| (*offset, std::slice::from_ref(word)))),
        "PSA93A image sample adjustment sites differ",
    )?;
    // This site's sampler fourth word is the dominating inline s_mov_b32 s59, 0.
    // Clear the console adjustment bit while preserving the explicit bias VGPR.
    require(
        text[BIASED_SAMPLE_OFFSET..BIASED_SAMPLE_OFFSET + 2] == BIASED_SAMPLE_WORDS
            && instructions.iter().any(|(offset, inst)| {
                *offset == BIASED_SAMPLE_OFFSET && inst.format == Format::Mimg && inst.op == 0xa5
            }),
        "PSA93A biased image sample adjustment site differs",
    )?;
    let mut source = text.to_vec();
    for (offset, _) in samples {
        source[*offset] &= !1;
    }
    source[BIASED_SAMPLE_OFFSET] &= !1;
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
        ) == (10876, NATIVE_VGPRS, 1073, 218, 0, 0)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native PSA93A lowering differs from the audited program",
    )?;
    Ok(native.code)
}

const FRAME_VIEWS: [(u64, [u32; 7]); 2] = [
    (0x80, [0x0380_0000, 0, 0x9050_0fac, 0, 0x0070_0000, 0, 0]),
    (
        0xa0,
        [0xc470_0000, 0x0003_c007, 0xa050_0fac, 15, 0x0070_0000, 0, 0],
    ),
];
// Frame+0x20 row texture slots +0xc, +0x1c, +0x20, +0x60 and +0x64.
const FRAME_RECORD_VIEWS: [ImageControls; 5] = [
    [0xcb50_0000, 0x001f_c01f, 0x9055_1fac, 0, 0x0070_0050, 0, 0],
    [0xcb50_0000, 0x007f_c07f, 0x9057_0fac, 0, 0x0070_0070, 0, 0],
    [0xcb50_0000, 0x003f_c03f, 0x9056_1fac, 0, 0x0070_0060, 0, 0],
    [0xcb50_0000, 0x007f_c07f, 0x9057_3fac, 0, 0x0070_0070, 0, 0],
    [0xcb50_0000, 0x003f_c03f, 0x9056_0fac, 0, 0x0070_0060, 0, 0],
];
const SHORT_MATERIAL_VIEWS: [[u32; 7]; 12] = [
    [0xcb100000, 0x0000c000, 0x9050022c, 0, 0x00700000, 0, 0],
    [
        0xcb100000, 0x003fc03f, 0xd098022c, 0x0000002f, 0x00700080, 0, 0,
    ],
    [
        0xcb500000, 0x003fc03f, 0xd0980fac, 0x0000002f, 0x00700080, 0, 0,
    ],
    [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
    [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
    [0xca900000, 0x003fc03f, 0x90560fac, 0, 0x00700060, 0, 0],
    [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
    [0xcaa00000, 0x007fc07f, 0x90571fac, 0, 0x00700070, 0, 0],
    [0xcb100000, 0x007fc07f, 0x9057122c, 0, 0x00700070, 0, 0],
    [0xca900000, 0x003fc03f, 0x90560fac, 0, 0x00700060, 0, 0],
    [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
    [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
];

// The layered draw shares the fixed scene and frame views with the short draw.
const ACTIVE_MATERIAL_VIEWS: [ImageControls; 12] = [
    RGBA8_SINGLE,
    SHORT_MATERIAL_VIEWS[1],
    SHORT_MATERIAL_VIEWS[2],
    [0xca900000, 0x007fc0ff, 0x90573fac, 0, 0x00700070, 0, 0],
    [0xcb100000, 0x00ffc07f, 0x9057322c, 0, 0x00700070, 0, 0],
    [0xcb500000, 0x00ffc0ff, 0x90980fac, 0, 0x00700080, 0, 0],
    RGBA8_SINGLE,
    [0xcb600000, 0x00ffc07f, 0x90573fac, 0, 0x00700070, 0, 0],
    [0xcb100000, 0x007fc03f, 0x9056322c, 0, 0x00700060, 0, 0],
    [0xcb500000, 0x00ffc0ff, 0x90980fac, 0, 0x00700080, 0, 0],
    [0xcb100000, 0x007fc03f, 0x9056322c, 0, 0x00700060, 0, 0],
    [0xcb500000, 0x003fc03f, 0x90561fac, 0, 0x00700060, 0, 0],
];

type ImageControls = [u32; 7];
const RGBA8_SINGLE: ImageControls = [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0];
const SHORT_FALLBACK_ARRAY: ImageControls = [0x03800000, 0, 0xd0500fac, 5, 0x00700000, 0, 0];
const BC4_256_MIP1: ImageControls = [0xcaf00000, 0x003fc03f, 0x90561204, 0, 0x00700060, 0, 0];
const BC1_512_MIP3: ImageControls = [0xca900000, 0x007fc07f, 0x90573fac, 0, 0x00700070, 0, 0];

// GPU output order: three D8 arrays, two C8 descriptors and the active layer records.
// The zero entries correspond to explicit no-sample sentinels or an inactive layer.
const ACTIVE_DYNAMIC_VIEWS: [Option<ImageControls>; 25] = [
    Some([0xca900000, 0x007fc07f, 0xd0971fac, 1, 0x00700070, 0, 0]),
    Some([0xc3800000, 0x003fc03f, 0xd0962fac, 1, 0x00700060, 0, 0]),
    Some([0xcb100000, 0x007fc07f, 0xd097222c, 2, 0x00700070, 0, 0]),
    Some([0xcaf00000, 0x003fc03f, 0x90560204, 0, 0x00700060, 0, 0]),
    Some([0xca900000, 0x003fc03f, 0x90560fac, 0, 0x00700060, 0, 0]),
    Some(BC4_256_MIP1),
    Some(BC4_256_MIP1),
    Some(BC1_512_MIP3),
    None,
    None,
    Some(BC4_256_MIP1),
    Some([0xca900000, 0x003fc03f, 0x90561fac, 0, 0x00700060, 0, 0]),
    None,
    None,
    Some(BC4_256_MIP1),
    Some(BC1_512_MIP3),
    None,
    None,
    Some(BC4_256_MIP1),
    Some(BC1_512_MIP3),
    None,
    None,
    None,
    None,
    None,
];

#[derive(Clone, Copy)]
enum A93aLayerProfile {
    Short,
    Active,
    ShortLayersLargeArrays,
    TwoLayers,
}

impl A93aLayerProfile {
    fn from_controls(
        array: &[u8; 0x30],
        layer_bytes: u32,
        frame_count: u32,
    ) -> Result<Self, String> {
        if words::<1>(&array[0x20..])[0] == 0 {
            match (words::<1>(&array[8..])[0], layer_bytes, frame_count) {
                (0x00ff4000, 0x28, 0) => return Ok(Self::Short),
                (0x00ff6000, 0x344, 0) => return Ok(Self::Active),
                (0x00ff6000, 0x28, 1) => return Ok(Self::ShortLayersLargeArrays),
                (0x00ff6000, 0xe0, 1) => return Ok(Self::TwoLayers),
                _ => {}
            }
        }
        Err(
            "PSA93A array remap, layers or frame record controls differ from the checked profiles"
                .into(),
        )
    }

    fn remap_records(self) -> u32 {
        // The shader reads both i and N + (i >> 1) for i in [0, N-1].
        match self {
            Self::Short => 96,
            Self::Active | Self::ShortLayersLargeArrays | Self::TwoLayers => 144,
        }
    }

    fn material_views(self) -> [ImageControls; 12] {
        match self {
            Self::Short => SHORT_MATERIAL_VIEWS,
            Self::Active | Self::ShortLayersLargeArrays | Self::TwoLayers => ACTIVE_MATERIAL_VIEWS,
        }
    }

    fn frame_record_views(self) -> [ImageControls; 5] {
        let mut views = FRAME_RECORD_VIEWS;
        if matches!(self, Self::TwoLayers) {
            views[1] = views[2];
        }
        views
    }

    fn dynamic_views(self) -> [Option<ImageControls>; 25] {
        match self {
            Self::Short => {
                let mut views = [None; 25];
                views[..3].fill(Some(SHORT_FALLBACK_ARRAY));
                views
            }
            Self::Active => ACTIVE_DYNAMIC_VIEWS,
            Self::ShortLayersLargeArrays => {
                let mut views = [None; 25];
                views[..5].copy_from_slice(&ACTIVE_DYNAMIC_VIEWS[..5]);
                views
            }
            Self::TwoLayers => {
                let mut views = [None; 25];
                views[..5].copy_from_slice(&ACTIVE_DYNAMIC_VIEWS[..5]);
                let bc1_small_slots = [0xca900000, 0x003fc03f, 0x90561fac, 0, 0x00700060, 0, 0];
                views[6..14].copy_from_slice(&[
                    Some(BC4_256_MIP1), Some(BC1_512_MIP3), None, None,
                    Some(BC4_256_MIP1), Some(BC1_512_MIP3), Some(bc1_small_slots), Some(bc1_small_slots),
                ]);
                views
            }
        }
    }
}

struct PixelInputClosure {
    code: Vec<u32>,
    inputs: Vec<(u64, Vec<u8>)>,
    views: Vec<(u64, TSharp)>,
}

fn verify_view(va: u64, actual: TSharp, expected: [u32; 7]) -> Result<(), String> {
    let mut fields: [u32; 7] = actual.0[1..].try_into().unwrap();
    fields[0] &= !0xff;
    if fields == expected {
        Ok(())
    } else {
        Err(format!(
            "PSA93A sampled texture at {va:#x} differs from its measured profile"
        ))
    }
}

/// The callbacks prove the indexed read closure using these same immutable snapshots.
pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut TerrainMaterialSelector<'_>,
    select_rows: &mut PaletteRowSelector<'_>,
    select_dynamic: &mut A93aDynamicSelector<'_>,
    select_frame_record: &mut A93aFrameRecordSelector<'_>,
) -> Result<PixelPlan, String> {
    let PixelInputClosure {
        code,
        inputs,
        views,
    } = validate_inputs(
        text,
        user,
        |address, bytes| read(ReadKind::Ordinary, address, bytes),
        select_materials,
        select_rows,
        select_dynamic,
        select_frame_record,
    )?;
    let textures = views
        .into_iter()
        .map(|(va, descriptor)| read_sampled_view(va, descriptor, &mut read))
        .collect::<Result<_, _>>()?;
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

fn validate_inputs(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut TerrainMaterialSelector<'_>,
    select_rows: &mut PaletteRowSelector<'_>,
    select_dynamic: &mut A93aDynamicSelector<'_>,
    select_frame_record: &mut A93aFrameRecordSelector<'_>,
) -> Result<PixelInputClosure, String> {
    let code = lower_pixel(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (root, extent) in [(global, 0x20), (scene, 0x11b8), (frame, 0xe0), (draw, 8)] {
        valid_range(root, extent, 8)?;
    }
    let mut reader = Reader {
        read,
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    reader.take(draw, 0xd0)?;
    let scene_child = reader.pointer(scene + 0x11b0)?;
    reader.take(scene_child, 0x80)?;
    let matrix = reader.pointer(frame + 0xc0)?;
    valid_range(matrix, 0xb0, 4)?;
    reader.take(matrix + 0xa0, 16)?;
    let frame_c8 = reader.pointer(frame + 0xc8)?;
    let frame_d0 = reader.pointer(frame + 0xd0)?;
    let frame_d8 = reader.pointer(frame + 0xd8)?;
    let frame_count = reader.word(frame_d0)?;
    require(
        frame_count <= 1,
        "PSA93A frame record count requires an additional resource proof",
    )?;
    let frame_c8: [u8; 0x30] = reader.take(frame_c8, 0x30)?.try_into().unwrap();
    let frame_d8: [u8; 0x30] = reader.take(frame_d8, 0x30)?.try_into().unwrap();
    let [layer_lo, layer_hi, layer_bytes, layer_flags] = words(&reader.take(frame + 0x50, 16)?);
    require(
        layer_hi >> 16 == 1 && layer_flags == RAW,
        "PSA93A layer V# differs from the checked raw layout",
    )?;
    let profile = A93aLayerProfile::from_controls(&frame_d8, layer_bytes, frame_count)?;

    let frame_object = reader.buffer(frame, 1, 0x80, RAW)?;
    let frame_entity = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    let frame_records = reader.buffer(
        frame + 0x20,
        128,
        if frame_count == 0 { 4 } else { 1 },
        FORMATTED,
    )?;
    let remap = reader.buffer(frame + 0x30, 4, profile.remap_records(), FORMATTED)?;
    let frame_scalar = reader.buffer(frame + 0x60, 1, 0x120, RAW)?;
    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity_materials = reader.buffer(scene + 0x10, 416, 2400, FORMATTED)?;
    reader.buffer(scene + 0x20, 48, 13, FORMATTED)?;
    let coefficients = reader.buffer(scene + 0x160, 60, 138, FORMATTED)?;
    reader.buffer(scene + 0x180, 100, 3000, FORMATTED)?;
    let overlay_map = reader.buffer(scene + 0x520, 256, 600, FORMATTED)?;
    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    remap.read(&mut reader, &[(0, profile.remap_records() as usize * 4)])?;
    frame_scalar.read(&mut reader, &[(0x44, 8)])?;
    state.read(&mut reader, &[(0x50, 4), (0x1f8, 4)])?;
    lighting.read(
        &mut reader,
        &[
            (0xc, 0x100),
            (0x5b4, 0x18),
            (0x5f0, 4),
            (0x620, 4),
            (0x67c, 8),
            (0x6c0, 8),
        ],
    )?;

    let entity = select_rows(
        reader.word(frame_entity.window(0x14, 4)?)?,
        WorldPaletteRow::Entity,
        20_000,
    )?;
    let entity_offset = u64::from(entity) * 48;
    let material_row = select_rows(
        reader.word(entities.window(entity_offset + 0x1c, 4)?)?,
        WorldPaletteRow::SecondaryTextureRow,
        2400,
    )?;
    let overlay_group = select_rows(
        reader.word(entities.window(entity_offset + 4, 4)?)?,
        WorldPaletteRow::Fallback,
        600,
    )?;
    let entity_material_offset = u64::from(material_row) * 416;
    let material_record =
        reader.take(entity_materials.window(entity_material_offset, 416)?, 416)?;
    let coefficient_row = select_rows(
        words::<1>(&material_record[0x164..])[0],
        WorldPaletteRow::ColorCoefficientRow,
        138,
    )?;
    require(
        words::<1>(&material_record[0x168..])[0] == 0,
        "PSA93A scene row image requires an additional resource proof",
    )?;
    coefficients.read(&mut reader, &[(u64::from(coefficient_row) * 60, 60)])?;
    let overlay_column = select_rows(
        reader.word(frame_object.window(0x48, 4)?)?,
        WorldPaletteRow::Entity,
        64,
    )?;
    require(
        overlay_column < 64,
        "PSA93A overlay column exceeds the V# row",
    )?;
    let overlay_address = overlay_map.window(
        u64::from(overlay_group) * 256 + u64::from(overlay_column) * 4,
        4,
    )?;
    require(
        select_rows(
            reader.word(overlay_address)?,
            WorldPaletteRow::DisabledOverlay,
            0,
        )? == u32::MAX,
        "PSA93A active overlay requires an additional resource proof",
    )?;

    let frame_slots = if frame_count == 1 {
        let row: [u8; 128] = reader
            .take(frame_records.window(0, 128)?, 128)?
            .try_into()
            .unwrap();
        let slots = select_frame_record(&row)?;
        require(
            slots.iter().all(|&slot| slot != 0 && slot < 131072),
            "PSA93A frame record selector returned invalid texture slots",
        )?;
        Some(slots)
    } else {
        None
    };
    let layers = reader.take(pointer(layer_lo, layer_hi & 0xffff), layer_bytes as usize)?;
    let dynamic_slots = select_dynamic(&layers, &frame_c8, &frame_d8)?;
    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let images = reader.buffer(global + 0x10, 32, 131072, FORMATTED)?;
    let samplers = reader.buffer(global, 16, 128, FORMATTED)?;
    let mut sampler_bytes = [0; 48];
    for ((slot, _), output) in SAMPLER_ROWS
        .into_iter()
        .zip(sampler_bytes.chunks_exact_mut(16))
    {
        output.copy_from_slice(&reader.take(samplers.window(slot * 16, 16)?, 16)?);
    }
    let material_bytes = reader.take(materials.window(u64::from(user[11]), 48)?, 48)?;
    let mut material_slots = [0; 12];
    for (raw, output) in material_bytes
        .chunks_exact(24)
        .zip(material_slots.chunks_exact_mut(6))
    {
        output.copy_from_slice(&select_materials(raw.try_into().unwrap(), &sampler_bytes)?);
    }

    let mut sampled = Vec::new();
    for (base, profiles) in [
        (frame, FRAME_VIEWS.as_slice()),
        (scene, SCENE_VIEWS.as_slice()),
    ] {
        for &(offset, expected) in profiles {
            let va = base + offset;
            let descriptor = TSharp(words(&reader.take(va, 32)?));
            verify_view(va, descriptor, expected)?;
            sampled.push((va, descriptor));
        }
    }
    for (slot, expected) in material_slots.into_iter().zip(profile.material_views()) {
        let va = images.window(u64::from(slot) * 32, 32)?;
        let descriptor = TSharp(words(&reader.take(va, 32)?));
        verify_view(va, descriptor, expected)?;
        sampled.push((va, descriptor));
    }
    for (slot, expected) in dynamic_slots.into_iter().zip(profile.dynamic_views()) {
        require(
            (slot == 0) == expected.is_none(),
            "PSA93A dynamic selector returned a different active texture set",
        )?;
        if let Some(expected) = expected {
            let va = images.window(u64::from(slot) * 32, 32)?;
            let descriptor = TSharp(words(&reader.take(va, 32)?));
            verify_view(va, descriptor, expected)?;
            sampled.push((va, descriptor));
        }
    }
    if let Some(slots) = frame_slots {
        for (slot, expected) in slots.into_iter().zip(profile.frame_record_views()) {
            let va = images.window(u64::from(slot) * 32, 32)?;
            let descriptor = TSharp(words(&reader.take(va, 32)?));
            verify_view(va, descriptor, expected)?;
            sampled.push((va, descriptor));
        }
    }
    sampled.sort_unstable_by_key(|(va, _)| *va);
    sampled.dedup_by_key(|(va, _)| *va);
    Ok(PixelInputClosure {
        code,
        inputs: reader.inputs,
        views: sampled,
    })
}

fn read_sampled_view(
    descriptor_va: u64,
    descriptor: TSharp,
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    let guest_base = descriptor.base_field();
    let extent = [descriptor.width(), descriptor.height()];
    let bytes = if let Ok(array) = WorldSparseTailArray::a93a(descriptor, guest_base) {
        let ranges = array.capture_ranges();
        let mut bytes = Vec::with_capacity(ranges.len() * 0x10000);
        for range in ranges {
            let offset = bytes.len();
            bytes.resize(offset + (range.end - range.start) as usize, 0);
            // The ordinary ordered reader checks each actual mip tail independently.
            read(ReadKind::Array, range.start, &mut bytes[offset..])?;
        }
        bytes
    } else {
        let (kind, size) = match (descriptor.ty(), descriptor.format()) {
            (13, _) => (
                ReadKind::Array,
                TextureUpload::standard_array_capture_bytes(descriptor.0, guest_base, extent)?,
            ),
            (10, 71) | (9, 22 | 23 | 130) => (
                ReadKind::SampledImage,
                TextureUpload::standard_uncompressed_capture_bytes(
                    descriptor.0,
                    guest_base,
                    extent,
                )?,
            ),
            (9, 56) => (ReadKind::SampledImage, 4096),
            (9, 169 | 170) => (
                ReadKind::SampledImage,
                TextureUpload::world_bc1_capture_bytes(descriptor, guest_base, extent)?,
            ),
            (9, 174 | 175 | 177 | 181 | 182) => (
                ReadKind::SampledImage,
                TextureUpload::block_compressed_capture_bytes(descriptor.0, guest_base, extent)?,
            ),
            _ => {
                return Err(format!(
                    "PSA93A texture {descriptor_va:#x} requires a checked native layout"
                ));
            }
        };
        let mut bytes = vec![0; size as usize];
        read(kind, guest_base, &mut bytes)?;
        bytes
    };
    let texture = PixelTexture {
        descriptor_va,
        guest_base,
        descriptor: descriptor.0,
        bytes,
    };
    texture.upload()?;
    Ok(texture)
}

#[cfg(test)]
mod short_capture_test {
    use super::*;
    use std::{fs, path::Path};

    fn capture(path: &Path) -> (Vec<(u64, Vec<u8>)>, Vec<u32>, [u32; 32]) {
        let mut ranges = Vec::new();
        let manifest = fs::read_to_string(path.join("manifest.txt")).unwrap();
        for line in manifest.lines() {
            let row: Vec<_> = line.split_whitespace().collect();
            if let [name, "VA", address, "size", bytes, "written", actual] = row.as_slice()
                && bytes == actual
            {
                let addr = u64::from_str_radix(address.trim_start_matches("0x"), 16).unwrap();
                let size = bytes.parse::<usize>().unwrap();
                if addr != 0 && !name.starts_with("GS_") && !name.starts_with("PS_") {
                    let contents = fs::read(path.join(name)).unwrap();
                    assert_eq!(contents.len(), size);
                    ranges.push((addr, contents));
                }
            }
        }
        let shader = fs::read(path.join("PS_a93a01d40f2ecde0.bin")).unwrap();
        let shader = shader
            .chunks_exact(4)
            .map(|buf| words::<1>(buf)[0])
            .collect();
        let regs = fs::read(path.join("shader-register-values.bin")).unwrap();
        let mut user = [0; 32];
        for register in regs.chunks_exact(8) {
            let [offset, value] = words::<2>(register);
            if (0x0c..0x2c).contains(&offset) {
                user[(offset - 0x0c) as usize] = value;
            }
        }
        (ranges, shader, user)
    }

    fn capture_read(ranges: &[(u64, Vec<u8>)], address: u64, out: &mut [u8]) -> Result<(), String> {
        let end = address.checked_add(out.len() as u64).unwrap();
        let mut found = false;
        for (base, captured) in ranges {
            if *base <= address && end <= base + captured.len() as u64 {
                let start = (address - base) as usize;
                let data = &captured[start..start + out.len()];
                if found {
                    assert_eq!(out, data, "captured ranges disagree at {address:#x}");
                } else {
                    out.copy_from_slice(data);
                    found = true;
                }
            }
        }
        if !found {
            Err(format!("missing original {address:#x}+{:#x}", out.len()))
        } else {
            Ok(())
        }
    }

    fn select_materials_cpu(row: &[u8; 24], samplers: &[u8; 48]) -> Result<[u32; 6], String> {
        for ((_, original), block) in SAMPLER_ROWS.iter().zip(samplers.chunks_exact(16)) {
            assert_eq!(&words::<4>(block), original);
        }
        let result = words::<6>(row);
        assert!(result.iter().all(|&slot| slot < 131072));
        Ok(result)
    }

    fn select_row_cpu(word: u32, role: WorldPaletteRow, limit: u32) -> Result<u32, String> {
        let row = match role {
            WorldPaletteRow::Entity | WorldPaletteRow::ColorCoefficientRow => word,
            WorldPaletteRow::SecondaryTextureRow => word >> 16,
            WorldPaletteRow::Fallback => word & 0xffff,
            WorldPaletteRow::DisabledOverlay if word == u32::MAX => return Ok(word),
            _ => panic!("unhandled test selector role"),
        };
        assert!(row < limit);
        Ok(row)
    }

    #[test]
    #[ignore = "requires the original IYVQ4W +02fb draw capture"]
    fn original_short_capture_reaches_the_missing_sampled_bc5_prefix() {
        let path = std::env::var("PSA93A_SHORT_DRAW").unwrap();
        let (ranges, shader, user) = capture(Path::new(&path));
        let read = |_: ReadKind, address, out: &mut [u8]| capture_read(&ranges, address, out);
        let dyn_sel = |layers: &[u8], c8: &[u8; 0x30], d8: &[u8; 0x30]| {
            assert_eq!(layers.len(), 0x28);
            assert_eq!(
                words::<10>(layers),
                [
                    0, 0, 0x00300028, 0x00200028, 0x005c0028, 0x00400028, 0x00300028, 0x00e00028,
                    0x00280000, 0x00400028
                ]
            );
            assert_eq!(*c8, [0; 0x30]);
            assert_eq!(words::<1>(&d8[8..])[0], 0x00ff4000);
            assert_eq!(words::<1>(&d8[0x20..])[0], 0);
            let mut slots = [0; 25];
            slots[..3].copy_from_slice(&words::<3>(&d8[0x24..]));
            assert_eq!(slots[..3], [0x17; 3]);
            Ok(slots)
        };
        let mut select = select_materials_cpu;
        let mut rows = select_row_cpu;
        let mut dyn_sel = dyn_sel;
        let mut disabled_frame_record = |_: &[u8; 128]| -> Result<[u32; 5], String> {
            Err("zero frame count must not read the frame table".into())
        };
        let plan = validate_pixel(
            &shader,
            &user,
            read,
            &mut select,
            &mut rows,
            &mut dyn_sel,
            &mut disabled_frame_record,
        );
        if path.contains("IYVQ4W") {
            assert_eq!(
                plan.err().unwrap(),
                "missing original 0x8046020a000+0x16000"
            );
        } else {
            let plan =
                plan.unwrap_or_else(|err| panic!("original positive fixture rejected: {err}"));
            let bc5 = plan
                .textures
                .iter()
                .find(|texture| {
                    let view = TSharp(texture.descriptor);
                    view.format() == 177 && view.base_level() == 1 && view.last_level() == 7
                })
                .expect("missing selected BC5");
            assert_eq!(bc5.bytes.len(), 0x16000);
            let mut expected = vec![0; bc5.bytes.len()];
            read(ReadKind::SampledImage, bc5.guest_base, &mut expected).unwrap();
            assert_eq!(bc5.bytes, expected);
            println!(
                "original positive: {} scalar windows, {} textures, exact BC5 {:#x}+{:#x}",
                plan.inputs.len(),
                plan.textures.len(),
                bc5.guest_base,
                bc5.bytes.len()
            );
            return;
        }

        // Independently validate every texture present, including slots with V#
        // addresses that sort after the intentionally absent material.
        for file in fs::read_dir(&path).unwrap() {
            let name = file.unwrap().file_name().into_string().unwrap();
            let Some(role) = name.strip_suffix("-tsharp.bin") else {
                continue;
            };
            if !role.starts_with("gx-world-ps-")
                && !role.starts_with("gx-world-frame-")
                && !role.starts_with("gx-world-scene-")
            {
                continue;
            }
            let view = TSharp(words::<8>(&fs::read(Path::new(&path).join(&name)).unwrap()));
            let base = view.base_field();
            let size = [view.width(), view.height()];
            let required = match (view.ty(), view.format()) {
                (13, _) => TextureUpload::standard_array_capture_bytes(view.0, base, size),
                (10, 71) => TextureUpload::standard_uncompressed_capture_bytes(view.0, base, size),
                (9, 56) => Ok(4096),
                (9, 169 | 170) => TextureUpload::world_bc1_capture_bytes(view, base, size),
                (9, 175 | 177 | 181) => {
                    TextureUpload::block_compressed_capture_bytes(view.0, base, size)
                }
                _ => continue,
            }
            .unwrap();
            let mut bytes = vec![0; required as usize];
            match read(ReadKind::Ordinary, base, &mut bytes) {
                Ok(()) => {
                    PixelTexture {
                        descriptor_va: 0,
                        guest_base: base,
                        descriptor: view.0,
                        bytes,
                    }
                    .upload()
                    .unwrap();
                    println!("{role}: {required:#x} original bytes validated");
                }
                Err(err) => assert_eq!(err, "missing original 0x8046020a000+0x16000"),
            }
        }
    }

    #[test]
    #[ignore = "requires the original C61L6L +0c9f draw capture"]
    fn original_active_capture_proves_slots_and_reads_each_resident_array_tail() {
        let path = std::env::var("PSA93A_ACTIVE_DRAW").unwrap();
        let (ranges, shader, user) = capture(Path::new(&path));
        let read = |address, out: &mut [u8]| capture_read(&ranges, address, out);
        let select_dynamic = |layers: &[u8], c8: &[u8; 0x30], d8: &[u8; 0x30]| {
            assert_eq!(layers.len(), 0x344);
            assert_eq!(
                words::<10>(layers),
                [
                    0, 0, 0x00300028, 0x10200028, 0x105c0048, 0x004000a4, 0x003000a4, 0x30e000a4,
                    0x03440070, 0x00400344,
                ]
            );
            assert_eq!(words::<1>(&d8[8..])[0], 0x00ff6000);
            assert_eq!(words::<1>(&d8[0x20..])[0], 0);
            let mut slots = [0; 25];
            slots[..3].copy_from_slice(&words::<3>(&d8[0x24..]));
            slots[3] = words::<1>(c8)[0];
            slots[4] = words::<1>(&c8[8..])[0];
            slots[5] = words::<1>(&layers[0x28..])[0];
            slots[6..10].copy_from_slice(&words::<4>(&layers[0x90..]));
            for row in 0..3 {
                slots[10 + 4 * row..14 + 4 * row]
                    .copy_from_slice(&words::<4>(&layers[0xa4 + row * 0xe0..]));
            }
            assert_eq!(
                slots,
                [
                    0x80fc, 0x810d, 0x80e3, 0x1ce, 0x1cf, 0x923d, 0x81b3, 0x8196, 0, 0, 0x8cf4,
                    0x8ccf, 0, 0, 0x81b2, 0x81c6, 0, 0, 0x81b2, 0x81c6, 0, 0, 0, 0, 0
                ]
            );
            Ok(slots)
        };
        let mut selector = select_dynamic;
        let closure = validate_inputs(
            &shader,
            &user,
            read,
            &mut select_materials_cpu,
            &mut select_row_cpu,
            &mut selector,
            &mut |_: &[u8; 128]| Err("zero frame count must not read the frame table".into()),
        )
        .unwrap();
        assert!(
            closure
                .inputs
                .iter()
                .any(|(address, data)| *address == 0x104fa579e0 && data.len() == 0x240)
        );
        assert_eq!(closure.views.len(), 30);
        let mut missing = Vec::new();
        let mut sparse_ranges = Vec::new();
        let mut captured = 0;
        let mut sampled_bytes = 0;
        let mut array_bytes = 0;
        let mut reader = |kind: ReadKind, address, out: &mut [u8]| {
            match kind {
                ReadKind::Array => {
                    array_bytes += out.len();
                    if out.len() == 0x10000 {
                        sparse_ranges.push(address);
                    }
                }
                ReadKind::SampledImage => sampled_bytes += out.len(),
                ReadKind::Ordinary => unreachable!(),
            }
            capture_read(&ranges, address, out)
        };
        for (va, view) in closure.views {
            match read_sampled_view(va, view, &mut reader) {
                Ok(_) => captured += 1,
                Err(error) => missing.push((view.base_field(), error)),
            }
        }
        assert_eq!(
            sparse_ranges,
            [
                0x805e4e00000,
                0x805e4e60000,
                0x805e4ec0000,
                0x805e5300000,
                0x805e5330000,
                0x805e5600000,
                0x805e5660000
            ]
        );
        assert_eq!(captured + missing.len(), 30);
        assert!(
            missing.iter().all(|(va, error)| {
                [0x805e39ba000, 0x805e3fe0000].contains(va)
                    && error.starts_with("missing original ")
            }),
            "unexpected closure failure: {missing:?}"
        );
        assert_eq!(missing.len(), 2);
        assert!(sampled_bytes <= crate::guest_world_mrt::MAX_A93A_SAMPLED_BYTES);
        assert!(array_bytes <= crate::guest_world_mrt::MAX_ARRAY_CAPTURE_BYTES);
        println!(
            "{captured} original sampled views validated, read budgets {sampled_bytes:#x} sampled/{array_bytes:#x} array, two capture gaps {missing:?}"
        );
    }
}
