//! Bounded pixel inputs for the original PS3716 and PS112B six-target draws.

#[path = "pixel_3716_lower.rs"]
mod lowering;
#[path = "pixel_112b_lower.rs"]
mod lowering_112b;

use super::{
    FORMATTED, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, pointer, require,
    valid_range, words,
};
use crate::{
    guest_texture::{TextureUpload, WorldSparseTailArray},
    tile::{self, Layout},
};

pub(in crate::guest_world_mrt) use lowering::SOURCE_DWORDS;
pub(in crate::guest_world_mrt) use lowering_112b::SOURCE_DWORDS as PS112B_SOURCE_DWORDS;

const RECORD_BYTES: usize = 0xf00;
const CHILD_BYTES: usize = 0x30;
const TEXTURE_SLOTS: usize = 61;
const TEXTURE_COUNT: u32 = 0x2_0000;
const SAMPLERS: [(u32, [u32; 4]); 4] = [
    (0, [0, 0x00ff_f000, 0x0a50_0000, 0]),
    (0x4b, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x50, [0x7b6, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x52, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
];

/// Indices match the native AMD lookup kernel.
#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Lookup {
    SceneRecord,
    Entity,
    Overlay,
    EntityMaterial,
    Material,
}

pub trait GpuSelection {
    /// Returns a byte offset into the admitted typed V# with the given byte length.
    fn lookup(&mut self, role: Lookup, fields: [u32; 2], bound: u32) -> Result<u32, String>;

    /// Checks the skipped PS branches and returns the bounded image slots.
    /// The first five outputs are three record textures, the material key and
    /// the default null slot. Each of the eight following groups contains three
    /// detail and four material texture fields, in shader record order.
    fn textures(
        &mut self,
        row: &[u8; RECORD_BYTES],
        child: &[u8; CHILD_BYTES],
        frame_control: u32,
        material: [u8; 4],
        texture_count: u32,
    ) -> Result<[u32; TEXTURE_SLOTS], String>;

    /// Proves the three sampled array slots when the original controls enable them.
    fn textures_112b(
        &mut self,
        row: &[u8; RECORD_BYTES],
        child: &[u8; CHILD_BYTES],
        frame_control: u32,
        material: [u8; 4],
        texture_count: u32,
    ) -> Result<([u32; TEXTURE_SLOTS], Option<[u32; 3]>), String>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Ps3716,
    Ps112b,
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn GpuSelection,
) -> Result<PixelPlan, String> {
    validate_variant(text, user, read, select, Variant::Ps3716)
}

pub(in crate::guest_world_mrt) fn validate_pixel_112b(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn GpuSelection,
) -> Result<PixelPlan, String> {
    validate_variant(text, user, read, select, Variant::Ps112b)
}

fn validate_variant(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn GpuSelection,
    variant: Variant,
) -> Result<PixelPlan, String> {
    let code = match variant {
        Variant::Ps3716 => lowering::lower_pixel(text),
        Variant::Ps112b => lowering_112b::lower_pixel(text),
    }?;
    let shader = match variant {
        Variant::Ps3716 => "PS3716",
        Variant::Ps112b => "PS112B",
    };
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, bytes) in [
        (global, 0x20),
        (scene, 0x10d0),
        (frame, 0x70),
        (draw_root, 8),
    ] {
        valid_range(base, bytes, 8)?;
    }
    let mut reader = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
    };
    reader.take(scene, 0x10d0)?;
    reader.take(frame, 0x70)?;
    let draw = reader.pointer(draw_root)?;
    reader.take(draw, 0x88)?;

    let frame_object = reader.buffer(frame, 1, 0x80, RAW)?;
    let frame_entity = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    let frame_coefficients = reader.buffer(frame + 0x40, 1, 0x120, RAW)?;
    let frame_control = reader.word(frame_entity.window(0x18, 4)?)?;
    let entity_id = reader.word(frame_entity.window(0x14, 4)?)?;
    let overlay_column = reader.word(frame_object.window(0x48, 4)?)?;
    frame_coefficients.read(&mut reader, &[(0, 0x120)])?;
    let child_address = reader.pointer(frame + 0x68)?;
    let child: [u8; CHILD_BYTES] = reader.take(child_address, CHILD_BYTES)?.try_into().unwrap();
    let variant_table = reader.buffer(scene + 0x140, 1, 0x4b_0000, RAW)?;
    let row_offset = select.lookup(
        Lookup::SceneRecord,
        [words::<1>(&child[0x1c..])[0], 0],
        variant_table.bytes as u32,
    )?;
    let row: [u8; RECORD_BYTES] = reader
        .take(
            variant_table.window(u64::from(row_offset), RECORD_BYTES as u64)?,
            RECORD_BYTES,
        )?
        .try_into()
        .unwrap();

    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity_offset = select.lookup(Lookup::Entity, [entity_id, 0], entities.bytes as u32)?;
    let entity = reader.take(entities.window(u64::from(entity_offset), 48)?, 48)?;
    let overlay = reader.buffer(scene + 0x520, 256, 600, FORMATTED)?;
    let overlay_offset = select.lookup(
        Lookup::Overlay,
        [words::<1>(&entity[4..])[0], overlay_column],
        overlay.bytes as u32,
    )?;
    require(
        reader.word(overlay.window(u64::from(overlay_offset), 4)?)? == u32::MAX,
        "PS3716 overlay differs from the checked disabled route",
    )?;
    let entity_materials = reader.buffer(scene + 0x10, 0x1a0, 2400, FORMATTED)?;
    let entity_material = select.lookup(
        Lookup::EntityMaterial,
        [words::<1>(&entity[0x1c..])[0], 0],
        entity_materials.bytes as u32,
    )?;
    entity_materials.read(&mut reader, &[(u64::from(entity_material), 0x1a0)])?;

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(&mut reader, &[(0, 0x218)])?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    let lighting_words = reader.take(lighting.window(0, 0x718)?, 0x718)?;
    // The alternate S_256B inline view is only fetched for this equality.
    require(
        words::<1>(&lighting_words[0x714..])[0] != entity_id,
        "PS3716 scene image selection differs from the checked route",
    )?;

    let images = reader.buffer(global + 0x10, 32, TEXTURE_COUNT, FORMATTED)?;
    let samplers = reader.buffer(global, 16, 128, FORMATTED)?;
    for (slot, expected) in SAMPLERS {
        let va = samplers.window(u64::from(slot) * 16, 16)?;
        require(
            words::<4>(&reader.take(va, 16)?) == expected,
            "PS3716 sampler differs from the checked native controls",
        )?;
    }
    let materials = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let material_offset = select.lookup(Lookup::Material, [user[11], 0], materials.bytes as u32)?;
    let material = reader
        .take(materials.window(u64::from(material_offset), 4)?, 4)?
        .try_into()
        .unwrap();
    let (slots, array_slots) =
        select.textures_112b(&row, &child, frame_control, material, TEXTURE_COUNT)?;
    let mut arrays = Vec::new();
    if let Some(slots) = array_slots {
        // The shader clamps the sampled indices to 0..63, then loads DWORD
        // records at i and 64 + (i >> 1). The data in those records is numeric
        // blend input and does not select another buffer or texture.
        let blend = reader.buffer(frame + 0x20, 4, 96, FORMATTED)?;
        blend.read(&mut reader, &[(0, 384)])?;
        for slot in slots {
            let va = images.window(u64::from(slot) * 32, 32)?;
            arrays.push((va, words::<8>(&reader.take(va, 32)?)));
        }
    }
    let mut addresses = slots
        .into_iter()
        .map(|slot| images.window(u64::from(slot) * 32, 32).map(|va| (va, true)))
        .collect::<Result<Vec<_>, _>>()?;
    addresses.extend(
        [0x770, 0x7f0, 0x950, 0xb30, 0xc10, 0xe30, 0xf50, 0x10b0]
            .map(|offset| (scene + offset, false)),
    );
    addresses.sort_unstable();
    addresses.dedup();
    let views = addresses
        .into_iter()
        .map(|(va, table)| Ok((va, table, words::<8>(&reader.take(va, 32)?))))
        .collect::<Result<Vec<_>, String>>()?;
    let Reader { inputs, .. } = reader;
    let mut textures = Vec::with_capacity(views.len());
    for (va, table, descriptor) in views {
        let texture = capture_texture(variant, va, table, descriptor, &mut read)
            .map_err(|error| format!("{shader} T# at {va:#x}: {error}"))?;
        textures.push(texture);
    }
    for (ordinal, (va, descriptor)) in arrays.into_iter().enumerate() {
        let texture = capture_material_array(variant, ordinal, va, descriptor, &mut read)
            .map_err(|error| format!("{shader} array T# at {va:#x}: {error}"))?;
        textures.push(texture);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

fn capture_texture(
    variant: Variant,
    descriptor_va: u64,
    table: bool,
    descriptor: [u32; 8],
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    if table && descriptor == [0; 8] {
        return Ok(PixelTexture {
            descriptor_va,
            descriptor,
            guest_base: 0,
            bytes: Vec::new(),
        });
    }
    let view = TSharp(descriptor);
    let extent = [view.width(), view.height()];
    let levels = [view.base_level(), view.last_level(), view.max_mip()];
    let shape = (
        view.format(),
        view.tile_mode(),
        extent,
        levels,
        view.dst_sel(),
    );
    let additional_112b = variant == Variant::Ps112b
        && table
        && matches!(
            shape,
            (169 | 181, tile::S_4KB, [512, 512], [3, 7, 7], 0xfac)
                | (169, tile::S_4KB, [1024, 1024], [3, 8, 8], 0xfac)
                | (177, tile::S_4KB, [512, 512], [3, 7, 7], 0x22c)
                | (181, tile::S_4KB, [256, 256], [0 | 1, 6, 6], 0xfac)
                | (181, tile::S_4KB, [256, 256], [1, 8, 8], 0xfac)
        );
    require(
        view.ty() == 9
            && descriptor[6..] == [0; 2]
            && (additional_112b
                || match (table, shape) {
                    (true, (56, tile::S_4KB, [1, 1], [0, 0, 0], 0xfac))
                    | (true, (169, tile::S_4KB, [4, 4], [0, 0, 0], 0xfac))
                    | (true, (169, tile::S_4KB, [128, 128], [0, 5, 5], 0xfac))
                    | (true, (169, tile::S_4KB, [256, 256], [0 | 1, 6, 6], 0xfac))
                    | (_, (169, tile::S_4KB, [512, 512], [0, 7, 7], 0xfac))
                    | (true, (177, tile::S_4KB, [512, 256], [3, 6, 6], 0x22c))
                    | (true, (181, tile::S_4KB, [256, 128], [1, 5, 5], 0xfac))
                    | (true, (181, tile::S_4KB, [512, 256], [3, 6, 6], 0xfac))
                    | (false, (56, tile::R_X_64KB, [256, 256], [0, 0, 0], 0xfac))
                    | (false, (175, tile::S_4KB, [8, 4], [0, 0, 0], 0x204))
                    | (false, (175, tile::S_4KB, [4, 4], [0, 2, 2], 0x204))
                    | (false, (181, tile::S_4KB, [1024, 1024], [0, 10, 10], 0xfac))
                    | (false, (169 | 181, tile::S_4KB, [2048, 128], [0, 5, 5], 0xfac)) => true,
                    _ => false,
                }),
        "image format, tile mode, dimensions or mip levels differ from the checked view",
    )?;
    let base = if view.tile_mode() == tile::R_X_64KB {
        view.base_field() & !0xffff
    } else {
        view.base_field()
    };
    let bytes = match view.format() {
        56 => {
            TextureUpload::validate_rgba8_layout(descriptor, base, extent)?;
            let format = tile::format(view.format()).ok_or("missing PS3716 RGBA8 tiled format")?;
            Layout::new(&view.surface(format, 1, 1)?)?.total_size
        }
        169 => TextureUpload::world_bc1_capture_bytes(view, base, extent)?,
        _ => TextureUpload::block_compressed_capture_bytes(descriptor, base, extent)?,
    };
    let mut texture = PixelTexture {
        descriptor_va,
        descriptor,
        guest_base: base,
        bytes: vec![0; bytes as usize],
    };
    read(ReadKind::SampledImage, base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}

fn capture_material_array(
    variant: Variant,
    ordinal: usize,
    descriptor_va: u64,
    descriptor: [u32; 8],
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    let view = TSharp(descriptor);
    let extent = [view.width(), view.height()];
    require(
        match (ordinal, view.format(), extent, view.depth()) {
            (0, 169, [512, 512], 0) | (1, 56, [128, 128], 0) | (2, 177, [512, 512], 1) => true,
            (1, 56, [256, 256], 0) => variant == Variant::Ps112b,
            _ => false,
        },
        "array role differs from the checked layout",
    )?;
    let guest_base = view.base_field();
    let bytes = if variant == Variant::Ps112b && ordinal == 2 && view.base_level() != 0 {
        let array = WorldSparseTailArray::ps112b(view, guest_base)?;
        let mut bytes = Vec::new();
        for span in array.capture_ranges() {
            let start = bytes.len();
            bytes.resize(start + (span.end - span.start) as usize, 0);
            read(ReadKind::Array, span.start, &mut bytes[start..])?;
        }
        bytes
    } else {
        let size = TextureUpload::standard_array_capture_bytes(descriptor, guest_base, extent)?;
        let mut bytes = vec![0; size as usize];
        read(ReadKind::Array, guest_base, &mut bytes)?;
        bytes
    };
    let texture = PixelTexture {
        descriptor_va,
        descriptor,
        guest_base,
        bytes,
    };
    texture.upload()?;
    Ok(texture)
}
