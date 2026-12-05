//! Original PSFE36 pixel closure for the ordered GSBB19 six-target draw.

use super::{
    FORMATTED, PixelPlan, PixelTexture, RAW, ReadKind, Reader, TSharp, pointer, ps3716::Lookup,
    rdna2, require, valid_range, words,
};
use crate::{
    guest_texture::TextureUpload,
    tile::{self, Layout},
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 3348;
const TEXTURE_COUNT: u32 = 0x2_0000;
const MATERIAL_BYTES: usize = 0x24;
const CHILD_BYTES: usize = 0x30;
const LAYER_BYTES: usize = 0x80;

pub trait Fe36GpuSelection {
    /// Returns the byte offset in the authenticated V# for an existing PS3716 lookup operation.
    fn lookup(&mut self, role: Lookup, fields: [u32; 2], bound: u32) -> Result<u32, String>;

    /// Checks the inactive frame-array branch and the sampled material and layer IDs.
    ///
    /// Require child word +0x20 to be zero and byte 9 to be zero. The single layer
    /// must have bit 0 of its +0x78 flags set. Each selected ID is nonzero and
    /// less than texture_count. Return full U32 fields in shader-record order:
    /// material [0,4,8,0xc,0x10,0x14,0x18,0x1c], layer [0xc,0x1c,0x20,0x60,0x7c].
    fn textures(
        &mut self,
        material: &[u8; MATERIAL_BYTES],
        child: &[u8; CHILD_BYTES],
        layer: &[u8; LAYER_BYTES],
        texture_count: u32,
    ) -> Result<[u32; 13], String>;
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Fe36GpuSelection,
) -> Result<PixelPlan, String> {
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, bytes) in [
        (global, 0x20),
        (scene, 0xb50),
        (frame, 0xa8),
        (draw_root, 8),
    ] {
        valid_range(base, bytes, 8)?;
    }
    let mut reader = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
    };
    let samplers = reader.buffer(global, 16, 128, FORMATTED)?;
    let sampler_bytes = reader.take(samplers.window(0, 128 * 16)?, 128 * 16)?;
    let code = rdna2::lower_fe36(text, &sampler_bytes)?.code;

    reader.take(scene, 0xb50)?;
    reader.take(frame, 0xa8)?;
    let draw = reader.pointer(draw_root)?;
    let draw_constants = reader.take(draw, 0xfc)?;
    // A negative override selects the original three two-bit fields in both cases.
    // Those layer indices fit the captured 64-element lighting lookup.
    let override_layer = f32::from_bits(words::<1>(&draw_constants[0xe4..])[0]);
    require(
        override_layer.is_finite() && override_layer < 0.0,
        "PSFE36 array layer override differs from the checked six-bit lookup",
    )?;
    let matrix = reader.pointer(frame + 0x90)?;
    reader.take(matrix + 0xa0, 16)?;

    let frame_object = reader.buffer(frame, 1, 0x80, RAW)?;
    let frame_entity = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    let scale = reader.buffer(frame + 0x50, 1, 0x120, RAW)?;
    scale.read(&mut reader, &[(0x44, 8)])?;
    let entity_id = reader.word(frame_entity.window(0x14, 4)?)?;
    let overlay_column = reader.word(frame_object.window(0x48, 4)?)?;
    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity_offset = select.lookup(Lookup::Entity, [entity_id, 0], entities.bytes as u32)?;
    let entity = reader.take(entities.window(u64::from(entity_offset), 48)?, 48)?;

    let overlay = reader.buffer(scene + 0x520, 256, 600, FORMATTED)?;
    let overlay_offset = select.lookup(
        Lookup::Overlay,
        [words::<1>(&entity[4..])[0], overlay_column],
        overlay.bytes as u32,
    )?;
    let overlay_index = reader.word(overlay.window(u64::from(overlay_offset), 4)?)?;
    require(
        overlay_index == u32::MAX,
        "PSFE36 overlay differs from the checked disabled route",
    )?;

    let entity_materials = reader.buffer(scene + 0x10, 0x1a0, 2400, FORMATTED)?;
    let entity_material = select.lookup(
        Lookup::EntityMaterial,
        [words::<1>(&entity[0x1c..])[0], 0],
        entity_materials.bytes as u32,
    )?;
    entity_materials.read(&mut reader, &[(u64::from(entity_material), 0x1a0)])?;

    let control = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    control.read(&mut reader, &[(0, 0x1fc)])?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(&mut reader, &[(0, 0x6c8)])?;

    let material_table = reader.buffer(scene + 0x560, 1, 0x0ae0_0000, RAW)?;
    let mut material = [0; MATERIAL_BYTES];
    let material_address = material_table.window(u64::from(user[11]), MATERIAL_BYTES as u64)?;
    material.copy_from_slice(&reader.take(material_address, MATERIAL_BYTES)?);
    let child_pointer = reader.pointer(frame + 0xa0)?;
    let mut child = [0; CHILD_BYTES];
    child.copy_from_slice(&reader.take(child_pointer, CHILD_BYTES)?);
    let layer_count = reader.pointer(frame + 0x98)?;
    require(
        reader.word(layer_count)? == 1,
        "PSFE36 layer count differs from the checked route",
    )?;
    let layers = reader.buffer(frame + 0x20, LAYER_BYTES as u32, 1, FORMATTED)?;
    let mut layer = [0; LAYER_BYTES];
    layer.copy_from_slice(&reader.take(layers.window(0, LAYER_BYTES as u64)?, LAYER_BYTES)?);
    let sampled_slots = select.textures(&material, &child, &layer, TEXTURE_COUNT)?;
    let texture_table = reader.buffer(global + 0x10, 32, TEXTURE_COUNT, FORMATTED)?;

    let mut descriptors = Vec::new();
    for (role, va) in [
        (Role::Frame, frame + 0x70),
        (Role::SceneNormal, scene + 0x950),
        (Role::SceneMask, scene + 0xb30),
    ] {
        descriptors.push((role, va, words(&reader.take(va, 32)?)));
    }
    let roles = [
        Role::MaterialColor,
        Role::MaterialBc7,
        Role::ArrayRg,
        Role::ArrayRgba,
        Role::MaterialMask,
        Role::Frame,
        Role::MaterialMask,
        Role::MaterialSmall,
        Role::LayerSmall,
        Role::MaterialBc7,
        Role::LayerSmall,
        Role::MaterialBc7,
        Role::LayerSmall,
    ];
    for (slot, role) in sampled_slots.into_iter().zip(roles) {
        require(
            slot != 0 && slot < TEXTURE_COUNT,
            "PSFE36 image slot exceeds the admitted table",
        )?;
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        descriptors.push((role, va, words(&reader.take(va, 32)?)));
    }
    let Reader { inputs, .. } = reader;
    let mut textures: Vec<PixelTexture> = Vec::with_capacity(descriptors.len());
    for (role, va, descriptor) in descriptors {
        check_texture(role, descriptor)
            .map_err(|error| format!("PSFE36 texture at {va:#x}: {error}"))?;
        if !textures.iter().any(|texture| texture.descriptor_va == va) {
            textures.push(
                capture_texture(va, descriptor, &mut read)
                    .map_err(|error| format!("PSFE36 texture at {va:#x}: {error}"))?,
            );
        }
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

#[derive(Clone, Copy)]
enum Role {
    Frame,
    SceneNormal,
    SceneMask,
    MaterialColor,
    MaterialBc7,
    ArrayRg,
    ArrayRgba,
    MaterialMask,
    MaterialSmall,
    LayerSmall,
}

fn check_texture(role: Role, descriptor: [u32; 8]) -> Result<(), String> {
    let view = TSharp(descriptor);
    let extent = [view.width(), view.height()];
    let levels = [view.base_level(), view.last_level(), view.max_mip()];
    require(
        descriptor[6..] == [0; 2],
        "PSFE36 sampled image has metadata",
    )?;
    let shape = (
        view.ty(),
        view.format(),
        view.tile_mode(),
        extent,
        levels,
        view.depth(),
        view.dst_sel(),
    );
    require(
        matches!(
            (role, shape),
            (
                Role::Frame,
                (9, 56, tile::S_4KB, [1, 1], [0, 0, 0], 0, 0xfac)
            ) | (
                Role::SceneNormal,
                (9, 181, tile::S_4KB, [1024, 1024], [0, 10, 10], 0, 0xfac)
            ) | (
                Role::SceneMask,
                (9, 169, tile::S_4KB, [512, 512], [0, 7, 7], 0, 0xfac)
            ) | (
                Role::MaterialColor,
                (9, 170, tile::S_4KB, [512, 512], [3, 7, 7], 0, 0xfac)
            ) | (
                Role::MaterialBc7,
                (9, 181, tile::S_4KB, [512, 512], [3, 7, 7], 0, 0xfac)
            ) | (
                Role::ArrayRg,
                (13, 177, tile::S_64KB, [256, 256], [0, 8, 8], 47, 0x22c)
            ) | (
                Role::ArrayRgba,
                (13, 181, tile::S_64KB, [256, 256], [0, 8, 8], 47, 0xfac)
            ) | (
                Role::MaterialMask,
                (9, 169, tile::S_4KB, [512, 512], [3, 7, 7], 0, 0xfac)
            ) | (
                Role::MaterialSmall,
                (9, 169, tile::S_4KB, [4, 4], [0, 0, 0], 0, 0xfac)
            ) | (
                Role::LayerSmall,
                (9, 181, tile::S_4KB, [128, 128], [1, 5, 5], 0, 0xfac)
            )
        ),
        "image format, tile mode, dimensions or levels differ from its checked PSFE36 role",
    )
}

fn capture_texture(
    descriptor_va: u64,
    descriptor: [u32; 8],
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    let view = TSharp(descriptor);
    let guest_base = view.base_field();
    let extent = [view.width(), view.height()];
    let array = view.ty() == 13;
    let size = match (array, view.format()) {
        (true, _) => TextureUpload::standard_array_capture_bytes(descriptor, guest_base, extent)?,
        (false, 56) => {
            TextureUpload::validate_rgba8_layout(descriptor, guest_base, extent)?;
            let format = tile::format(56).ok_or("PSFE36 sampled format unavailable")?;
            Layout::new(&view.surface(format, 1, 1)?)?.total_size
        }
        (false, 169 | 170) => TextureUpload::world_bc1_capture_bytes(view, guest_base, extent)?,
        (false, _) => {
            TextureUpload::block_compressed_capture_bytes(descriptor, guest_base, extent)?
        }
    };
    let mut texture = PixelTexture {
        descriptor_va,
        guest_base,
        descriptor,
        bytes: vec![0; size as usize],
    };
    let kind = if array {
        ReadKind::Array
    } else {
        ReadKind::SampledImage
    };
    valid_range(guest_base, size, 0x1000)?;
    read(kind, guest_base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}
