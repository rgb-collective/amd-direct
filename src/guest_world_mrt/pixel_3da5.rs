//! Original sampled inputs for the wind-deformed world pixel shaders.

#[path = "pixel_3da5_lower.rs"]
mod lowering;

use super::{
    FORMATTED, ImageRole, PixelPlan, RAW, ReadKind, Reader, describe_texture, pointer, require,
    valid_range, words,
};

pub(in crate::guest_world_mrt) const SOURCE_DWORDS: usize = 1328;
const TEXTURE_COUNT: u32 = 0x2_0000;

#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Ps3da5Lookup {
    /// Bounds the full entity ID to a 48-byte scene record.
    Entity,
    /// Uses the low sixteen bits of entity record word +0x24 to select a 76-byte row.
    VolumeList,
    /// Proves that the flags or selected row's zero count suppress all volume leaf reads.
    EmptyVolume,
}

pub struct Ps3da5TextureSelection {
    pub material: [u32; 5],
    pub shadow_e70: bool,
    pub array: bool,
}

pub trait Ps3da5GpuSelection {
    /// Returns a checked V# byte offset, or zero after confirming EmptyVolume.
    fn lookup(&mut self, role: Ps3da5Lookup, fields: [u32; 3], bound: u32) -> Result<u32, String>;

    /// Returns the active material slots [0,4,c,10,14]. A skipped array uses slot zero.
    /// Controls hold original draw words +d8, +dc, +e8 followed by scene state word +214.
    /// The gradient branch is outside the checked profile.
    fn textures(
        &mut self,
        material: &[u8; 24],
        controls: [u32; 4],
        texture_count: u32,
    ) -> Result<Ps3da5TextureSelection, String>;

    /// Select textures and prove the layer range when B402 or 99F7 samples the array.
    /// Inputs are the shader profile's direct layer and high packed-layer words.
    fn textures_b402(
        &mut self,
        _material: &[u8; 24],
        _controls: [u32; 4],
        _layer: [u32; 2],
        _texture_count: u32,
    ) -> Result<Ps3da5TextureSelection, String> {
        Err("world pixel shader requires the Radeon texture-array layer proof".into())
    }
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Ps3da5GpuSelection,
) -> Result<PixelPlan, String> {
    validate_profile(lowering::Profile::Ps3da5, text, user, read, select)
}

pub(in crate::guest_world_mrt) fn validate_pixel_99f7(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Ps3da5GpuSelection,
) -> Result<PixelPlan, String> {
    validate_profile(lowering::Profile::Ps99f7, text, user, read, select)
}

pub(in crate::guest_world_mrt) fn validate_pixel_b402(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Ps3da5GpuSelection,
) -> Result<PixelPlan, String> {
    validate_profile(lowering::Profile::PsB402, text, user, read, select)
}

fn validate_profile(
    profile: lowering::Profile,
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Ps3da5GpuSelection,
) -> Result<PixelPlan, String> {
    let [control_offset, entity_offset, lighting_offset, frame_offset] = profile.local_offsets();
    let draw_shift = profile.draw_shift();
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let local = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x20),
        (scene, 0xeb0),
        (local, frame_offset + 8),
        (draw_root, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
    };
    let samplers = reader.buffer(global, 16, 128, FORMATTED)?;
    let mut sampler_words = [[0; 4]; 4];
    for (entry, slot) in sampler_words.iter_mut().zip([0x42, 0x43, 0x4b, 0x52]) {
        *entry = words(&reader.take(samplers.window(slot * 16, 16)?, 16)?);
    }
    let code = lowering::lower_pixel(profile, text, &sampler_words)?;

    let local_mode = reader.buffer(local + control_offset, 1, 0x80, RAW)?;
    local_mode.read(&mut reader, &[(0x20, 4)])?;
    let local_entity = reader.buffer(local + entity_offset, 1, 0x44, RAW)?;
    let local_values = reader.take(local_entity.window(0, 24)?, 24)?;
    let local_lighting = reader.buffer(local + lighting_offset, 1, 0x120, RAW)?;
    local_lighting.read(&mut reader, &[(0x10, 68)])?;
    let frame = reader.pointer(local + frame_offset)?;
    reader.take(frame + 0xc0, 16)?;
    let draw = reader.pointer(draw_root)?;
    // PSB402 keeps its child load at +0x20 while shifting the material controls.
    let draw_constants = reader.take(draw + 0x20, 0x11c - 0x20 + draw_shift)?;

    let scene_controls = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    let state = reader.take(scene_controls.window(0x94, 0x228 - 0x94)?, 0x228 - 0x94)?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    lighting.read(
        &mut reader,
        &[(0x130, 24), (0x5f0, 4), (0x620, 4), (0x6c0, 8)],
    )?;

    let entity_id = words::<1>(&local_values[0x14..])[0];
    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity = select.lookup(
        Ps3da5Lookup::Entity,
        [entity_id, 0, 0],
        entities.bytes as u32,
    )?;
    let volume_record = reader.word(entities.window(u64::from(entity) + 0x24, 4)?)?;
    let volume_controls = reader.buffer(scene + 0x90, 0x2c, 1, FORMATTED)?;
    let volume_flags = reader.take(volume_controls.window(0, 0x2c)?, 0x2c)?;
    let volume_lists = reader.buffer(scene + 0x190, 0x4c, 8000, FORMATTED)?;
    let volume = select.lookup(
        Ps3da5Lookup::VolumeList,
        [volume_record, 0, 0],
        volume_lists.bytes as u32,
    )?;
    let volume_list = reader.take(volume_lists.window(u64::from(volume), 0x4c)?, 0x4c)?;
    reader.buffer(scene + 0x470, 0x54, 200, FORMATTED)?;
    let empty = select.lookup(
        Ps3da5Lookup::EmptyVolume,
        [
            words::<1>(&volume_flags[0x28..])[0],
            words::<1>(&volume_list[0x48..])[0],
            words::<1>(&volume_list)[0],
        ],
        1,
    )?;
    require(
        empty == 0,
        "PS3DA5 GPU result did not prove disabled volume leaf reads",
    )?;

    let material_table = reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?;
    let material_address = material_table.window(u64::from(user[11]), 24)?;
    let material: [u8; 24] = reader.take(material_address, 24)?.try_into().unwrap();
    let [scale_x, scale_y] = words::<2>(&draw_constants[0xd8 - 0x20 + draw_shift..]);
    let gradient = words::<1>(&draw_constants[0xe8 - 0x20 + draw_shift..])[0];
    let shadow = words::<1>(&state[0x214 - 0x94..])[0];
    let controls = [scale_x, scale_y, gradient, shadow];
    let check_array_layer = matches!(profile, lowering::Profile::PsB402 | lowering::Profile::Ps99f7);
    let selected = if check_array_layer {
        let [direct_layer] = words(&draw_constants[0xe4 - 0x20 + draw_shift..]);
        let [high_remap] = words(&draw_constants[0x118 - 0x20 + draw_shift..]);
        select.textures_b402(&material, controls, [direct_layer, high_remap], TEXTURE_COUNT)?
    } else {
        select.textures(&material, controls, TEXTURE_COUNT)?
    };

    let texture_table = reader.buffer(global + 0x10, 32, TEXTURE_COUNT, FORMATTED)?;
    let shadow_offset = if selected.shadow_e70 { 0xe70 } else { 0xe90 };
    let shadow_va = scene + shadow_offset;
    let late_va = scene + 0x670;
    let mut descriptors = vec![
        (
            ImageRole::Shadow,
            shadow_va,
            words(&reader.take(shadow_va, 32)?),
        ),
        (
            ImageRole::LateScene,
            late_va,
            words(&reader.take(late_va, 32)?),
        ),
    ];
    let roles = [
        ImageRole::MaterialSrgb,
        ImageRole::MaterialNormal,
        ImageRole::MaterialArray,
        ImageRole::MaterialProperties,
        ImageRole::MaterialBc1,
    ];
    for (index, (slot, role)) in selected.material.into_iter().zip(roles).enumerate() {
        if index == 2 && !selected.array {
            require(slot == 0, "PS3DA5 skipped array returned a sampled slot")?;
            continue;
        }
        require(
            slot != 0 && slot < TEXTURE_COUNT,
            "PS3DA5 sampled image exceeds its T# table",
        )?;
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        let descriptor = words(&reader.take(va, 32)?);
        if check_array_layer && matches!(role, ImageRole::MaterialArray) {
            let view = crate::guest_texture::TSharp(descriptor);
            require(
                view.ty() == 13 && view.base_array() == 0 && view.depth() == 31,
                "proved layer range requires the complete 32-layer material view",
            )?;
        }
        descriptors.push((role, va, descriptor));
    }
    let Reader { inputs, .. } = reader;
    let mut textures = Vec::with_capacity(descriptors.len());
    for (role, va, descriptor) in descriptors {
        let mut texture = describe_texture(descriptor, va, role)?;
        if textures
            .iter()
            .any(|prior: &super::PixelTexture| prior.descriptor_va == va)
        {
            continue;
        }
        let kind = if matches!(role, ImageRole::MaterialArray) {
            ReadKind::Array
        } else {
            ReadKind::SampledImage
        };
        read(kind, texture.guest_base, &mut texture.bytes)?;
        texture.upload()?;
        textures.push(texture);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}
