//! Resource validation and native lowering for the authenticated C939 pixel shader.

use super::{
    BufferView, FORMATTED, PixelPlan, PixelTexture, RAW, ReadKind, Reader, code_digest, rdna2,
    require, valid_range, words,
};
use crate::guest_texture::{TSharp, TextureUpload};
use std::ops::Range;

const SOURCE_DWORDS: usize = 1420;
const RETAIL_DWORDS: usize = 0x1624 / 4;
const SOURCE_SHA: &str = "08ea1f0c51297938b4e76b1ff306afd20ad3eee7952811c128e4d650b51d16e5";
const NATIVE_SHA: &str = "2b48269b7d6732ea3a012e0644008054c77bcf4358b58de123d0cee65ff05565";
const SAMPLER_SLOTS: [u64; 2] = [0x4b, 0x52];
const DYNAMIC_LIGHTING_FLOATS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureUse {
    DirectAtlas,
    Material(u32),
    LayerColor,
    LayerNormal,
}

#[derive(Debug)]
struct Binding {
    usage: TextureUse,
    va: u64,
    descriptor: [u32; 8],
}

struct ResourcePlan {
    code: Vec<u32>,
    inputs: Vec<(u64, Vec<u8>)>,
    bindings: Vec<Binding>,
}

/// Implementations must return only results of Radeon checks on these exact snapshots.
/// The host uses returned IDs to fetch bounded, immutable slices of the original allocations.
pub trait GpuSelection {
    fn controls(
        &mut self,
        selectors: [u32; 2],
        atlas: [u32; 2],
        entity: u32,
        lighting_index_bits: u32,
        remap_count: u32,
        entity_count: u32,
        lighting_count: u32,
    ) -> Result<Controls, String>;

    fn material_row(&mut self, entity_word: u32, count: u32) -> Result<u32, String>;

    fn layer_row(&mut self, remap_word: u32, count: u32) -> Result<Option<u32>, String>;

    fn textures(
        &mut self,
        material: [u32; 7],
        samplers: [[u8; 16]; 2],
        albedo_enable_bits: u32,
        alternate_enable_bits: u32,
        image_count: u32,
    ) -> Result<[Option<u32>; 7], String>;

    fn layer_textures(
        &mut self,
        color_and_normal: [u32; 2],
        image_count: u32,
    ) -> Result<[Option<u32>; 2], String>;
}

pub struct Controls {
    pub remap_rows: [Option<u32>; 2],
    pub atlas_enabled: bool,
    pub entity: u32,
    pub lighting: Range<u32>,
}

pub(in super::super) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    gpu: &mut (impl GpuSelection + ?Sized),
) -> Result<PixelPlan, String> {
    let plan = plan_resources(
        text,
        user,
        |va, bytes| read(ReadKind::Ordinary, va, bytes),
        gpu,
    )?;
    let mut textures = Vec::with_capacity(plan.bindings.len());
    for binding in plan.bindings {
        let mut texture = measured_texture(binding)?;
        let kind = if TSharp(texture.descriptor).ty() == 13 {
            ReadKind::Array
        } else {
            ReadKind::Ordinary
        };
        read(kind, texture.guest_base, &mut texture.bytes)?;
        texture.upload()?;
        textures.push(texture);
    }
    Ok(PixelPlan {
        code: plan.code,
        inputs: plan.inputs,
        textures,
    })
}

fn measured_texture(binding: Binding) -> Result<PixelTexture, String> {
    let descriptor = binding.descriptor;
    let view = TSharp(descriptor);
    let controls = [
        descriptor[1] & !0xff,
        descriptor[2] & !(1 << 31),
        descriptor[3],
        descriptor[4],
        descriptor[5],
        descriptor[6],
        descriptor[7],
    ];
    let bytes = match (binding.usage, controls) {
        (
            TextureUse::Material(4),
            [0xcb50_0000, 0x003f_c03f, 0xd098_0fac, 47, 0x0070_0080, 0, 0],
        ) => 0x60_0000,
        (
            TextureUse::Material(8 | 0x18),
            [0xcb50_0000, 0x003f_c03f, 0x9056_0fac, 0, 0x0070_0060, 0, 0],
        )
        | (
            TextureUse::Material(0x14),
            [0xcb10_0000, 0x003f_c03f, 0x9056_022c, 0, 0x0070_0060, 0, 0],
        ) => 0x16_000,
        (
            TextureUse::Material(0x10),
            [
                0xcb60_0000,
                0x007f_c07f,
                0x9057_0fac | 0x9057_3fac,
                0,
                0x0070_0070,
                0,
                0,
            ],
        ) => TextureUpload::block_compressed_capture_bytes(
            descriptor,
            view.base_field(),
            [view.width(), view.height()],
        )?,
        _ => {
            return Err(format!(
                "C939 {:?} T# at {:#x} is outside the captured profile",
                binding.usage, binding.va
            ));
        }
    };
    Ok(PixelTexture {
        descriptor_va: binding.va,
        guest_base: view.base_field(),
        descriptor,
        bytes: vec![0; bytes as usize],
    })
}

struct Table {
    view: BufferView,
    stride: u32,
    count: u32,
}

impl Table {
    fn open<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
        reader: &mut Reader<F>,
        va: u64,
        stride: u32,
        flags: u32,
    ) -> Result<Self, String> {
        let [lo, hi, count, controls] = words(&reader.take(va, 16)?);
        let bytes = u64::from(stride) * u64::from(count);
        // All dynamic original scalar offsets use 32-bit byte arithmetic.
        require(
            hi >> 16 == stride && controls == flags && bytes <= u64::from(u32::MAX),
            "C939 V# stride, format or byte extent differs",
        )?;
        let base = u64::from(lo) | u64::from(hi & 0xffff) << 32;
        valid_range(base, bytes, 4)?;
        Ok(Self {
            view: BufferView { base, bytes },
            stride,
            count,
        })
    }

    fn row(&self, index: u32, field: u32, bytes: u32) -> Result<u64, String> {
        require(
            index < self.count && field <= self.stride && bytes <= self.stride - field,
            "C939 GPU-selected record exceeds its V#",
        )?;
        self.view.window(
            u64::from(index) * u64::from(self.stride) + u64::from(field),
            u64::from(bytes),
        )
    }
}

fn raw_binding<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    usage: TextureUse,
    va: u64,
) -> Result<Binding, String> {
    Ok(Binding {
        usage,
        va,
        descriptor: words(&memory.take(va, 32)?),
    })
}

fn lower(text: &[u32], samplers: [[u8; 16]; 2]) -> Result<Vec<u32>, String> {
    let mut sampler_table = [0u8; 128 * 16];
    for (slot, original) in SAMPLER_SLOTS.into_iter().zip(samplers) {
        let start = (slot * 16) as usize;
        sampler_table[start..start + 16].copy_from_slice(&original);
    }
    let native = rdna2::lower_c939(&text[..RETAIL_DWORDS], &sampler_table)?;
    require(
        (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.pc_relocs,
            native.image_sample_adjustments,
        ) == (1945, 66, 189, 52, 0, 16)
            && native.islands.is_empty()
            && code_digest(&native.code) == NATIVE_SHA,
        "native C939 lowering differs from the audited program",
    )?;
    Ok(native.code)
}

fn plan_resources(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    gpu: &mut (impl GpuSelection + ?Sized),
) -> Result<ResourcePlan, String> {
    require(
        text.len() == SOURCE_DWORDS
            && text[RETAIL_DWORDS - 1] == 0xbf81_0000
            && code_digest(text) == SOURCE_SHA,
        "C939 source differs from the audited retail shader",
    )?;
    let root = |i: usize| u64::from(user[i]) | u64::from(user[i + 1]) << 32;
    let [global, scene, frame, draw] = [root(0), root(2), root(4), root(6)];
    for (base, bytes) in [(global, 0x20), (scene, 0x5a0), (frame, 0x88), (draw, 8)] {
        valid_range(base, bytes, 8)?;
    }
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
    };

    let draw = memory.pointer(draw)?;
    let constants = memory.take(draw, 0xdc)?;
    let selector_address = memory.pointer(frame + 0x78)?;
    let selectors = words(&memory.take(selector_address, 8)?);
    let atlas_address = memory.pointer(frame + 0x80)?;
    let atlas = words(&memory.take(atlas_address, 8)?);
    let scale = Table::open(&mut memory, frame + 0x30, 1, RAW)?;
    memory.take(scale.view.window(0x44, 8)?, 8)?;
    let scalar = Table::open(&mut memory, frame + 0x10, 1, RAW)?;
    let entity = memory.word(scalar.view.window(0x14, 4)?)?;
    let entities = Table::open(&mut memory, scene + 0x590, 48, FORMATTED)?;
    let remaps = Table::open(&mut memory, scene + 0x4b0, 32, FORMATTED)?;
    let lights = Table::open(&mut memory, scene + 0x370, 0x800, FORMATTED)?;
    let light_count = ((lights.view.bytes.saturating_sub(0xc)) / 4) as u32;
    let checked = gpu.controls(
        selectors,
        atlas,
        entity,
        words::<1>(&constants[0xc4..])[0],
        remaps.count,
        entities.count,
        light_count,
    )?;
    require(
        checked.lighting.start < checked.lighting.end
            && checked.lighting.end <= light_count
            && checked.lighting.end - checked.lighting.start <= DYNAMIC_LIGHTING_FLOATS,
        "C939 GPU-selected lighting window exceeds the checked bounds",
    )?;
    let light_bytes = 4 * u64::from(checked.lighting.end - checked.lighting.start);
    let light_va = lights
        .view
        .window(0xc + 4 * u64::from(checked.lighting.start), light_bytes)?;
    memory.take(light_va, light_bytes as usize)?;
    // The scalar variance coefficient can be used for a lane-dependent derivative.
    memory.take(lights.view.window(0x620, 4)?, 4)?;

    let entity_word = memory.word(entities.row(checked.entity, 0x1c, 4)?)?;
    let entity_materials = Table::open(&mut memory, scene + 0x10, 416, FORMATTED)?;
    let entity_index = gpu.material_row(entity_word, entity_materials.count)?;
    let entity_material = memory.take(entity_materials.row(entity_index, 0, 416)?, 416)?;

    let s_table = Table::open(&mut memory, global, 16, FORMATTED)?;
    let t_table = Table::open(&mut memory, global + 0x10, 32, FORMATTED)?;
    require(
        s_table.count == 128 && t_table.count == 131_072,
        "C939 global table capacities differ",
    )?;
    let mut samplers = [[0; 16]; 2];
    for (slot, original) in SAMPLER_SLOTS.into_iter().zip(&mut samplers) {
        original.copy_from_slice(&memory.take(s_table.row(slot as u32, 0, 16)?, 16)?);
    }
    let code = lower(text, samplers)?;
    let materials = Table::open(&mut memory, scene + 0x560, 1, RAW)?;
    let material = words(&memory.take(materials.view.window(u64::from(user[11]), 28)?, 28)?);
    let slots = gpu.textures(
        material,
        samplers,
        words::<1>(&entity_material[0x74..])[0],
        words::<1>(&constants[0xa0..])[0],
        t_table.count,
    )?;
    let mut bindings = Vec::with_capacity(12);
    if checked.atlas_enabled {
        bindings.push(raw_binding(
            &mut memory,
            TextureUse::DirectAtlas,
            frame + 0x50,
        )?);
    }
    for (field, slot) in slots.into_iter().enumerate() {
        if let Some(slot) = slot {
            let va = t_table.row(slot, 0, 32)?;
            bindings.push(raw_binding(
                &mut memory,
                TextureUse::Material(field as u32 * 4),
                va,
            )?);
        }
    }

    let mut layer_rows = Vec::with_capacity(2);
    let mut prior_remap = None;
    for remap in checked.remap_rows.into_iter().flatten() {
        if prior_remap == Some(remap) {
            continue;
        }
        prior_remap = Some(remap);
        let row = memory.take(remaps.row(remap, 0, 28)?, 28)?;
        let index = words::<1>(&row[0x18..])[0];
        layer_rows.push(index);
    }
    if !layer_rows.is_empty() {
        let coefficients = Table::open(&mut memory, scene + 0x110, 324, FORMATTED)?;
        let layers = Table::open(&mut memory, scene + 0x4d0, 16, FORMATTED)?;
        let count = layers.count.min(coefficients.count);
        let mut prior_layer = None;
        for index in layer_rows {
            let Some(index) = gpu.layer_row(index, count)? else {
                continue;
            };
            if prior_layer == Some(index) {
                continue;
            }
            prior_layer = Some(index);
            memory.take(coefficients.row(index, 0, 324)?, 324)?;
            let row = memory.take(layers.row(index, 0, 12)?, 12)?;
            let slots = gpu.layer_textures(words(&row), t_table.count)?;
            for (usage, slot) in [TextureUse::LayerColor, TextureUse::LayerNormal]
                .into_iter()
                .zip(slots)
            {
                if let Some(slot) = slot {
                    let va = t_table.row(slot, 0, 32)?;
                    bindings.push(raw_binding(&mut memory, usage, va)?);
                }
            }
        }
    }
    Ok(ResourcePlan {
        code,
        inputs: memory.inputs,
        bindings,
    })
}
