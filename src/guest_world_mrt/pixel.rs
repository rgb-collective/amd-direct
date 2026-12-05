#[path = "pixel_a93a.rs"]
pub(super) mod a93a;
#[path = "pixel_d450.rs"]
pub(super) mod d450;
#[path = "pixel_abc5.rs"]
pub(super) mod abc5;
#[path = "pixel_ace_grouped.rs"]
pub(super) mod ace_grouped;
#[path = "pixel_c222.rs"]
pub(super) mod c222;
#[path = "pixel_c939.rs"]
pub(super) mod c939;
#[path = "pixel_fe36.rs"]
pub(super) mod fe36;
#[path = "pixel_terrain_overlay.rs"]
pub(super) mod terrain_overlay;
#[path = "pixel_decal.rs"]
pub(super) mod decal;
#[path = "pixel_direct.rs"]
pub(super) mod direct;
#[path = "pixel_dither.rs"]
pub(super) mod dither;
#[path = "pixel_e959.rs"]
pub(super) mod e959;
#[path = "pixel_fdc8.rs"]
pub(super) mod fdc8;
#[path = "pixel_indirect_dither.rs"]
pub(super) mod indirect_dither;
#[path = "pixel_layered.rs"]
pub(super) mod layered;
#[path = "pixel_legacy.rs"]
pub(super) mod legacy;
#[path = "pixel_0d45.rs"]
pub(super) mod ps0d45;
#[path = "pixel_92ae.rs"]
pub(super) mod ps92ae;
#[path = "pixel_8faf.rs"]
pub(super) mod ps8faf;
#[path = "pixel_1e5e.rs"]
pub(super) mod ps1e5e;
#[path = "pixel_3da5.rs"]
pub(super) mod ps3da5;
#[path = "pixel_3716.rs"]
pub(super) mod ps3716;
#[path = "pixel_six_targets.rs"]
pub(super) mod six_targets;

#[path = "pixel_5c68_lower.rs"]
pub(super) mod ps5c68;

use super::WorldMaterialSelector;
use crate::{
    guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload},
    isa::{Format, check::program_insts, rdna2},
    tile,
};
use sha2::{Digest, Sha256};

const CODE_SHA: &str = "479e9f6d2b71de9943189d20cc0d811e1f9d144781808d45688a949136f0587e";
const FRONT_FACE_CODE_SHA: &str =
    "00ee196ca5df7353ed2cb5e8c64df9ef3d97ccce90a777d63b02c8172e529596";
const FRONT_FACE_NATIVE_SHA: &str =
    "1e2c3b5b88a4eab5ed93256d050c030215efeeeb8e974e9acfae5bfd8c52b749";
const VA_LIMIT: u64 = 1 << 48;
const FORMATTED: u32 = 0x0000_5204;
const RAW: u32 = 0x3000_5004;
const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0b0, [0xf080_0109, 0x00c3_0606]),
    (0x210, [0xf080_0f09, 0x0185_050f]),
    (0x494, [0xf080_0729, 0x01a5_0909]),
    (0x550, [0xf080_0309, 0x01a5_050f]),
    (0x968, [0xf080_0309, 0x0185_080f]),
    (0xc80, [0xf080_0709, 0x0044_030f]),
];
const FRONT_FACE_ADJUSTED_SAMPLES: [(usize, [u32; 2]); 6] = [
    (0x0b0, [0xf080_0109, 0x00c3_0707]),
    (0x210, [0xf080_0f09, 0x0165_060f]),
    (0x494, [0xf080_0729, 0x01a5_0909]),
    (0x610, [0xf080_0309, 0x01a5_050f]),
    (0x710, [0xf080_0709, 0x00e5_210f]),
    (0x968, [0xf080_0309, 0x0167_050f]),
];
const SAMPLERS: [(u32, [u32; 4]); 4] = [
    (0x42, [0, 0x00ff_f000, 0x0650_0000, 0]),
    (0x43, [0, 0x00ff_f000, 0x0a50_0000, 0]),
    (0x4b, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
    (0x52, [0x400, 0x00ff_f000, 0x0af0_0000, 0]),
];
const MATERIAL_FIELDS: [(u64, ImageRole); 4] = [
    (0, ImageRole::MaterialSrgb),
    (4, ImageRole::MaterialNormal),
    (0x10, ImageRole::MaterialProperties),
    (0x14, ImageRole::MaterialBc1),
];
const MATERIAL_ARRAY_FIELD: u64 = 0xc;

pub(super) struct PixelPlan {
    pub(super) code: Vec<u32>,
    pub(super) inputs: Vec<(u64, Vec<u8>)>,
    pub(super) textures: Vec<PixelTexture>,
}

pub(super) enum ReadKind {
    Ordinary,
    Array,
    SampledImage,
}

pub(super) struct PixelTexture {
    pub(super) descriptor_va: u64,
    pub(super) guest_base: u64,
    pub(super) descriptor: [u32; 8],
    pub(super) bytes: Vec<u8>,
}

impl PixelTexture {
    pub(super) fn upload(&self) -> Result<TextureUpload<'_>, String> {
        let view = TSharp(self.descriptor);
        let source = TargetSource {
            guest_base: self.guest_base,
            width: view.width(),
            height: view.height(),
            pixels: PixelSource::GuestTiled(&self.bytes),
        };
        if view.ty() == 13 {
            use crate::guest_texture::WorldSparseTailArray;
            if let Ok(array) = WorldSparseTailArray::a93a(view, self.guest_base)
                .or_else(|_| WorldSparseTailArray::ps112b(view, self.guest_base))
            {
                return array.upload(&self.bytes);
            }
            return TextureUpload::new_standard_array(self.descriptor, source);
        }
        match view.format() {
            1 | 7 => TextureUpload::new_world_scene_plane(view, source),
            22 | 23 | 71 | 130 => TextureUpload::new_standard_uncompressed(self.descriptor, source),
            56 => TextureUpload::new(self.descriptor, source),
            169 if [view.width(), view.height()] == [1152, 1312] => {
                TextureUpload::new_world_scene_plane(view, source)
            }
            169 | 170 => TextureUpload::new_world_bc1(view, source),
            174 | 175 | 177 | 181 | 182 => TextureUpload::new_block_compressed(self.descriptor, source),
            _ => Err("unsupported world PS image format".into()),
        }
    }
}

fn require(condition: bool, error: &'static str) -> Result<(), String> {
    if condition { Ok(()) } else { Err(error.into()) }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn pointer(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn valid_range(address: u64, bytes: u64, alignment: u64) -> Result<(), String> {
    require(
        address >= 4096
            && address.is_multiple_of(alignment)
            && address < VA_LIMIT
            && bytes > 0
            && bytes <= VA_LIMIT - address,
        "world PS guest range is empty, misaligned or exceeds 48 bits",
    )
}

struct Reader<F> {
    read: F,
    inputs: Vec<(u64, Vec<u8>)>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn take(&mut self, va: u64, len: usize) -> Result<Vec<u8>, String> {
        valid_range(va, len as u64, 4)?;
        let mut bytes = vec![0; len];
        (self.read)(va, &mut bytes)?;
        for (prior_va, prior) in &self.inputs {
            let start = va.max(*prior_va);
            let end = (va + len as u64).min(prior_va + prior.len() as u64);
            if start < end {
                let n = (end - start) as usize;
                let new = (start - va) as usize;
                let old = (start - prior_va) as usize;
                require(
                    bytes[new..new + n] == prior[old..old + n],
                    "world PS aliased scalar snapshots differ",
                )?;
            }
        }
        self.inputs.push((va, bytes.clone()));
        Ok(bytes)
    }

    fn word(&mut self, va: u64) -> Result<u32, String> {
        Ok(words::<1>(&self.take(va, 4)?)[0])
    }

    fn pointer(&mut self, va: u64) -> Result<u64, String> {
        let [lo, hi] = words(&self.take(va, 8)?);
        let address = pointer(lo, hi);
        valid_range(address, 4, 4)?;
        Ok(address)
    }

    fn buffer(
        &mut self,
        va: u64,
        stride: u32,
        records: u32,
        flags: u32,
    ) -> Result<BufferView, String> {
        let [lo, packed, count, controls] = words(&self.take(va, 16)?);
        require(
            packed >> 16 == stride && count == records && controls == flags,
            "world PS V# differs from the checked scalar/table profile",
        )?;
        let base = pointer(lo, packed & 0xffff);
        let bytes = u64::from(stride) * u64::from(records);
        valid_range(base, bytes, 4)?;
        Ok(BufferView { base, bytes })
    }
}

struct BufferView {
    base: u64,
    bytes: u64,
}

impl BufferView {
    fn window(&self, offset: u64, len: u64) -> Result<u64, String> {
        require(
            offset <= self.bytes
                && len <= self.bytes - offset
                && offset < 1 << 32
                && len <= (1 << 32) - offset,
            "world PS scalar or table index exceeds its V#",
        )?;
        Ok(self.base + offset)
    }

    fn read<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
        &self,
        reader: &mut Reader<F>,
        ranges: &[(u64, usize)],
    ) -> Result<(), String> {
        for &(offset, len) in ranges {
            reader.take(self.window(offset, len as u64)?, len)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ImageRole {
    Shadow,
    LateScene,
    DecalScene,
    MaterialSrgb,
    MaterialNormal,
    MaterialBc1,
    Fdc8MaterialBc1,
    Ps1e5eMaterialNormal,
    Ps1e5eMaterialTail,
    MaterialProperties,
    MaterialArray,
    GradientArray,
    LegacyMaterialSrgb,
    LegacyMaterialUnorm,
}

struct MaterialTables {
    materials: BufferView,
    textures: BufferView,
    sampler_table: BufferView,
    samplers: [u8; 64],
}

impl MaterialTables {
    fn select<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
        &self,
        reader: &mut Reader<F>,
        material_base: u32,
        fields: impl Iterator<Item = u64> + Clone,
        select_materials: Option<&mut WorldMaterialSelector<'_>>,
    ) -> Result<[u32; 6], String> {
        let active_count = fields.clone().count();
        require(
            (4..=6).contains(&active_count),
            "world PS material field count differs from the checked profile",
        )?;
        let mut material_bytes = [0; 24];
        for (field, word) in fields.zip(material_bytes.chunks_exact_mut(4)) {
            let address = self.materials.window(u64::from(material_base) + field, 4)?;
            word.copy_from_slice(&reader.take(address, 4)?);
        }
        match select_materials {
            Some(select) => select(&material_bytes, &self.samplers, active_count),
            None => Ok(words(&material_bytes)),
        }
    }
}

fn material_tables<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    [global, scene]: [u64; 2],
    check_samplers_on_host: bool,
) -> Result<MaterialTables, String> {
    let sampler_table = reader.buffer(global, 16, 128, FORMATTED)?;
    let mut samplers = [0; 64];
    for ((slot, expected), row) in SAMPLERS.into_iter().zip(samplers.chunks_exact_mut(16)) {
        let address = sampler_table.window(u64::from(slot) * 16, 16)?;
        let bytes = reader.take(address, 16)?;
        if check_samplers_on_host {
            require(
                words::<4>(&bytes) == expected,
                "world PS sampler differs from the checked native controls",
            )?;
        }
        row.copy_from_slice(&bytes);
    }
    Ok(MaterialTables {
        materials: reader.buffer(scene + 0x560, 1, 0xae0_0000, RAW)?,
        textures: reader.buffer(global + 0x10, 32, 131072, FORMATTED)?,
        sampler_table,
        samplers,
    })
}

fn material_bindings<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    roots: [u64; 2],
    material_base: u32,
    material_fields: &[(u64, ImageRole)],
    array_field: Option<u64>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<(BufferView, [u32; 6]), String> {
    let tables = material_tables(reader, roots, select_materials.is_none())?;
    let fields = material_fields
        .iter()
        .map(|&(field, _)| field)
        .chain(array_field);
    let slots = tables.select(reader, material_base, fields, select_materials)?;
    Ok((tables.textures, slots))
}

fn describe_texture(
    descriptor: [u32; 8],
    descriptor_va: u64,
    role: ImageRole,
) -> Result<PixelTexture, String> {
    let view = TSharp(descriptor);
    let guest_base = view.base_field();
    let extent = [view.width(), view.height()];
    let levels = [view.base_level(), view.last_level(), view.max_mip()];
    let shape = (
        view.format(),
        view.tile_mode(),
        extent,
        levels,
        view.dst_sel(),
    );
    let role = match (role, shape) {
        (ImageRole::Fdc8MaterialBc1, (170, tile::S_4KB, [4, 4], [0, 0, 0], 0xfac)) => {
            ImageRole::MaterialSrgb
        }
        (ImageRole::Fdc8MaterialBc1, _) => ImageRole::MaterialBc1,
        (ImageRole::Ps1e5eMaterialNormal, (181, tile::S_4KB, [8, 8], [0, 1, 1], 0xfac)) => {
            ImageRole::Ps1e5eMaterialNormal
        }
        (ImageRole::Ps1e5eMaterialNormal, _) => ImageRole::MaterialNormal,
        (ImageRole::Ps1e5eMaterialTail, (170, tile::S_4KB, [32, 32], [0, 3, 3], 0xfac)) => {
            ImageRole::MaterialSrgb
        }
        (ImageRole::Ps1e5eMaterialTail, _) => ImageRole::MaterialProperties,
        (role, _) => role,
    };
    let bytes = match (role, shape) {
        (ImageRole::Shadow, (22, tile::S_4KB, [1, 1], [0, 0, 0], 0x204))
        | (ImageRole::LateScene, (23, tile::S_256B, [128, 128], [0, 0, 0], 0x22c)) => {
            TextureUpload::standard_uncompressed_capture_bytes(descriptor, guest_base, extent)?
        }
        (ImageRole::DecalScene, (56, tile::S_4KB, [1, 1], [0, 0, 0], 0xfac)) => 4096,
        (ImageRole::MaterialArray, (181, tile::S_64KB, [512, 512], [0, 9, 9], 0xfac))
        | (ImageRole::GradientArray, (7, tile::S_4KB, [64, 64], [0, 0, 0], 0x204)) => {
            TextureUpload::standard_array_capture_bytes(descriptor, guest_base, extent)?
        }
        (
            ImageRole::MaterialSrgb | ImageRole::LegacyMaterialSrgb,
            (170, tile::S_4KB, _, _, 0xfac),
        )
        | (
            ImageRole::MaterialNormal
            | ImageRole::MaterialBc1
            | ImageRole::MaterialProperties
            | ImageRole::LegacyMaterialUnorm,
            (169, tile::S_4KB, _, _, 0xfac),
        )
        | (ImageRole::MaterialSrgb, (170, tile::S_64KB, [2048, 2048], [0 | 1, 9, 9], 0xfac))
        | (ImageRole::MaterialBc1, (169, tile::S_64KB, [2048, 2048], [0 | 1, 9, 9], 0xfac))
        | (ImageRole::MaterialSrgb, (170, tile::S_64KB, [1024, 2048], [2 | 3, 8, 8], 0xfac))
        | (ImageRole::MaterialBc1, (169, tile::S_64KB, [1024, 2048], [2 | 3, 8, 8], 0xfac))
        | (ImageRole::MaterialBc1, (169, tile::S_64KB, [1024, 1024], [0, 0, 0], 0xfac)) => {
            TextureUpload::world_bc1_capture_bytes(view, guest_base, extent)?
        }
        (ImageRole::MaterialSrgb, (174, tile::S_4KB, [4, 4], [0, 0, 0], 0xfac))
        | (ImageRole::MaterialSrgb, (182, tile::S_4KB, [256, 256], [1, 6, 6], 0xfac))
        | (
            ImageRole::MaterialNormal | ImageRole::MaterialProperties,
            (181, tile::S_4KB, [128, 128], [1, 5, 5], 0xfac),
        )
        | (ImageRole::Ps1e5eMaterialNormal, (181, tile::S_4KB, [8, 8], [0, 1, 1], 0xfac))
        | (ImageRole::MaterialNormal, (181, tile::S_4KB, [256, 128], [1, 5, 5], 0xfac))
        | (ImageRole::MaterialNormal, (181, tile::S_4KB, [256, 256], [1, 6, 6], 0xfac))
        | (ImageRole::MaterialNormal, (181, tile::S_4KB, [512, 128], [1, 5, 5], 0xfac))
        | (ImageRole::MaterialNormal, (181, tile::S_4KB, [512, 512], [3, 7, 7], 0xfac))
        | (ImageRole::MaterialNormal, (181, tile::S_64KB, [1024, 1024], [1 | 3, 8, 8], 0xfac))
        | (
            ImageRole::MaterialNormal | ImageRole::MaterialProperties | ImageRole::MaterialBc1,
            (181, tile::S_4KB, [4, 4], [0, 0, 0], 0xfac),
        )
        | (
            ImageRole::MaterialProperties | ImageRole::LegacyMaterialUnorm | ImageRole::MaterialBc1,
            (181, tile::S_4KB, [256, 256], [1, 6, 6], 0xfac),
        )
        | (ImageRole::MaterialProperties, (181, tile::S_4KB, [512, 256], [0, 6, 6], 0xfac))
        | (
            ImageRole::MaterialProperties | ImageRole::MaterialBc1,
            (181, tile::S_4KB, [512 | 1024, 512], [3, 7, 7], 0xfac),
        )
        | (ImageRole::MaterialBc1, (181, tile::S_4KB, [64, 64], [0, 4, 4], 0xfac))
        | (ImageRole::MaterialBc1, (181, tile::S_4KB, [64, 32], [0, 3, 3], 0xfac))
        | (ImageRole::MaterialBc1, (177, tile::S_64KB, [1024, 1024], [3, 8, 8], 0x22c))
        | (
            ImageRole::MaterialBc1 | ImageRole::LegacyMaterialUnorm,
            (181, tile::S_4KB, [512, 1024], [3, 7, 7], 0xfac),
        )
        | (ImageRole::LegacyMaterialUnorm, (181, tile::S_4KB, [256, 512], [3, 6, 6], 0xfac))
        | (
            ImageRole::LegacyMaterialSrgb,
            (182, tile::S_64KB, [1024, 1024], [0 | 1 | 3, 8, 8], 0xfac),
        )
        | (ImageRole::LegacyMaterialSrgb, (182, tile::S_4KB, [512, 1024], [3, 7, 7], 0xfac))
        | (ImageRole::LegacyMaterialSrgb, (182, tile::S_4KB, [128, 128], [1, 5, 5], 0xfac))
        | (ImageRole::LegacyMaterialSrgb, (182, tile::S_4KB, [512, 512], [2, 7, 7], 0xfac)) => {
            // The block-compressed helper also supports other resources. This sampled-binding
            // profile has neither min-LOD/auxiliary controls nor corner sampling.
            require(
                descriptor[1] & !(0xff | 0x1ff << 20 | 3 << 30) == 0
                    && descriptor[2] & !(0xfff | 0x3fff << 14 | 1 << 31) == 0
                    && descriptor[5] & (1 << 23) == 0,
                "world PS material T# uses unsupported resource controls",
            )?;
            TextureUpload::block_compressed_capture_bytes(descriptor, guest_base, extent)?
        }
        _ => {
            return Err(format!(
                "world PS T# differs from the checked image profile at {descriptor_va:#x}"
            ));
        }
    };
    Ok(PixelTexture {
        descriptor_va,
        guest_base,
        descriptor,
        bytes: vec![0; bytes as usize],
    })
}

fn texture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    descriptor_va: u64,
    role: ImageRole,
) -> Result<PixelTexture, String> {
    let descriptor = words(&reader.take(descriptor_va, 32)?);
    let mut texture = describe_texture(descriptor, descriptor_va, role)?;
    (reader.read)(texture.guest_base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PixelProfile {
    Standard,
    FrontFace,
}

fn code_digest(text: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in text {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn lower_pixel(text: &[u32], profile: PixelProfile) -> Result<Vec<u32>, String> {
    let (dwords, digest, samples, native_dwords, vgprs) = match profile {
        PixelProfile::Standard => (1084, CODE_SHA, &ADJUSTED_SAMPLES, 1356, 41),
        PixelProfile::FrontFace => (
            1048,
            FRONT_FACE_CODE_SHA,
            &FRONT_FACE_ADJUSTED_SAMPLES,
            1320,
            37,
        ),
    };
    require(
        text.len() == dwords && code_digest(text) == digest,
        "unsupported world pixel shader identity",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(offset, inst)| (offset * 4, inst.w))
                .eq(samples.iter().copied()),
        "world PS sample-adjustment instructions differ",
    )?;
    let mut lowerable = text.to_vec();
    // Keep +0xb0 for the native inline opaque-white sampler proof. The other
    // adjusted samples, including the material array at +0x494, use checked
    // resource-backed sampler records with word 3 equal to zero.
    for &(offset, _) in samples.iter().skip(1) {
        lowerable[offset / 4] &= !1;
    }
    let native = rdna2::lower(&lowerable)?;
    rdna2::verify(&lowerable, &native)?;
    require(
        native.code.len() == native_dwords
            && native.vgprs == vgprs
            && native.image_sample_adjustments == 1,
        "native world PS lowering differs from the audited program",
    )?;
    if profile == PixelProfile::FrontFace {
        require(
            (native.mads, native.branches, native.pc_relocs) == (103, 13, 0)
                && native.islands.is_empty()
                && code_digest(&native.code) == FRONT_FACE_NATIVE_SHA,
            "native world front-face PS differs from the audited program",
        )?;
    }
    Ok(native.code)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArraySampling {
    Disabled,
    Implicit,
    Gradient,
}

fn array_sampling<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    controls: u64,
) -> Result<ArraySampling, String> {
    let [_, _, u, v] = words(&reader.take(controls, 16)?);
    if [u, v] == [24.0f32.to_bits(); 2] {
        return Ok(ArraySampling::Disabled);
    }
    let gradient_scale = [u, v] == [4.0f32.to_bits(); 2];
    require(
        gradient_scale
            || [u, v] == [3.0f32.to_bits(); 2]
            || [u, v] == [8.0f32.to_bits(); 2]
            || [u, v] == [2.0f32.to_bits(), 1.0f32.to_bits()]
            || [u, v] == [16.0f32.to_bits(), 8.0f32.to_bits()]
            || [u, v] == [0.2f32.to_bits(), 2.0f32.to_bits()],
        "world PS material array scales differ from the checked profile",
    )?;
    let [weight, layer, gradient, angle] = words(&reader.take(controls + 0x10, 16)?);
    require(
        [weight, layer] == [(-1.0f32).to_bits(); 2],
        "world PS material array requires the checked weight and layer remap",
    )?;
    require(
        words::<3>(&reader.take(controls + 0x40, 12)?) == [0xe4e4_e4e4, 0xffaa_5500, 0],
        "world PS material array layer remap table differs",
    )?;
    // +0x388 selects implicit sampling or a scene mask followed by two
    // explicit-gradient samples. In the gradient path the scene layer is zero.
    match (gradient, angle) {
        (0, 0) => Ok(ArraySampling::Implicit),
        (0x3f80_0000, 0x4334_0000) if gradient_scale => Ok(ArraySampling::Gradient),
        _ => Err("world PS material array gradient or rotation differs".into()),
    }
}

pub(super) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(text, user, read, select_materials, PixelProfile::Standard)
}

pub(super) fn validate_pixel_front_face(
    text: &[u32],
    user: &[u32; 32],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
) -> Result<PixelPlan, String> {
    validate_pixel_profile(text, user, read, select_materials, PixelProfile::FrontFace)
}

fn validate_pixel_profile(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: Option<&mut WorldMaterialSelector<'_>>,
    profile: PixelProfile,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text, profile)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw = pointer(user[6], user[7]);
    for (base, extent) in [(global, 0x20), (scene, 0xe90), (frame, 0x58), (draw, 8)] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, bytes: &mut [u8]| read(ReadKind::Ordinary, address, bytes),
        inputs: Vec::new(),
    };
    let draw = reader.pointer(draw)?;
    let (draw_bytes, array_controls, variance_offset, windows) = match profile {
        PixelProfile::Standard => (
            0xfc,
            0xb0,
            0x84,
            [
                (0x0c, 12),
                (0x1c, 16),
                (0x6c, 4),
                (0x98, 20),
                (0xd0, 12),
                (0xec, 4),
            ],
        ),
        PixelProfile::FrontFace => (
            0x10c,
            0xc0,
            0x90,
            [
                (0x10, 0x28),
                (0x7c, 4),
                (0xa4, 8),
                (0xb0, 12),
                (0xe0, 12),
                (0xfc, 4),
            ],
        ),
    };
    valid_range(draw, draw_bytes, 4)?;
    let sampling = array_sampling(&mut reader, draw + array_controls)?;
    let variance = f32::from_bits(reader.word(draw + variance_offset)?);
    require(
        variance.is_finite(),
        "world PS variance control is nonfinite",
    )?;
    for (offset, len) in windows {
        reader.take(draw + offset, len)?;
    }

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    require(
        reader.word(state.window(0x214, 4)?)? & 1 != 0,
        "world PS comparison shadow branch needs a checked depth texture",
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
    let coefficients = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x50)?;
    reader.take(matrix + 0xc0, 16)?;

    let array_field = (sampling != ArraySampling::Disabled).then_some(MATERIAL_ARRAY_FIELD);
    let (texture_table, slots) = material_bindings(
        &mut reader,
        [global, scene],
        user[11],
        &MATERIAL_FIELDS,
        array_field,
        select_materials,
    )?;
    let mut descriptors = vec![
        (scene + 0xe70, ImageRole::Shadow),
        (scene + 0x670, ImageRole::LateScene),
    ];
    for ((_, role), slot) in MATERIAL_FIELDS.into_iter().zip(slots) {
        descriptors.push((texture_table.window(u64::from(slot) * 32, 32)?, role));
    }
    let mut textures = Vec::<PixelTexture>::new();
    for (va, role) in descriptors {
        let texture = texture(&mut reader, va, role)?;
        if let Some(prior) = textures.iter().find(|prior| prior.descriptor_va == va) {
            require(
                prior.descriptor == texture.descriptor && prior.bytes == texture.bytes,
                "world PS aliased texture bindings differ",
            )?;
        } else {
            textures.push(texture);
        }
    }
    let mut arrays = Vec::new();
    if array_field.is_some() {
        let slot = slots[MATERIAL_FIELDS.len()];
        let va = texture_table.window(u64::from(slot) * 32, 32)?;
        let array = words(&reader.take(va, 32)?);
        arrays.push((array, va, ImageRole::MaterialArray));
        if sampling == ArraySampling::Gradient {
            let va = scene + 0xdf0;
            let array = words(&reader.take(va, 32)?);
            arrays.push((array, va, ImageRole::GradientArray));
        }
    }
    let Reader { inputs, .. } = reader;
    for (descriptor, va, role) in arrays {
        textures.push(capture_array(descriptor, va, role, &mut read)?);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

fn capture_array(
    descriptor: [u32; 8],
    va: u64,
    role: ImageRole,
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    let mut texture = describe_texture(descriptor, va, role)?;
    read(ReadKind::Array, texture.guest_base, &mut texture.bytes)?;
    texture.upload()?;
    Ok(texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_bc1_world_material_preserves_the_sampled_mips() {
        const TOTAL_BYTES: usize = 0x170000;
        for (role, base, word1, first_mip, prefix) in [
            (ImageRole::MaterialSrgb, 0x04c3_c000, 0xcaa0_0008, 2, 0x30000),
            (ImageRole::MaterialSrgb, 0x04c3_c000, 0xcaa0_0008, 3, 0x10000),
            (ImageRole::MaterialBc1, 0x04c3_e000, 0xca90_0008, 2, 0x30000),
            (ImageRole::MaterialBc1, 0x0575_2000, 0xca90_0008, 3, 0x10000),
        ] {
            let mip_control = 0x9098_0fac | (first_mip as u32) << 12;
            let raw = [base, word1, 0x01ff_c0ff, mip_control, 0, 0x0070_0080, 0, 0];
            let mut texture = describe_texture(raw, 0x1000, role).unwrap();
            assert_eq!(texture.bytes.len(), prefix);
            for (index, byte) in texture.bytes.iter_mut().enumerate() {
                *byte = (index.wrapping_mul(127) ^ (index >> 13)) as u8;
            }

            let upload = texture.upload().unwrap();
            assert_eq!(upload.bytes().len(), TOTAL_BYTES);
            assert_eq!(&upload.bytes()[..prefix], texture.bytes);
            let guest = TSharp(raw);
            let native = TSharp(upload.descriptor_at(0x12_0000, TOTAL_BYTES as u64).unwrap());
            assert_eq!(native.format(), guest.format());
            assert_eq!([native.width(), native.height()], [1024, 2048]);
            assert_eq!(native.0[3], guest.0[3]);
            assert_eq!(native.max_mip(), guest.max_mip());

            let surface = native
                .surface(tile::format(native.format()).unwrap(), native.max_mip() + 1, 1)
                .unwrap();
            let layout = tile::Layout::new(&surface).unwrap();
            assert_eq!((layout.mips[2].offset, layout.mips[2].size), (0x10000, 0x20000));
            assert!(layout.mips[..first_mip].iter().all(|mip| mip.offset >= prefix as u64));
            assert!(layout.mips[first_mip..].iter().all(|mip| mip.offset + mip.size <= prefix as u64));
            assert!(upload.bytes()[prefix..].iter().all(|&byte| byte == 0));
            texture.bytes.pop();
            assert!(texture.upload().is_err());

            let mut different_base = raw;
            different_base[3] &= !(0xf << 12);
            assert!(describe_texture(different_base, 0x1000, role).is_err());
        }
    }

    #[test]
    fn ps8403_accepts_the_captured_bc7_material_mip_chain() {
        let descriptor = [
            0x05af_fd20,
            0xcb50_0008,
            0x000f_c00f,
            0x9054_0fac,
            0,
            0x0070_0040,
            0,
            0,
        ];
        let mut texture =
            describe_texture(descriptor, 0x10_0435_c820, ImageRole::MaterialBc1).unwrap();
        assert_eq!(texture.guest_base, 0x805_affd_2000);
        assert_eq!(texture.bytes.len(), 0x2000);
        texture.bytes.fill(0xa5);
        let upload = texture.upload().unwrap();
        assert_eq!(upload.bytes(), texture.bytes);
        let native = TSharp(upload.descriptor_at(0x4000, 0x2000).unwrap());
        assert_eq!(native.base_field(), 0x4000);
        assert_eq!(native.format(), 181);
        assert_eq!(native.tile_mode(), tile::S_4KB);
        assert_eq!([native.width(), native.height()], [64, 64]);
        assert_eq!(
            [native.base_level(), native.last_level(), native.max_mip()],
            [0, 4, 4]
        );
        let mut different_base_mip = descriptor;
        different_base_mip[3] |= 1 << 12;
        assert!(
            describe_texture(different_base_mip, 0x10_0435_c820, ImageRole::MaterialBc1).is_err()
        );
    }

    #[test]
    fn material_bc7_uses_only_the_captured_physical_mips() {
        let descriptor = [
            0x0488_0500,
            0xcb50_0008,
            0x007f_c0ff,
            0x9057_3fac,
            0,
            0x0070_0070,
            0,
            0,
        ];
        let texture = describe_texture(descriptor, 0x10_0430_0c80, ImageRole::MaterialBc1).unwrap();
        assert_eq!(texture.guest_base, 0x804_8805_0000);
        assert_eq!(texture.bytes.len(), 0x4000);
        let upload = texture.upload().unwrap();
        let native = TSharp(
            upload
                .descriptor_at(0x4000, upload.bytes().len() as u64)
                .unwrap(),
        );
        assert_eq!(native.format(), 181);
        assert_eq!([native.width(), native.height()], [1024, 512]);
        assert_eq!(
            [native.base_level(), native.last_level(), native.max_mip()],
            [3, 7, 7]
        );
    }

    #[test]
    fn material_properties_bc7_preserves_the_captured_mip_range() {
        let descriptor = [
            0x0499_7fa0,
            0xcb50_0008,
            0x001f_c01f,
            0x9055_1fac,
            0,
            0x0070_0050,
            0,
            0,
        ];
        let texture =
            describe_texture(descriptor, 0x10_042f_58a0, ImageRole::MaterialProperties).unwrap();
        assert_eq!(texture.guest_base, 0x804_997f_a000);
        assert_eq!(texture.bytes.len(), 0x2000);
        let upload = texture.upload().unwrap();
        let native = TSharp(
            upload
                .descriptor_at(0x4000, upload.bytes().len() as u64)
                .unwrap(),
        );
        assert_eq!([native.width(), native.height()], [128, 128]);
        assert_eq!(
            [native.base_level(), native.last_level(), native.max_mip()],
            [1, 5, 5]
        );
    }
}
