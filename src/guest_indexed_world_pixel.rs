//! Checked PS inputs for the original wave64 indexed world draws.

use crate::guest_indexed_world_shader::{authenticate_ps390e, authenticate_psb591};
use crate::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
use std::ops::{Range, RangeInclusive};

const FORMATTED: u32 = 0x5204;
const RAW: u32 = 0x3000_5004;
const TEXTURE_RECORDS: u32 = 0x2_0000;
const GUEST_LIMIT: u64 = 1 << 48;
pub const PS390E_CONSTANT_BYTES: usize = 0x44;

/// Distinguishes small inputs from potentially larger checked image reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ps390eReadKind {
    Ordinary,
    SampledImage,
}

pub struct Ps390ePlan {
    inputs: Vec<(u64, Vec<u8>)>,
    textures: [Ps390eTexture; 4],
}

impl Ps390ePlan {
    /// Original scalar and descriptor bytes. Retarget the four checked T# slots
    /// in the private merged mapping before executing the original shaders.
    pub fn inputs(&self) -> &[(u64, Vec<u8>)] {
        &self.inputs
    }

    /// Material +0x38, +0x3c, +0x40 and the inline map, in shader order.
    pub fn textures(&self) -> &[Ps390eTexture; 4] {
        &self.textures
    }
}

pub struct Ps390eTexture {
    descriptor_va: u64,
    view: TSharp,
    storage: Vec<u8>,
}

impl Ps390eTexture {
    pub fn descriptor_va(&self) -> u64 {
        self.descriptor_va
    }

    pub fn descriptor(&self) -> TSharp {
        self.view
    }

    /// Exact original bytes used to construct the private sampled image.
    pub fn guest_range(&self) -> Range<u64> {
        let base = self.view.base_field();
        base..base + self.storage.len() as u64
    }

    pub fn upload(&self) -> Result<TextureUpload<'_>, String> {
        let source = TargetSource {
            guest_base: self.view.base_field(),
            width: self.view.width(),
            height: self.view.height(),
            pixels: PixelSource::GuestTiled(&self.storage),
        };
        if self.view.format() == 169 {
            TextureUpload::new_world_bc1(self.view, source)
        } else {
            TextureUpload::new_block_compressed(self.view.0, source)
        }
    }
}

// Original T# controls for the material views and the inline BC5 map,
// excluding the base address. DCC, views and mip indices stay unchanged.
const BC1_CONTROLS: [u32; 8] = [
    0,
    0xca90_0000,
    0x00ff_c0ff,
    0x9058_2fac,
    0,
    0x0070_0080,
    0,
    0,
];
const BC7_CONTROLS: [u32; 8] = [
    0,
    0xcb50_0000,
    0x007f_c07f,
    0x9057_2fac,
    0,
    0x0070_0070,
    0,
    0,
];
const BC5_CONTROLS: [u32; 8] = [
    0,
    0xcb10_0000,
    0x003f_c03f,
    0x9056_022c,
    0,
    0x0070_0060,
    0,
    0,
];
const B591_BC1_CONTROLS: [u32; 8] = [
    0,
    0xca90_0000,
    0x01ff_c1ff,
    0x9099_1fac,
    0,
    0x0070_0090,
    0,
    0,
];
const B591_BC7_CONTROLS: [u32; 8] = [
    0,
    0xcb50_0000,
    0x00ff_c0ff,
    0x9098_1fac,
    0,
    0x0070_0080,
    0,
    0,
];

/// Preflights the pixel half of the authenticated six-index, three-target draw.
/// `select` is the indexed GPU witness. It must use these exact constant bytes
/// and descriptor count when returning the shader's three material table slots.
/// The caller owns draw/raster admission and checks captured ranges against
/// pending writes and attachments through `read`.
pub fn prepare_ps390e(
    text: &[u32],
    user: &[u32; 8],
    read: impl FnMut(Ps390eReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(&[u8; PS390E_CONSTANT_BYTES], u32) -> Result<[u32; 3], String>,
) -> Result<Ps390ePlan, String> {
    authenticate_ps390e(text)?;
    prepare(user, read, select, [BC1_CONTROLS, BC7_CONTROLS], 0..=0)
}

/// Preflights the pixel resources for the authenticated GS2897/PSB591 draw.
/// The GPU witness and texture upload interfaces are shared with PS390E.
pub fn prepare_psb591(
    text: &[u32],
    user: &[u32; 8],
    read: impl FnMut(Ps390eReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(&[u8; PS390E_CONSTANT_BYTES], u32) -> Result<[u32; 3], String>,
) -> Result<Ps390ePlan, String> {
    authenticate_psb591(text)?;
    prepare(
        user,
        read,
        select,
        [B591_BC1_CONTROLS, B591_BC7_CONTROLS],
        // PSB591 adds the phase to the raster coordinate and reduces it modulo nine.
        0..=8,
    )
}

fn prepare(
    user: &[u32; 8],
    read: impl FnMut(Ps390eReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(&[u8; PS390E_CONSTANT_BYTES], u32) -> Result<[u32; 3], String>,
    [bc1_controls, bc7_controls]: [[u32; 8]; 2],
    dither_phases: RangeInclusive<u32>,
) -> Result<Ps390ePlan, String> {
    let [global, scene, local] = [0, 2, 4].map(|i| address(user[i], user[i + 1]));
    for root in [global, scene, local] {
        checked_range(root, 8, 8)?;
    }
    let mut reader = Capture {
        read,
        inputs: Vec::new(),
    };

    let material_table = reader.view(global + 0x10, 32, TEXTURE_RECORDS, FORMATTED)?;
    let control = reader.view(local + 0x10, 1, 0x80, RAW)?;
    let values = reader.view(local + 0x50, 1, 0x120, RAW)?;
    let state = reader.view(scene + 0x370, 0x800, 1, FORMATTED)?;
    let frame = reader.pointer(local + 0xc0)?;
    let draw = reader.pointer(local + 0xc8)?;
    let light = reader.pointer(scene + 0x11a0)?;
    let fallback = reader.take::<16>(frame + 0xa0)?;
    let light_constants = reader.take::<24>(light + 0x20)?;
    let motion = reader.take::<8>(values + 0x8)?;
    let viewport = reader.take::<8>(values + 0x44)?;
    let intensity = reader.take::<4>(control)?;
    let invert = reader.take::<4>(control + 0x20)?;
    let depth_scale = reader.take::<4>(state + 0x52c)?;
    let dither_phase = reader.take::<4>(state + 0x5f0)?;
    if ![&fallback[..], &light_constants, &motion]
        .into_iter()
        .flat_map(|bytes| bytes.chunks_exact(4))
        .all(|word| f32::from_le_bytes(word.try_into().unwrap()).is_finite())
        || words::<1>(&intensity) != [1.0_f32.to_bits()]
        || words::<1>(&invert) != [0]
        || words::<1>(&depth_scale) != [1.0_f32.to_bits()]
        || !dither_phases.contains(&words::<1>(&dither_phase)[0])
        || words::<2>(&viewport) != [2560.0_f32.to_bits(), 1440.0_f32.to_bits()]
    {
        return Err("indexed world pixel scalar controls differ from the measured raster".into());
    }

    let constants = reader.take::<PS390E_CONSTANT_BYTES>(draw)?;
    if !constants[0x10..0x30]
        .chunks_exact(4)
        .all(|word| f32::from_le_bytes(word.try_into().unwrap()).is_finite())
    {
        return Err("indexed world sampled draw constants must be finite".into());
    }
    let slots = select(&constants, TEXTURE_RECORDS)?;
    // The witness selects the actual table entries. Compare it with the raw
    // shader loads before fetching a descriptor, so an invalid witness cannot
    // stage one view while leaving another original slot missing.
    if slots != words::<3>(&constants[0x38..]) || slots.iter().any(|&slot| slot >= TEXTURE_RECORDS)
    {
        return Err(
            "indexed world GPU material slots differ from the checked draw constants".into(),
        );
    }

    let textures = [
        reader.texture(material_table + u64::from(slots[0]) * 32, bc1_controls)?,
        reader.texture(material_table + u64::from(slots[1]) * 32, bc1_controls)?,
        reader.texture(material_table + u64::from(slots[2]) * 32, bc7_controls)?,
        reader.texture(local + 0x80, BC5_CONTROLS)?,
    ];
    for texture in &textures {
        let range = texture.guest_range();
        if reader
            .inputs
            .iter()
            .any(|(base, bytes)| range.start < *base + bytes.len() as u64 && *base < range.end)
        {
            return Err(
                "indexed world sampled image overlaps a captured scalar or descriptor".into(),
            );
        }
        texture.upload()?;
    }

    Ok(Ps390ePlan {
        inputs: reader.inputs,
        textures,
    })
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn checked_range(base: u64, len: u64, alignment: u64) -> Result<(), String> {
    if base < 4096 || base >= GUEST_LIMIT || base % alignment != 0 || len > GUEST_LIMIT - base {
        return Err(format!(
            "invalid indexed world pixel span {base:#x}+{len:#x}"
        ));
    }
    Ok(())
}

struct Capture<F> {
    read: F,
    inputs: Vec<(u64, Vec<u8>)>,
}

impl<F: FnMut(Ps390eReadKind, u64, &mut [u8]) -> Result<(), String>> Capture<F> {
    fn take<const N: usize>(&mut self, va: u64) -> Result<[u8; N], String> {
        checked_range(va, N as u64, 4)?;
        let mut bytes = [0; N];
        (self.read)(Ps390eReadKind::Ordinary, va, &mut bytes)?;
        self.inputs.push((va, bytes.to_vec()));
        Ok(bytes)
    }

    fn pointer(&mut self, va: u64) -> Result<u64, String> {
        let [lo, hi] = words(&self.take::<8>(va)?);
        let base = address(lo, hi);
        checked_range(base, 8, 8)?;
        Ok(base)
    }

    fn view(&mut self, va: u64, stride: u32, count: u32, flags: u32) -> Result<u64, String> {
        let [lo, high_stride, records, control] = words(&self.take::<16>(va)?);
        let base = address(lo, high_stride & 0xffff);
        if high_stride >> 16 != stride || records != count || control != flags {
            return Err(format!(
                "indexed world pixel V# {va:#x} differs from the checked view"
            ));
        }
        checked_range(base, u64::from(stride) * u64::from(count), 4)?;
        Ok(base)
    }

    fn texture(&mut self, va: u64, expected: [u32; 8]) -> Result<Ps390eTexture, String> {
        let view = TSharp(words(&self.take::<32>(va)?));
        let mut controls = view.0;
        controls[0] = 0;
        controls[1] &= !0xff;
        if controls != expected {
            return Err(format!(
                "indexed world pixel T# {va:#x} differs from the measured view"
            ));
        }
        let base = view.base_field();
        let extent = [view.width(), view.height()];
        let bytes = if view.format() == 169 {
            TextureUpload::world_bc1_capture_bytes(view, base, extent)?
        } else {
            TextureUpload::block_compressed_capture_bytes(view.0, base, extent)?
        };
        checked_range(base, bytes, 4096)?;
        let mut storage = vec![0; bytes as usize];
        (self.read)(Ps390eReadKind::SampledImage, base, &mut storage)?;
        Ok(Ps390eTexture {
            descriptor_va: va,
            view,
            storage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::PathBuf};

    struct Fixture {
        code: Vec<u32>,
        user: [u32; 8],
        spans: Vec<(u64, Vec<u8>)>,
    }

    impl Fixture {
        fn load() -> Self {
            let dir = PathBuf::from(std::env::var_os("PS390E_CAPTURE").unwrap());
            let bytes = |name| fs::read(dir.join(name)).unwrap();
            let code = bytes("PS_390ebd89de223b84.bin")
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let mut user = [0; 8];
            for pair in bytes("shader-register-values.bin").chunks_exact(8) {
                let [offset, value] = words(pair);
                if (0xc..0x14).contains(&offset) {
                    user[(offset - 0xc) as usize] = value;
                }
            }
            let manifest = fs::read_to_string(dir.join("manifest.txt")).unwrap();
            let spans = manifest
                .lines()
                .filter_map(|line| {
                    let mut fields = line.split_whitespace();
                    let name = fields.next()?;
                    if !name.starts_with("indexed-") || fields.next()? != "VA" {
                        return None;
                    }
                    let base = u64::from_str_radix(fields.next()?.strip_prefix("0x")?, 16).ok()?;
                    assert_eq!(fields.next()?, "size");
                    let size: usize = fields.next()?.parse().ok()?;
                    assert_eq!(fields.next()?, "written");
                    let written: usize = fields.next()?.parse().ok()?;
                    let data = bytes(name);
                    assert_eq!(written, size);
                    assert_eq!(data.len(), size);
                    Some((base, data))
                })
                .collect();
            Self { code, user, spans }
        }

        fn read(&self, _: Ps390eReadKind, address: u64, bytes: &mut [u8]) -> Result<(), String> {
            let mut covered = vec![false; bytes.len()];
            let end = address + bytes.len() as u64;
            for (base, data) in &self.spans {
                let start = address.max(*base);
                let end = end.min(*base + data.len() as u64);
                if start >= end {
                    continue;
                }
                let source = &data[(start - base) as usize..(end - base) as usize];
                let offset = (start - address) as usize;
                for (i, &byte) in source.iter().enumerate() {
                    if covered[offset + i] && bytes[offset + i] != byte {
                        return Err("original snapshot contains inconsistent alias bytes".into());
                    }
                    bytes[offset + i] = byte;
                    covered[offset + i] = true;
                }
            }
            if covered.iter().all(|&byte| byte) {
                Ok(())
            } else {
                Err(format!("original PS390E span missing at {address:#x}"))
            }
        }
    }

    #[test]
    #[ignore = "requires the private original PS390E capture"]
    fn original_0071_binds_four_sampled_views() {
        let fixture = Fixture::load();
        let select = |constants: &[u8; PS390E_CONSTANT_BYTES], count| {
            assert_eq!(count, 0x2_0000);
            assert_eq!(words::<3>(&constants[0x38..]), [0x3cf0, 0x3cef, 0x3cee]);
            // A recorded expected result for CPU-only validation. Live uses the GPU witness.
            Ok([0x3cf0, 0x3cef, 0x3cee])
        };
        let read = |kind, address, bytes: &mut [u8]| fixture.read(kind, address, bytes);
        let plan = prepare_ps390e(&fixture.code, &fixture.user, read, select).unwrap();
        let bindings = plan.textures().each_ref().map(|texture| {
            let range = texture.guest_range();
            assert!(texture.upload().is_ok());
            (
                texture.descriptor_va(),
                range.start,
                range.end - range.start,
            )
        });
        assert_eq!(
            bindings,
            [
                (0x10042f3da0, 0x804dfba4000, 0xb000),
                (0x10042f3d80, 0x804dff40000, 0xb000),
                (0x10042f3d60, 0x804dfed8000, 0x6000),
                (0x104c89fe48, 0x80611e14000, 0x16000),
            ],
        );
        assert!(
            prepare_ps390e(&fixture.code, &fixture.user, read, |_, _| Ok([
                0x2_0000, 0, 0
            ]))
            .is_err()
        );
        let mut changed_code = fixture.code.clone();
        changed_code[2] ^= 1;
        assert!(
            prepare_ps390e(
                &changed_code,
                &fixture.user,
                |_, _, _| panic!("digest must fail before guest reads"),
                select,
            )
            .is_err()
        );
        let missing = |kind, address, bytes: &mut [u8]| {
            if kind == Ps390eReadKind::SampledImage && address == 0x804dfed8000 {
                return fixture.read(kind, address + 0x56000, bytes);
            }
            fixture.read(kind, address, bytes)
        };
        assert!(prepare_ps390e(&fixture.code, &fixture.user, missing, select).is_err());
        let altered = |kind, address, bytes: &mut [u8]| {
            fixture.read(kind, address, bytes)?;
            if address == 0x10042f3d60 {
                bytes[12] ^= 1; // Unexpected BC7 component swizzle.
            }
            Ok(())
        };
        assert!(prepare_ps390e(&fixture.code, &fixture.user, altered, select).is_err());
    }
}
