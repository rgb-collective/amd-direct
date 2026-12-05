//! Ordered resource snapshots for the checked three-instance indexed world draws.
use crate::{gfx::IndexedWorldProfile, guest_texture::TSharp, tile};
use sha2::{Digest, Sha256};

const GEOMETRY_7756_HASH: [u8; 32] = [
    0x34, 0x49, 0x99, 0xda, 0x8c, 0xc9, 0x08, 0x00, 0xa4, 0xe7, 0xe0, 0xe3, 0x22, 0x40, 0xde, 0x2d,
    0xe7, 0x3c, 0x20, 0xc8, 0xa1, 0x33, 0x40, 0xb4, 0xe0, 0xfd, 0xf4, 0xe9, 0xde, 0x2a, 0xca, 0xb9,
];
const GEOMETRY_2897_HASH: [u8; 32] = [
    0xae, 0x62, 0x47, 0x5b, 0xf6, 0xfe, 0x0e, 0x57, 0x73, 0xf7, 0x1a, 0xde, 0x56, 0x79, 0xab, 0xf9,
    0xfa, 0xf6, 0x11, 0xb6, 0xc9, 0xf1, 0x1a, 0xc7, 0x98, 0x5d, 0x59, 0x2a, 0x8b, 0x29, 0x82, 0x15,
];
const ADDRESS_LIMIT: u64 = 1 << 48;
const IMMUTABLE_LIMIT: usize = 16 << 20;
const TEXTURE_RECORDS: u32 = 0x20000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    Immutable,
    RetiredRemap,
    Image,
}

#[derive(Debug)]
pub struct Window {
    pub address: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
pub struct Image {
    pub descriptor_va: u64,
    pub descriptor: TSharp,
    pub original: [u8; 32],
    pub data: Window,
}

impl Image {
    /// Keeps the checked original address with the GFX1036 resource-level bit enabled.
    pub fn native_descriptor(&self) -> TSharp {
        let mut descriptor = self.descriptor;
        descriptor.0[2] |= 1 << 31;
        descriptor
    }
}

pub struct SelectionInput<'a> {
    pub indices: &'a [u8],
    pub packed: &'a [u8],
    pub remap: &'a [u8],
    pub instances: u32,
    pub model_records: u32,
    pub wind: &'a [u8],
    pub particle_records: u32,
    pub layer_prefix: &'a [u8],
    pub layer_records: u32,
    pub draw_constants: &'a [u8],
    pub texture_records: u32,
}

pub struct Selection {
    pub model_mask: u32,
    pub particle_count: u32,
    pub pixel_slots: [u32; 3],
    pub layer_slots: Vec<u32>,
}

pub struct GeometryPlan {
    pub ordinary: Vec<Window>,
    pub images: Vec<Image>,
    pub texture_table: u64,
    pub scene: u64,
    pub local: u64,
    pub frame: u64,
    pub constants: u64,
    pub pixel_slots: [u32; 3],
}

impl GeometryPlan {
    /// Immutable source windows at their original guest addresses, including image storage
    /// and original T# bytes. Apply each image's native descriptor at `descriptor_va`
    /// after merging equal overlaps from the geometry and pixel plans.
    pub fn inputs(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.ordinary
            .iter()
            .map(|window| (window.address, window.bytes.as_slice()))
            .chain(self.images.iter().flat_map(|image| {
                [
                    (image.descriptor_va, image.original.as_slice()),
                    (image.data.address, image.data.bytes.as_slice()),
                ]
            }))
    }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("checked window"))
}

fn pointer(lo: u32, hi: u32) -> Result<u64, String> {
    if hi >> 16 != 0 {
        return Err("GS7756 raw pointer exceeds 48 bits".into());
    }
    Ok(u64::from(lo) | u64::from(hi) << 32)
}

#[derive(Clone, Copy)]
struct View {
    address: u64,
    stride: u32,
    count: u32,
}

impl View {
    fn read(bytes: &[u8], at: usize, stride: u32, controls: u32) -> Result<Self, String> {
        let packed = word(bytes, at + 4);
        let count = word(bytes, at + 8);
        if packed >> 16 != stride || word(bytes, at + 12) != controls || count == 0 {
            return Err(format!(
                "GS7756 V# +{at:#x} stride, count or controls differ"
            ));
        }
        let address = pointer(word(bytes, at), packed & 0xffff)?;
        if address < 0x1000 || u64::from(stride) * u64::from(count) > ADDRESS_LIMIT - address {
            return Err(format!("GS7756 V# +{at:#x} address range is invalid"));
        }
        Ok(Self {
            address,
            stride,
            count,
        })
    }

    fn window(self, at: u64, bytes: usize) -> Result<u64, String> {
        let len = u64::from(self.stride) * u64::from(self.count);
        if at > len || bytes as u64 > len - at {
            return Err("GS7756 candidate resource exceeds its typed V# bounds".into());
        }
        Ok(self.address + at)
    }
}

struct Reader<F> {
    read: F,
    bytes: usize,
}

impl<F: FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn get(&mut self, kind: ReadKind, address: u64, bytes: usize) -> Result<Window, String> {
        if address < 0x1000
            || address >= ADDRESS_LIMIT
            || !address.is_multiple_of(4)
            || bytes == 0
            || bytes as u64 > ADDRESS_LIMIT - address
            || bytes > IMMUTABLE_LIMIT - self.bytes
        {
            return Err(format!(
                "GS7756 snapshot at {address:#x}+{bytes:#x} is outside its bound"
            ));
        }
        let mut data = vec![0; bytes];
        (self.read)(kind, address, &mut data)
            .map_err(|e| format!("GS7756 {kind:?} at {address:#x}+{bytes:#x}: {e}"))?;
        self.bytes += bytes;
        Ok(Window {
            address,
            bytes: data,
        })
    }

    fn scalar(&mut self, address: u64, bytes: usize) -> Result<Window, String> {
        self.get(ReadKind::Immutable, address, bytes)
    }

    fn image(
        &mut self,
        descriptor_va: u64,
        layout_words: &[u32; 7],
        extent: usize,
    ) -> Result<Image, String> {
        let view = self.scalar(descriptor_va, 32)?;
        let descriptor = TSharp(std::array::from_fn(|i| word(&view.bytes, i * 4)));
        let mut shape: [u32; 7] = descriptor.0[1..].try_into().unwrap();
        shape[0] &= !0xff; // Preserve the descriptor's guest VA and admit its checked shape.
        if shape != *layout_words || !tile::same_on_every_gfx10(descriptor.tile_mode()) {
            return Err(format!(
                "GS7756 sampled T# layout differs at {descriptor_va:#x}"
            ));
        }
        let format = tile::format(descriptor.format()).ok_or("GS7756 sampled format is absent")?;
        let surface = descriptor.surface(format, descriptor.max_mip() + 1, 1)?;
        let layout = tile::Layout::new(&surface)?;
        let address = descriptor.base_field();
        if layout.total_size != extent as u64
            || !address.is_multiple_of(u64::from(layout.base_align))
        {
            return Err(format!(
                "GS7756 sampled extent differs at {descriptor_va:#x}: computed {:#x}, expected {extent:#x}",
                layout.total_size
            ));
        }
        let data = self.get(ReadKind::Image, address, extent)?;
        Ok(Image {
            descriptor_va,
            descriptor,
            original: view.bytes.try_into().unwrap(),
            data,
        })
    }
}

const FIXED_IMAGES: &[(u64, [u32; 7], usize)] = &[
    (
        0x0930,
        [0xc3800000, 0x0080007f, 0x90500f2e, 0, 0x00700000, 0, 0],
        0x110000,
    ),
    (
        0x0990,
        [0xc4700000, 0x000fc00f, 0xa0500fac, 0x3f, 0x00700000, 0, 0],
        0x200000,
    ),
    (
        0x0c90,
        [0xc0700000, 0x01b4c17f, 0x90500204, 0, 0x00700000, 0, 0],
        0x528000,
    ),
    (
        0x0d50,
        [0xca900000, 0x001fc01f, 0x90550fac, 0, 0x00700050, 0, 0],
        0x3000,
    ),
    (
        0x0d90,
        [0xc4700000, 0x000fc00f, 0xa0500fac, 0x1f, 0x00700000, 0, 0],
        0x100000,
    ),
    (
        0x10d0,
        [0xcb500000, 0x007fc07f, 0x90590fac, 0, 0x00700090, 0, 0],
        0x56000,
    ),
    (
        0x1110,
        [0xcb500000, 0x000fc00f, 0x90560fac, 0, 0x00700060, 0, 0],
        0x2000,
    ),
    (
        0x1130,
        [0xc4700000, 0x000fc00f, 0xa0500fac, 0x3f, 0x00700000, 0, 0],
        0x200000,
    ),
];
const LAYER_IMAGE: [u32; 7] = [0xca900000, 0x00ffc0ff, 0x905a0fac, 0, 0x007000a0, 0, 0];

/// Stage bounded original windows for the checked original queue member.
/// `RetiredRemap` must be authenticated against the same visibility receipt as the
/// index arguments. `select` performs the actual index/table traversal on the GPU.
pub fn prepare_7756(
    shader: &[u8],
    user: [u32; 8],
    args: [u32; 5],
    indices: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(SelectionInput<'_>) -> Result<Selection, String>,
) -> Result<GeometryPlan, String> {
    prepare_geometry(
        IndexedWorldProfile::Gs7756Ps390e,
        shader,
        user,
        args,
        indices,
        read,
        select,
    )
}

/// Stages original GS2897 resources. The retired remap read must be owned by
/// the completed visibility publication supplying the original instance count.
pub fn prepare_2897(
    shader: &[u8],
    user: [u32; 8],
    args: [u32; 5],
    indices: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(SelectionInput<'_>) -> Result<Selection, String>,
) -> Result<GeometryPlan, String> {
    prepare_geometry(
        IndexedWorldProfile::Gs2897PsB591,
        shader,
        user,
        args,
        indices,
        read,
        select,
    )
}

fn prepare_geometry(
    profile: IndexedWorldProfile,
    shader: &[u8],
    user: [u32; 8],
    args: [u32; 5],
    indices: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(SelectionInput<'_>) -> Result<Selection, String>,
) -> Result<GeometryPlan, String> {
    let (shader_words, shader_hash, index_count, packed_limit, name) = match profile {
        IndexedWorldProfile::Gs7756Ps390e => (2232, GEOMETRY_7756_HASH, 6, 0x90, "GS7756"),
        IndexedWorldProfile::Gs2897PsB591 => (2280, GEOMETRY_2897_HASH, 48, 0x1e0, "GS2897"),
    };
    if shader.len() != shader_words * 4
        || Sha256::digest(shader)[..] != shader_hash
        || args != [index_count, 3, 0, 0, 0]
        || indices.len() != index_count as usize * 2
    {
        return Err(format!("{name} shader identity or ordered launch differs"));
    }
    let [g0, g1, s0, s1, l0, l1, p0, p1] = user;
    let global = pointer(g0, g1)?;
    let scene = pointer(s0, s1)?;
    let local = pointer(l0, l1)?;
    let packed_address = (u64::from(p1 & 0xfff) << 36) | (u64::from(p0) << 4);
    let packed_bytes = (p1 >> 12) << 4;
    if [global, scene, local]
        .into_iter()
        .any(|p| !p.is_multiple_of(8))
        || packed_bytes != packed_limit
    {
        return Err(format!("{name} roots or original packed extent differ"));
    }
    let mut read = Reader { read, bytes: 0 };
    let global_root = read.scalar(global + 0x10, 16)?;
    let texture_table = View::read(&global_root.bytes, 0, 32, 0x5204)?;
    if texture_table.count != TEXTURE_RECORDS {
        return Err("GS7756 texture table capacity differs".into());
    }
    let local_root = read.scalar(local, 0xd0)?;
    let l = &local_root.bytes;
    let foliage = View::read(l, 0, 80, 0x5204)?;
    let controls = View::read(l, 0x20, 1, 0x30005004)?;
    let models = View::read(l, 0x30, 64, 0x5204)?;
    let lut = View::read(l, 0x40, 4, 0x5204)?;
    let leaf = View::read(l, 0x50, 1, 0x30005004)?;
    let remap = View::read(l, 0x60, 4, 0x5204)?;
    let flags = View::read(l, 0x70, 4, 0x5204)?;
    let frame = pointer(word(l, 0xc0), word(l, 0xc4))?;
    let constants = pointer(word(l, 0xc8), word(l, 0xcc))?;
    if models.count != 3 || remap.count != 3 || foliage.count > 0x100 {
        return Err("GS7756 original mesh/remap/foliage extent differs".into());
    }
    let draw = read.scalar(constants, 0x44)?;
    let packed = read.scalar(packed_address, packed_bytes as usize)?;
    let stream = word(&packed.bytes, 0);
    if ((stream >> 7) & !3, (stream >> 3) & 60, stream & 7) != (96, 12, 3) {
        return Err("GS7756 packed position format differs".into());
    }
    let remap_words = read.get(ReadKind::RetiredRemap, remap.window(0, 12)?, 12)?;
    let wind_root = read.scalar(scene + 0x1c0, 16)?;
    let wind_view = View::read(&wind_root.bytes, 0, 680, 0x5204)?;
    let wind = read.scalar(wind_view.window(0, 0x550)?, 0x550)?;
    let particle_root = read.scalar(scene + 0x200, 16)?;
    let particle = View::read(&particle_root.bytes, 0, 60, 0x5204)?;
    let layer_root = read.scalar(scene + 0x530, 16)?;
    let layers = View::read(&layer_root.bytes, 0, 144, 0x5204)?;
    if particle.count != 2 || layers.count != 4 {
        return Err("GS7756 particle/layer table capacities differ".into());
    }
    let layer_rows = read.scalar(layers.window(0, 0x120)?, 0x120)?;
    let selection = select(SelectionInput {
        indices,
        packed: &packed.bytes,
        remap: &remap_words.bytes,
        instances: args[1],
        model_records: models.count,
        wind: &wind.bytes,
        particle_records: particle.count,
        layer_prefix: &layer_rows.bytes,
        layer_records: layers.count,
        draw_constants: &draw.bytes,
        texture_records: texture_table.count,
    })?;
    if selection.model_mask == 0
        || selection.model_mask >> models.count != 0
        || selection.particle_count > particle.count
        || selection.layer_slots.len() > 2
        || selection
            .pixel_slots
            .into_iter()
            .chain(selection.layer_slots.iter().copied())
            .any(|slot| slot >= texture_table.count)
    {
        return Err("GS7756 native selection escaped the captured typed windows".into());
    }

    let lut_base = u64::from(word(&draw.bytes, 0x30)) * 0x500;
    let lut_data = match profile {
        IndexedWorldProfile::Gs7756Ps390e => {
            // The original clamp gives 0..7, with a possible adjacent cell.
            let bytes = (20 * (8 + 8 * 8) + 1) * 4;
            read.scalar(lut.window(lut_base, bytes)?, bytes)?
        }
        IndexedWorldProfile::Gs2897PsB591 => {
            if lut.count != 0x3e940 {
                return Err("GS2897 LUT differs from its checked full typed view".into());
            }
            lut.window(lut_base, 4)?;
            // Six typed IDXEN reads include a converted per-lane coordinate.
            // Retain the complete bounded V# and its original hardware bounds.
            read.scalar(lut.address, lut.count as usize * 4)?
        }
    };
    // The original scalar selects a four-register position tuple.
    if word(&draw.bytes, 0x34) >= 4 {
        return Err(format!("{name} relative VGPR selector exceeds four tuples"));
    }
    let foliage_index = u64::from(foliage.count - 1) * 80;
    let foliage_row = read.scalar(foliage.window(foliage_index, 80)?, 80)?;
    let leaf_offset = u64::from((word(&foliage_row.bytes, 0) >> 8) & 7) * 16;
    let light_root = read.scalar(scene + 0x370, 16)?;
    let light = View::read(&light_root.bytes, 0, 0x800, 0x5204)?;
    let shared_root = read.scalar(scene + 0x11a0, 8)?;
    let shared = pointer(word(&shared_root.bytes, 0), word(&shared_root.bytes, 4))?;
    let mut ordinary = vec![
        global_root,
        local_root,
        draw,
        packed,
        remap_words,
        wind_root,
        wind,
        particle_root,
        layer_root,
        layer_rows,
        lut_data,
        foliage_row,
        light_root,
        shared_root,
        read.scalar(controls.window(0x28, 8)?, 8)?,
        read.scalar(leaf.window(leaf_offset, 16)?, 16)?,
        read.scalar(flags.window(0, 4)?, 4)?,
        read.scalar(light.window(0x608, 4)?, 4)?,
        read.scalar(shared + 0xc, 20)?,
        read.scalar(shared + 0x20, 32)?,
        read.scalar(frame + 0x54, 4)?,
        read.scalar(frame + 0xa0, 64)?,
        read.scalar(frame + 0x160, 64)?,
        read.scalar(frame + 0x1a0, 64)?,
    ];
    for model in 0..models.count {
        if selection.model_mask & (1 << model) != 0 {
            ordinary.push(read.scalar(models.window(u64::from(model) * 64, 64)?, 64)?);
        }
    }
    if selection.particle_count != 0 {
        let bytes = selection.particle_count as usize * 60;
        ordinary.push(read.scalar(particle.window(0, bytes)?, bytes)?);
    }

    let mut images = Vec::new();
    for (offset, shape, bytes) in FIXED_IMAGES {
        images.push(read.image(scene + offset, shape, *bytes)?);
    }
    for &slot in &selection.layer_slots {
        let at = texture_table.window(u64::from(slot) * 32, 32)?;
        if images.iter().all(|image| image.descriptor_va != at) {
            images.push(read.image(at, &LAYER_IMAGE, 0xab000)?);
        }
    }
    Ok(GeometryPlan {
        ordinary,
        images,
        texture_table: texture_table.address,
        scene,
        local,
        frame,
        constants,
        pixel_slots: selection.pixel_slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires private ordered GS7756 original capture"]
    fn original_7756_captures_every_geometry_window() {
        let root = std::path::PathBuf::from(std::env::var_os("INDEXED_WORLD_7756").unwrap());
        let read_file = |name| std::fs::read(root.join(name)).unwrap();
        let manifest = std::fs::read_to_string(root.join("manifest.txt")).unwrap();
        let records = manifest
            .lines()
            .filter_map(|line| {
                let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
                let [name, "VA", address, "size", bytes, "written", written] = fields.as_slice()
                else {
                    return None;
                };
                let address = u64::from_str_radix(address.strip_prefix("0x").unwrap(), 16).unwrap();
                if address == 0 {
                    return None;
                }
                assert_eq!(bytes, written);
                let data = read_file(*name);
                assert_eq!(data.len(), bytes.parse::<usize>().unwrap());
                Some(Window {
                    address,
                    bytes: data,
                })
            })
            .collect::<Vec<_>>();
        let sh = read_file("shader-register-values.bin");
        let user = std::array::from_fn(|i| {
            sh.chunks_exact(8)
                .find(|row| word(row, 0) == 0x8c + i as u32)
                .map(|row| word(row, 4))
                .unwrap()
        });
        let arguments = read_file("indexed-indirect-arguments-ordered.bin");
        let args = std::array::from_fn(|i| word(&arguments, i * 4));
        let indices = read_file("indexed-indirect-u16-storage-at-rejection.bin");
        let shader = read_file("GS_77560f8a0144a150.bin");
        let snapshot = |kind: ReadKind, address: u64, data: &mut [u8]| {
            let mut present = vec![false; data.len()];
            for record in &records {
                let start = address.max(record.address);
                let end =
                    (address + data.len() as u64).min(record.address + record.bytes.len() as u64);
                if start >= end {
                    continue;
                }
                let source = (start - record.address) as usize;
                let dest = (start - address) as usize;
                let len = (end - start) as usize;
                for i in 0..len {
                    if present[dest + i] {
                        assert_eq!(data[dest + i], record.bytes[source + i]);
                    }
                    data[dest + i] = record.bytes[source + i];
                    present[dest + i] = true;
                }
            }
            match present.iter().position(|&byte| !byte) {
                None => Ok(()),
                Some(at) => Err(format!(
                    "missing actual capture {kind:?} {address:#x}+{:#x} at {:#x}",
                    data.len(),
                    address + at as u64
                )),
            }
        };
        let oracle = |input: SelectionInput<'_>| {
            assert_eq!(input.indices, [0, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0]);
            assert_eq!(
                (
                    input.instances,
                    input.model_records,
                    input.particle_records,
                    input.layer_records
                ),
                (3, 3, 2, 4)
            );
            let remaps = input
                .remap
                .chunks_exact(4)
                .map(|r| word(r, 0))
                .collect::<Vec<_>>();
            assert_eq!(remaps, [0xffff0000, 0xffff0001, 0xffff0002]);
            for vertex in input.packed[96..].chunks_exact(12) {
                assert!((0..3).all(|i| f32::from_bits(word(vertex, i * 4)).is_finite()));
            }
            let model_mask = remaps
                .into_iter()
                .fold(0u32, |mask, raw| mask | 1 << (raw & 0xffff));
            let layer_slots = (0..word(input.wind, 0))
                .map(|i| word(input.layer_prefix, i as usize * 144 + 0x8c))
                .collect();
            Ok(Selection {
                model_mask,
                particle_count: word(input.wind, 0x11c),
                pixel_slots: std::array::from_fn(|i| word(input.draw_constants, 0x38 + 4 * i)),
                layer_slots,
            })
        };
        let plan = prepare_7756(&shader, user, args, &indices, snapshot, oracle).unwrap();
        let bad_remap = prepare_7756(
            &shader,
            user,
            args,
            &indices,
            |kind, address, data| {
                if kind == ReadKind::RetiredRemap {
                    return Err("controlled missing receipt".into());
                }
                snapshot(kind, address, data)
            },
            |_| panic!("unretired remap reached native selector"),
        );
        assert!(
            bad_remap
                .err()
                .is_some_and(|e| e.contains("controlled missing receipt"))
        );
        let bad_volume = prepare_7756(
            &shader,
            user,
            args,
            &indices,
            |kind, address, data| {
                snapshot(kind, address, data)?;
                if address == 0x100d3eb6a0 {
                    data[16] ^= 0x20;
                }
                Ok(())
            },
            oracle,
        );
        assert!(
            bad_volume
                .err()
                .is_some_and(|e| e.contains("sampled T# layout differs"))
        );
        assert_eq!(plan.images.len(), 10);
        assert_eq!(plan.pixel_slots, [0x3cf0, 0x3cef, 0x3cee]);
        assert!(plan.ordinary.iter().any(|r| r.address == 0x80445cec440));
    }
}
