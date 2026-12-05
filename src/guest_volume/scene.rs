//! PS5 scene texture dispatches that follow the initial light clustering fence.

use super::{
    ImageView, Output, Request, address, checked_range, dwords, exact_span, native, overlap,
    propagation::{address_words, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::tile::{self, Layout};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SCENE_DWORDS: [usize; 10] = [192, 272, 472, 256, 732, 732, 840, 512, 456, 620];
pub const SCENE_SRT_BYTES: [usize; 10] =
    [0x30, 0x130, 0x20, 0x60, 0x60, 0x28, 0xc8, 0x158, 0x20, 0x70];
const GUARD: usize = 4096;
const POISON: u8 = 0xa5;

struct Profile {
    sha: [u8; 32],
    groups: [u32; 3],
    threads: [u32; 3],
    rsrc: [u32; 2],
    initiator: u32,
    constants: [usize; 2],
    extra: &'static [MemorySpec],
    native: [u32; 2],
    inputs: &'static [ImageSpec],
    outputs: &'static [ImageSpec],
}

#[derive(Clone, Copy)]
struct ImageSpec {
    offset: usize,
    shared: bool,
    size: [u32; 3],
    format: u32,
    tile: u32,
    selectors: u32,
    last_mip: u32,
    image_type: u32,
}

impl ImageSpec {
    const fn local(offset: usize, size: [u32; 3], format: u32, tile: u32, selectors: u32) -> Self {
        Self {
            offset,
            shared: false,
            size,
            format,
            tile,
            selectors,
            last_mip: 0,
            image_type: if size[2] == 1 { 9 } else { 10 },
        }
    }

    const fn shared(mut self) -> Self {
        self.shared = true;
        self
    }

    const fn with_mips(mut self, last_mip: u32) -> Self {
        self.last_mip = last_mip;
        self
    }

    const fn with_type(mut self, image_type: u32) -> Self {
        self.image_type = image_type;
        self
    }

    fn checked(self, raw: TSharp) -> Result<ImageView, String> {
        let [width, height, depth] = self.size;
        let [w, h] = [width - 1, height - 1];
        let words = [
            (w & 3) << 30 | self.format << 20,
            h << 14 | w >> 2,
            self.image_type << 28 | self.tile << 20 | self.last_mip << 16 | self.selectors,
            depth - 1,
            0x0070_0000 | self.last_mip << 4,
            0,
            0,
        ];
        let mut observed: [u32; 7] = raw.0[1..].try_into().unwrap();
        observed[0] &= !0xff;
        if observed != words {
            return Err(format!(
                "scene T# at {:#x} differs from its verified storage T#",
                self.offset
            ));
        }
        let format = tile::format(self.format).ok_or("unknown scene texture format")?;
        let guest = Layout::new(&raw.surface(format, self.last_mip + 1, 1)?)?;
        let guest_range = checked_range(
            raw.base_field(),
            guest.total_size,
            u64::from(guest.base_align),
        )?;
        Ok(ImageView {
            srt_offset: self.offset,
            guest_range,
            extent: self.size,
            format: self.format,
            raw,
            linear: guest.clone(),
            guest,
        })
    }
}

const SIZE_256: [u32; 3] = [256, 256, 1];
const R8: ImageSpec = ImageSpec::local(0xf0, SIZE_256, 1, tile::S_256B, 0x204);
const RGBA8: ImageSpec = ImageSpec::local(0x110, SIZE_256, 56, tile::S_256B, 0xfac);
const CLOUD_MASK: ImageSpec = ImageSpec::local(0x30, SIZE_256, 177, tile::S_4KB, 0x22c);
const CLOUD_DETAIL: ImageSpec = ImageSpec::local(0x70, SIZE_256, 181, tile::S_4KB, 0xfac);
const BC1_CLOUD_MASK: ImageSpec = ImageSpec::local(0x30, [4, 4, 1], 169, tile::S_4KB, 0xfac);
const BC1_CLOUD_DETAIL: ImageSpec =
    ImageSpec::local(0x70, SIZE_256, 169, tile::S_4KB, 0xfac).with_mips(8);
const SCENE_LUT: ImageSpec = ImageSpec::local(0x40, [256, 64, 1], 50, tile::S_256B, 0xfac);
const PACKED_SKY: ImageSpec = ImageSpec::local(0x40, [32, 32, 1], 20, tile::S_256B, 0x204);
const VOLUME_ATLAS: ImageSpec = ImageSpec::local(0, [256, 256, 16], 56, tile::S_4KB, 0xfac);
const NOISE_VOLUME: ImageSpec = ImageSpec::local(0x1f0, [128, 128, 128], 177, tile::S_4KB, 0x22c)
    .shared()
    .with_mips(7);
const SCATTER_VOLUME: ImageSpec = ImageSpec::local(0x30, [80, 45, 64], 20, tile::S_4KB, 0x204);

#[derive(Clone, Copy)]
enum MemoryKind {
    Pointer,
    Buffer {
        stride: usize,
        records: u32,
        flags: u32,
    },
}

#[derive(Clone, Copy)]
struct MemorySpec {
    shared: bool,
    offset: usize,
    bytes: usize,
    kind: MemoryKind,
}

impl MemorySpec {
    const fn pointer(shared: bool, offset: usize, bytes: usize) -> Self {
        Self {
            shared,
            offset,
            bytes,
            kind: MemoryKind::Pointer,
        }
    }

    const fn buffer(
        shared: bool,
        offset: usize,
        bytes: usize,
        stride: usize,
        records: u32,
        flags: u32,
    ) -> Self {
        Self {
            shared,
            offset,
            bytes,
            kind: MemoryKind::Buffer {
                stride,
                records,
                flags,
            },
        }
    }

    const fn descriptor_bytes(self) -> usize {
        match self.kind {
            MemoryKind::Pointer => 8,
            MemoryKind::Buffer { .. } => 16,
        }
    }
}

const PROFILES: [Profile; SCENE_DWORDS.len()] = [
    Profile {
        sha: [
            0x4e, 0x42, 0x51, 0xa3, 0xc7, 0x02, 0x13, 0xb8, 0x18, 0x6a, 0x42, 0x34, 0x97, 0xc1,
            0x0c, 0xac, 0xe8, 0x7f, 0x4c, 0x29, 0xc2, 0xb5, 0xc2, 0x19, 0x67, 0x7c, 0x2e, 0x36,
            0x3c, 0xa1, 0x23, 0x1a,
        ],
        groups: [32, 32, 1],
        threads: [8, 8, 1],
        rsrc: [0x402c_0143, 0x98a],
        initiator: 0x41,
        constants: [0xb60, 0xab0],
        extra: &[],
        native: [272, 16],
        inputs: &[
            ImageSpec::local(0x130, [512, 512, 1], 175, tile::S_4KB, 0x204).shared(),
            ImageSpec::local(0x290, [1024, 1024, 1], 169, tile::S_4KB, 0xfac)
                .shared()
                .with_mips(10),
            ImageSpec::local(0x7b0, SIZE_256, 181, tile::S_4KB, 0xfac).shared(),
            ImageSpec::local(0x9f0, [1024, 1024, 1], 169, tile::S_4KB, 0xfac)
                .shared()
                .with_mips(10),
        ],
        outputs: &[ImageSpec::local(0x10, SIZE_256, 36, tile::S_256B, 0x3ac)],
    },
    Profile {
        sha: [
            0x14, 0xc1, 0x4c, 0x6a, 0xe6, 0x86, 0x0d, 0xa5, 0x12, 0x64, 0x90, 0x49, 0x3d, 0x24,
            0x90, 0xaf, 0x21, 0x24, 0xd6, 0x1e, 0xf2, 0x14, 0x13, 0x33, 0xdf, 0xfe, 0x8e, 0x46,
            0x5d, 0xf4, 0x51, 0x64,
        ],
        groups: [32, 32, 1],
        threads: [8, 8, 1],
        rsrc: [0x402c_0206, 0x98a],
        initiator: 0x41,
        constants: [0xb60, 0xd48],
        extra: &[],
        native: [352, 29],
        inputs: &[
            ImageSpec::local(0x10, [128, 128, 1], 181, tile::S_4KB, 0xfac),
            CLOUD_MASK,
            ImageSpec {
                offset: 0x50,
                ..CLOUD_MASK
            },
            CLOUD_DETAIL,
            ImageSpec {
                offset: 0x90,
                ..CLOUD_DETAIL
            },
            ImageSpec {
                offset: 0xb0,
                ..CLOUD_MASK
            },
            ImageSpec {
                offset: 0xd0,
                ..CLOUD_DETAIL
            },
        ],
        outputs: &[R8, RGBA8],
    },
    Profile {
        sha: [
            0x44, 0xe3, 0xb4, 0x6d, 0x54, 0x1b, 0x6c, 0x94, 0x42, 0x03, 0x83, 0xa9, 0xa0, 0x9d,
            0x53, 0x75, 0x9d, 0x6f, 0x09, 0xdb, 0x17, 0xab, 0x8b, 0x78, 0xaa, 0x10, 0x84, 0xf1,
            0xb8, 0xc0, 0xa0, 0x89,
        ],
        groups: [64, 64, 4],
        threads: [4, 4, 4],
        rsrc: [0x402c_01c4, 0x1388],
        initiator: 0x41,
        constants: [0xb60, 0xd18],
        extra: &[],
        native: [552, 21],
        inputs: &[
            ImageSpec {
                offset: 0x650,
                ..R8
            }
            .shared(),
            ImageSpec::local(0x6b0, [128, 128, 1], 181, tile::S_4KB, 0xfac).shared(),
            ImageSpec {
                offset: 0x770,
                ..RGBA8
            }
            .shared(),
        ],
        outputs: &[ImageSpec::local(0, [256, 256, 16], 56, tile::S_4KB, 0xfac)],
    },
    Profile {
        sha: [
            0x75, 0x79, 0xd8, 0x38, 0x53, 0xaf, 0x6b, 0x0e, 0x74, 0x7e, 0x3b, 0x0e, 0x61, 0x5a,
            0x98, 0x6a, 0xdf, 0x13, 0xf7, 0xbb, 0x5c, 0xfc, 0x80, 0xc9, 0xe3, 0x35, 0x86, 0x1e,
            0x2f, 0x60, 0x23, 0xbf,
        ],
        groups: [128, 2, 1],
        threads: [2, 32, 1],
        rsrc: [0x402c_0082, 0x988],
        initiator: 0x8041,
        constants: [0x190, 0x90],
        extra: &[],
        native: [336, 23],
        inputs: &[],
        outputs: &[ImageSpec::local(
            0x40,
            [256, 64, 1],
            50,
            tile::S_256B,
            0xfac,
        )],
    },
    Profile {
        sha: [
            0x2a, 0x43, 0x7a, 0xb3, 0x9d, 0x30, 0x2e, 0x96, 0x2a, 0xa5, 0xad, 0x15, 0x4f, 0xfa,
            0xf6, 0xe0, 0x80, 0x1c, 0xc2, 0x5c, 0x40, 0xf8, 0xd4, 0x50, 0x17, 0xd5, 0xbe, 0x29,
            0x67, 0x54, 0x06, 0x9c,
        ],
        groups: [32, 32, 1],
        threads: [1, 1, 64],
        rsrc: [0x402c0145, 0x19388],
        initiator: 0x8041,
        constants: [0x190, 0xd4],
        native: [940, 49],
        extra: &[],
        inputs: &[ImageSpec {
            offset: 0x20,
            ..SCENE_LUT
        }],
        outputs: &[PACKED_SKY],
    },
    Profile {
        sha: [
            0x9c, 0x1b, 0x58, 0x7f, 0xa7, 0x8a, 0xad, 0x33, 0xd2, 0x62, 0xbb, 0x66, 0x2c, 0x7a,
            0x68, 0xbe, 0xb8, 0xe3, 0x6d, 0x5c, 0xaa, 0x52, 0x35, 0xf6, 0xeb, 0xce, 0x4e, 0x99,
            0x17, 0x1f, 0x69, 0x97,
        ],
        groups: [48, 96, 1],
        threads: [8, 8, 1],
        rsrc: [0x402c0284, 0x10988],
        initiator: 0x8041,
        constants: [0xb60, 0xd54],
        native: [1004, 39],
        extra: &[
            MemorySpec::pointer(false, 0x20, 0x240),
            MemorySpec::buffer(true, 0x80, 0x260, 0x7fc, 1, 0x5204),
            MemorySpec::buffer(true, 0x90, 0x6d4, 0x800, 1, 0x5204),
        ],
        inputs: &[
            NOISE_VOLUME,
            ImageSpec {
                offset: 0x230,
                ..VOLUME_ATLAS
            }
            .shared(),
            ImageSpec::local(0x850, [64, 64, 32], 7, tile::S_4KB, 0x204)
                .shared()
                .with_type(13),
        ],
        outputs: &[ImageSpec::local(0, [768, 768, 1], 71, tile::S_256B, 0xfac)],
    },
    Profile {
        sha: [
            0x43, 0xcc, 0x11, 0xd6, 0x29, 0x72, 0x98, 0x3a, 0xbd, 0x67, 0xfd, 0xc4, 0x8e, 0x93,
            0xf3, 0x82, 0x1c, 0x67, 0x24, 0x88, 0x8a, 0xad, 0x6e, 0x65, 0xd6, 0x10, 0x84, 0xd0,
            0xa1, 0x45, 0xad, 0xad,
        ],
        groups: [6, 54, 1],
        threads: [32, 2, 1],
        rsrc: [0x402c0188, 0x988],
        initiator: 0x8041,
        constants: [0x190, 0xd4],
        native: [1304, 73],
        extra: &[MemorySpec::pointer(false, 0xc0, 0xd0)],
        inputs: &[
            ImageSpec {
                offset: 0,
                format: 132,
                selectors: 0x3ac,
                ..PACKED_SKY
            },
            ImageSpec {
                offset: 0x20,
                ..SCENE_LUT
            },
        ],
        outputs: &[
            ImageSpec::local(0x40, [192, 108, 1], 20, tile::S_256B, 0x204),
            ImageSpec::local(0x80, [192, 108, 1], 20, tile::S_256B, 0x204),
        ],
    },
    Profile {
        sha: [
            0xd9, 0x71, 0xad, 0xde, 0x00, 0x7a, 0xe2, 0x85, 0x96, 0xfb, 0x49, 0x46, 0xc9, 0x7b,
            0x83, 0x5f, 0x0e, 0x55, 0x2a, 0xcc, 0x08, 0xd7, 0x57, 0x4a, 0x6e, 0xae, 0x00, 0x34,
            0xc9, 0xe7, 0x2a, 0x57,
        ],
        groups: [20, 12, 16],
        threads: [4, 4, 4],
        rsrc: [0x402c0183, 0x1388],
        initiator: 0x8041,
        constants: [0x190, 0xd4],
        native: [656, 30],
        extra: &[
            MemorySpec::pointer(true, 0x198, 0x80c),
            MemorySpec::pointer(false, 0x150, 0xd0),
            MemorySpec::buffer(false, 0, 0x34, 1, 0x120, 0x30005004),
        ],
        inputs: &[
            ImageSpec {
                offset: 0x70,
                ..SCENE_LUT
            }
            .shared(),
            ImageSpec {
                offset: 0xd0,
                format: 132,
                selectors: 0x3ac,
                ..PACKED_SKY
            }
            .shared(),
        ],
        outputs: &[
            SCATTER_VOLUME,
            ImageSpec {
                offset: 0x50,
                ..SCATTER_VOLUME
            },
            ImageSpec {
                offset: 0x90,
                ..SCATTER_VOLUME
            },
            ImageSpec {
                offset: 0xb0,
                ..SCATTER_VOLUME
            },
            ImageSpec {
                offset: 0x130,
                ..SCATTER_VOLUME
            },
            // This alias supplies the output extent through image_get_resinfo.
            ImageSpec {
                offset: 0x110,
                ..SCATTER_VOLUME
            },
        ],
    },
    Profile {
        sha: [
            0x50, 0x53, 0xe5, 0xfb, 0x1f, 0x03, 0x4b, 0x85, 0x57, 0x22, 0x07, 0x23, 0xcb, 0x59,
            0x69, 0x34, 0x01, 0xe4, 0x6f, 0xda, 0x1e, 0x92, 0x82, 0x30, 0xfc, 0x82, 0xbe, 0x32,
            0xc9, 0xa0, 0x30, 0x9c,
        ],
        groups: [1, 1, 1],
        threads: [16, 1, 1],
        rsrc: [0x402c0104, 0x88],
        initiator: 0x41,
        constants: [0x190, 0xd8],
        native: [728, 20],
        extra: &[
            MemorySpec::pointer(true, 0x198, 0x91c),
            MemorySpec::buffer(true, 0x30, 0x260, 0x7fc, 1, 0x5204),
        ],
        inputs: &[ImageSpec {
            offset: 0x110,
            ..SCENE_LUT
        }
        .shared()],
        outputs: &[ImageSpec::local(0, [16, 1, 1], 50, tile::LINEAR, 0xfac).with_type(8)],
    },
    Profile {
        sha: [
            0x5c, 0xf0, 0x2c, 0xfa, 0x97, 0x8c, 0x4e, 0x70, 0x71, 0xfe, 0x4f, 0x1a, 0xad, 0x56,
            0x9a, 0xa3, 0xdb, 0xd7, 0x4e, 0xfe, 0x44, 0x7d, 0x98, 0x8e, 0x54, 0x05, 0x3f, 0x99,
            0x85, 0x37, 0x0b, 0x8a,
        ],
        groups: [32, 32, 1],
        threads: [8, 8, 1],
        rsrc: [0x402c0186, 0x898a],
        initiator: 0x41,
        constants: [0xb60, 0xd40],
        native: [828, 29],
        extra: &[MemorySpec::buffer(true, 0x90, 0x614, 0x800, 1, 0x5204)],
        inputs: &[
            ImageSpec::local(0x10, [128, 128, 1], 23, tile::S_256B, 0x22c),
            NOISE_VOLUME,
            ImageSpec {
                offset: 0x230,
                ..VOLUME_ATLAS
            }
            .shared(),
            ImageSpec::local(0x7b0, SIZE_256, 181, tile::S_4KB, 0xfac).shared(),
        ],
        outputs: &[
            ImageSpec { offset: 0x30, ..R8 },
            ImageSpec::local(0x50, [128, 128, 1], 23, tile::S_256B, 0x22c),
        ],
    },
];

pub struct Views {
    pub inputs: Vec<ImageView>,
    pub outputs: Vec<ImageView>,
}

struct Plan {
    views: Views,
    memory: Vec<MemoryBinding>,
    shared_bytes: usize,
    input_slots: Vec<(bool, usize, usize)>,
    output_slots: Vec<(usize, usize)>,
    native: [u32; 2],
}

struct MemoryBinding {
    spec: MemorySpec,
    range: Range<u64>,
    descriptor: Option<[u32; 4]>,
    data: Vec<u8>,
}

fn cloud_storage(local: &[u8]) -> Result<(ImageSpec, ImageSpec), String> {
    let descriptor = |offset| TSharp(dwords(&local[offset..]));
    let mask = descriptor(CLOUD_MASK.offset);
    let detail = descriptor(CLOUD_DETAIL.offset);
    if mask.format() == BC1_CLOUD_MASK.format {
        if detail.format() != BC1_CLOUD_DETAIL.format
            || [0x50, 0xb0]
                .into_iter()
                .any(|offset| descriptor(offset) != mask)
            || [0x90, 0xd0]
                .into_iter()
                .any(|offset| descriptor(offset) != detail)
        {
            return Err(
                "scene BC1 clouds require coherent mask and detail descriptor aliases".into(),
            );
        }
        return Ok((BC1_CLOUD_MASK, BC1_CLOUD_DETAIL));
    }
    if mask.format() == CLOUD_DETAIL.format {
        if [0x50, 0xb0]
            .into_iter()
            .any(|offset| descriptor(offset) != mask)
        {
            return Err("scene BC7 cloud mask descriptors differ from their alias".into());
        }
        return Ok((CLOUD_DETAIL, CLOUD_DETAIL));
    }
    Ok((CLOUD_MASK, CLOUD_DETAIL))
}

fn memory_binding(
    spec: MemorySpec,
    local: &[u8],
    shared: u64,
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<MemoryBinding, String> {
    let mut words = [0; 16];
    let descriptor_bytes = &mut words[..spec.descriptor_bytes()];
    if spec.shared {
        read(shared + spec.offset as u64, descriptor_bytes)?;
    } else {
        descriptor_bytes.copy_from_slice(&local[spec.offset..spec.offset + descriptor_bytes.len()]);
    }
    let [lo, hi, count, control] = dwords(&words);
    let (range, descriptor) = match spec.kind {
        MemoryKind::Pointer => (checked_range(address(lo, hi), spec.bytes as u64, 4)?, None),
        MemoryKind::Buffer {
            stride,
            records,
            flags,
        } => {
            let bytes = stride * records as usize;
            if hi >> 16 != stride as u32
                || count != records
                || control != flags
                || spec.bytes > bytes
            {
                return Err(format!(
                    "scene V# at {:#x} differs from its measured scalar buffer",
                    spec.offset
                ));
            }
            (
                checked_range(address(lo, hi & 0xffff), bytes as u64, 4)?,
                Some([lo, hi, count, control]),
            )
        }
    };
    let mut data = vec![0; (range.end - range.start) as usize];
    read(range.start, &mut data[..spec.bytes])?;
    Ok(MemoryBinding {
        spec,
        range,
        descriptor,
        data,
    })
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let digest = Sha256::digest(shader);
    let stage = PROFILES
        .iter()
        .zip(SCENE_DWORDS)
        .position(|(profile, words)| words * 4 == shader.len() && digest.as_slice() == profile.sha)
        .ok_or("scene compute shader differs from the authenticated profile")?;
    let profile = &PROFILES[stage];
    let [shared_lo, shared_hi, local_lo, local_hi, count, ..] = request.user_data;
    if request.groups != profile.groups
        || request.threads != profile.threads
        || request.initiator != profile.initiator
        || request.rsrc3 != 0
        || [request.rsrc1, request.rsrc2] != profile.rsrc
        || ((stage <= 1 || stage == 9) && count != 0)
    {
        return Err("scene shader or launch differs from the authenticated profile".into());
    }
    let local = checked_range(
        address(local_lo, local_hi),
        SCENE_SRT_BYTES[stage] as u64,
        8,
    )?;
    exact_span(srt, &local)?;
    let [pointer, scalar_bytes] = profile.constants;
    let shared_bytes = profile
        .extra
        .iter()
        .filter(|spec| spec.shared)
        .fold(pointer + 8, |end, spec| {
            end.max(spec.offset + spec.descriptor_bytes())
        });
    let shared = checked_range(address(shared_lo, shared_hi), shared_bytes as u64, 8)?;
    let required = MemorySpec::pointer(true, pointer, scalar_bytes);
    let mut memory = Vec::new();
    for spec in std::iter::once(&required).chain(profile.extra) {
        let binding = memory_binding(*spec, srt.bytes, shared.start, &mut read)?;
        if [&local, &shared]
            .into_iter()
            .chain(memory.iter().map(|entry: &MemoryBinding| &entry.range))
            .any(|range| overlap(range, &binding.range))
        {
            return Err("scene binding tables overlap".into());
        }
        memory.push(binding);
    }
    let constants = &memory[0].data;
    if matches!(stage, 2 | 5 | 9) && dwords::<3>(&constants[0x8e4..]) != [256, 256, 16] {
        return Err("scene volume constants differ from the checked launch rectangle".into());
    }
    if matches!(stage, 4 | 6 | 7) && dwords::<1>(&constants[0xd0..])[0] != 1.0f32.to_bits() {
        return Err("scene shader selects an unverified texture storage path".into());
    }
    let (cloud_mask, cloud_detail) = if stage == 1 {
        cloud_storage(srt.bytes)?
    } else {
        (CLOUD_MASK, CLOUD_DETAIL)
    };
    let mut inputs: Vec<ImageView> = Vec::new();
    let mut outputs: Vec<ImageView> = Vec::new();
    let mut input_slots = Vec::new();
    let mut output_slots = Vec::new();
    for (writable, specs) in [(false, profile.inputs), (true, profile.outputs)] {
        for &spec in specs {
            let spec = match (stage, writable, spec.offset) {
                (1, false, offset @ (0x30 | 0x50 | 0xb0)) => ImageSpec {
                    offset,
                    ..cloud_mask
                },
                (1, false, offset @ (0x70 | 0x90 | 0xd0)) => ImageSpec {
                    offset,
                    ..cloud_detail
                },
                _ => spec,
            };
            let mut bytes = [0; 32];
            if spec.shared {
                read(shared.start + spec.offset as u64, &mut bytes)?;
            } else {
                bytes.copy_from_slice(&srt.bytes[spec.offset..spec.offset + 32]);
            }
            let view = spec.checked(TSharp(dwords(&bytes)))?;
            if [&local, &shared]
                .into_iter()
                .chain(memory.iter().map(|entry| &entry.range))
                .any(|range| overlap(range, &view.guest_range))
            {
                return Err("scene texture overlaps a shader binding table".into());
            }
            if writable {
                if stage == 7 && spec.offset == 0x110 {
                    let index = outputs
                        .iter()
                        .position(|other| other.srt_offset == 0x90 && other.raw == view.raw)
                        .ok_or("scene texture shape descriptor differs from its output alias")?;
                    output_slots.push((spec.offset, index));
                    continue;
                }
                if inputs
                    .iter()
                    .chain(&outputs)
                    .any(|other| overlap(&other.guest_range, &view.guest_range))
                {
                    return Err("scene output overlaps a different image binding".into());
                }
                output_slots.push((spec.offset, outputs.len()));
                outputs.push(view);
            } else {
                let index = inputs.iter().position(|other| other.raw == view.raw);
                let index = match index {
                    Some(index) => index,
                    None => {
                        if inputs
                            .iter()
                            .any(|other| overlap(&other.guest_range, &view.guest_range))
                        {
                            return Err(
                                "scene source texture overlaps a different image binding".into()
                            );
                        }
                        inputs.push(view);
                        inputs.len() - 1
                    }
                };
                input_slots.push((spec.shared, spec.offset, index));
            }
        }
    }
    if overlap(&local, &shared) {
        return Err("scene binding tables overlap".into());
    }
    Ok(Plan {
        views: Views { inputs, outputs },
        memory,
        shared_bytes,
        input_slots,
        output_slots,
        native: profile.native,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: [u32; 8] = [
        0x0612_16b0,
        0xca90_0008,
        0x0000_c000,
        0x9050_0fac,
        0,
        0x0070_0000,
        0,
        0,
    ];
    const DETAIL: [u32; 8] = [
        0x0612_0ad0,
        0xca90_0008,
        0x003f_c03f,
        0x9058_0fac,
        0,
        0x0070_0080,
        0,
        0,
    ];

    fn captured_bc1_cloud_storage() -> [u8; 0x130] {
        let mut local = [0; 0x130];
        for offset in [0x30, 0x50, 0xb0] {
            put_words(&mut local[offset..], &MASK);
        }
        for offset in [0x70, 0x90, 0xd0] {
            put_words(&mut local[offset..], &DETAIL);
        }
        local
    }

    #[test]
    fn bc1_clouds_keep_complete_measured_storage_and_reject_mixed_aliases() {
        let local = captured_bc1_cloud_storage();
        let (mask, detail) = cloud_storage(&local).unwrap();
        let mask = mask.checked(TSharp(MASK)).unwrap();
        let detail = detail.checked(TSharp(DETAIL)).unwrap();
        assert_eq!(mask.guest_range, 0x8061216b000..0x8061216c000);
        assert_eq!(detail.guest_range, 0x806120ad000..0x806120b8000);
        assert_eq!(detail.guest.mips.len(), 9);

        for offset in [0x50, 0x90, 0xb0, 0xd0] {
            let mut broken_alias = local;
            broken_alias[offset + 1] ^= 0x10;
            assert!(cloud_storage(&broken_alias).is_err());
        }
        let mut mixed = DETAIL;
        mixed[1] = 0xcb50_0008;
        let mut local = local;
        for offset in [0x70, 0x90, 0xd0] {
            put_words(&mut local[offset..], &mixed);
        }
        assert!(cloud_storage(&local).is_err());
    }
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

fn descriptor(view: &ImageView, va: u64) -> [u32; 8] {
    let mut words = view.raw.retargeted(va, view.raw.tile_mode()).0;
    words[2] |= 1 << 31;
    words[5] = (words[5] & !(7 << 20)) | 4 << 20;
    words
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    sources: &[GuestSpan<'_>],
    before: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, read)?;
    let Views { inputs, outputs } = plan.views;
    if sources.len() != inputs.len() || before.len() != outputs.len() {
        return Err("scene texture snapshots differ from their authenticated bindings".into());
    }
    let guest_code: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let program = rdna2::lower(&guest_code)?;
    rdna2::verify(&guest_code, &program)?;
    if [program.code.len() as u32, program.vgprs] != plan.native
        || program.pc_relocs != 0
        || program.image_sample_adjustments != 0
    {
        return Err("scene shader lowering differs from the validated native program".into());
    }
    let mut shared = vec![0; plan.shared_bytes];
    let mut local = vec![0; srt.bytes.len()];
    let mut memory_bos = Vec::with_capacity(plan.memory.len());
    for memory in plan.memory {
        let bo = stage(device, &memory.data, 8)?;
        let root = if memory.spec.shared {
            &mut shared
        } else {
            &mut local
        };
        let slot = &mut root[memory.spec.offset..];
        if let Some(raw) = memory.descriptor {
            put_words(slot, &rebase_vsharp(raw, bo.va));
        } else {
            put_words(slot, &address_words(bo.va));
        }
        memory_bos.push(bo);
    }
    let mut input_bos = Vec::with_capacity(inputs.len());
    for (view, source) in inputs.iter().zip(sources) {
        exact_span(*source, &view.guest_range)?;
        input_bos.push(stage(
            device,
            source.bytes,
            u64::from(view.guest.base_align),
        )?);
    }
    for (is_shared, offset, index) in plan.input_slots {
        let root = if is_shared { &mut shared } else { &mut local };
        put_words(
            &mut root[offset..offset + 32],
            &descriptor(&inputs[index], input_bos[index].va),
        );
    }
    let mut output_bos = Vec::with_capacity(outputs.len());
    for (view, prior) in outputs.iter().zip(before) {
        exact_span(*prior, &view.guest_range)?;
        let mut buffer = device.alloc((2 * GUARD + prior.bytes.len()) as u64, DOMAIN_GTT)?;
        checked_range(buffer.va, buffer.size, u64::from(view.guest.base_align))?;
        let memory = buffer.try_bytes()?;
        memory.fill(POISON);
        memory[GUARD..GUARD + prior.bytes.len()].copy_from_slice(prior.bytes);
        output_bos.push(buffer);
    }
    for (offset, index) in plan.output_slots {
        put_words(
            &mut local[offset..offset + 32],
            &descriptor(&outputs[index], output_bos[index].va + GUARD as u64),
        );
    }
    let shared = stage(device, &shared, 8)?;
    let local = stage(device, &local, 8)?;
    let user = address_words(shared.va)
        .into_iter()
        .chain(address_words(local.va))
        .chain(((request.rsrc2 >> 1 & 31) == 5).then_some(0))
        .collect();
    let bindings = [&local, &shared]
        .into_iter()
        .chain(&memory_bos)
        .chain(&input_bos)
        .chain(&output_bos)
        .collect::<Vec<&Buffer<'_>>>();
    native::submit(device, request, &program, user, &bindings)?;
    output_bos
        .into_iter()
        .zip(outputs)
        .map(|(mut buffer, view)| {
            let memory = buffer.try_bytes()?;
            let end = GUARD + view.guest.total_size as usize;
            if memory[..GUARD]
                .iter()
                .chain(&memory[end..])
                .any(|&byte| byte != POISON)
            {
                return Err("native scene dispatch changed a texture allocation guard".into());
            }
            Ok(Output {
                guest_va: view.guest_range.start,
                guest_bytes: memory[GUARD..end].to_vec(),
            })
        })
        .collect()
}
