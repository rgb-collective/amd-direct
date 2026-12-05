//! Checked resource window planning for the captured depthless 128² offscreen draw.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::gfx::{self, NggDataRange, NggFullscreenFp16Draw};
use crate::guest_mrt_shader::matches_shader;
use crate::guest_texture::TSharp;
use crate::{isa::rdna2, tile};
use std::ops::Range;

pub const GS_DWORDS: usize = 32;
pub const PS_DWORDS: usize = 1120;
pub const PS_GLOBAL_BYTES: usize = 0x1a0;
pub const PS_LOCAL_BYTES: usize = 0x100;
pub const OUTPUT_BYTES: usize = 128 * 128 * 8;

const GS_SHA: [u8; 32] = [
    0xb8, 0x7d, 0x8b, 0x85, 0xac, 0xd8, 0x45, 0xb7, 0x15, 0x56, 0x8f, 0x98, 0xd5, 0x66, 0x88, 0xc2,
    0xf5, 0xfd, 0x71, 0xe3, 0x1f, 0x8c, 0x22, 0xf5, 0x19, 0x2e, 0x07, 0xee, 0xdb, 0xf5, 0x0f, 0x64,
];
const PS_SHA: [u8; 32] = [
    0xc2, 0xab, 0xf0, 0x9b, 0xd5, 0xde, 0x67, 0x14, 0xb2, 0x25, 0xcf, 0x00, 0x02, 0x86, 0x39, 0x49,
    0x77, 0x4c, 0x17, 0x8c, 0x12, 0xd9, 0x80, 0x5a, 0x6e, 0xd8, 0xed, 0xf2, 0x3e, 0x66, 0xd6, 0x86,
];
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xd5;
const GLOBAL: usize = 0;
const LOCAL: usize = 1;

const BC1: [u32; 7] = [0xca90_0000, 0x01ff_c1ff, 0x905b_0fac, 0, 0x0070_00b0, 0, 0];
const RGB9E5: [u32; 7] = [0xc840_0000, 0x001a_c02f, 0x9010_03ac, 0, 0x0070_0000, 0, 0];
const LUT: [u32; 7] = [0xc320_0000, 3, 0x8000_0fac, 0, 0x0070_0000, 0, 0];
const COVERAGE: [u32; 7] = [0x0380_0000, 0, 0x9050_0fac, 0, 0x0070_0000, 0, 0];

pub struct Request<'a> {
    pub geometry: &'a [u32],
    pub pixel: &'a [u32],
    pub ps_global: u64,
    pub ps_local: u64,
}

pub struct Plan {
    shaders: [rdna2::Lowered; 2],
    roots: [Vec<u8>; 2],
    inputs: Vec<Input>,
    reads: Vec<Range<u64>>,
}

impl Plan {
    /// The exact, immutable checked-read windows requested from the guest.
    pub fn reads(&self) -> &[Range<u64>] {
        &self.reads
    }
}

enum Bind {
    Pointer,
    Buffer([u32; 4]),
    Texture(TSharp),
}

struct Input {
    root: usize,
    offset: usize,
    bind: Bind,
    contents: Vec<u8>,
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|i| {
        let at = offset + i * 4;
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    })
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(va: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    match va.checked_add(bytes as u64).filter(|&end| end <= VA_LIMIT) {
        Some(end) if va != 0 && va.is_multiple_of(alignment) => Ok(va..end),
        _ => Err(format!(
            "offscreen input {va:#x}+{bytes:#x} has no checked GPU range"
        )),
    }
}

fn snapshot(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    reads: &mut Vec<Range<u64>>,
    va: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Vec<u8>, String> {
    let span = range(va, bytes, alignment)?;
    if reads
        .iter()
        .any(|old| old.start < span.end && span.start < old.end)
    {
        return Err(format!(
            "offscreen snapshot {span:#x?} aliases another binding"
        ));
    }
    let mut data = vec![0; bytes];
    read(va, &mut data)?;
    reads.push(span);
    Ok(data)
}

fn checked_shader(
    words: &[u32],
    original_dwords: usize,
    hash: [u8; 32],
    shape: (usize, u32, usize, usize),
) -> Result<rdna2::Lowered, String> {
    if !matches_shader(words, original_dwords, hash) {
        return Err("offscreen shader differs from the captured program".into());
    }
    let lowered = rdna2::lower(words)?;
    rdna2::verify(words, &lowered)?;
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
    ) != shape
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
        || !lowered.islands.is_empty()
    {
        return Err("offscreen shader lowering differs from the checked profile".into());
    }
    Ok(lowered)
}

struct ScalarView {
    root: usize,
    offset: usize,
    stride: u32,
    count: u32,
    flags: u32,
    read: Range<usize>,
}

const SCALAR_VIEWS: [ScalarView; 5] = [
    ScalarView {
        root: GLOBAL,
        offset: 0x20,
        stride: 16,
        count: 1,
        flags: 0x5204,
        read: 0xc..0x10,
    },
    ScalarView {
        root: GLOBAL,
        offset: 0x30,
        stride: 0x7fc,
        count: 1,
        flags: 0x5204,
        read: 0x258..0x260,
    },
    ScalarView {
        root: GLOBAL,
        offset: 0x40,
        stride: 0x800,
        count: 1,
        flags: 0x5204,
        read: 0x4c8..0x4fc,
    },
    ScalarView {
        root: GLOBAL,
        offset: 0x50,
        stride: 12,
        count: 32,
        flags: 0x5204,
        read: 0xd8..0xe4,
    },
    ScalarView {
        root: LOCAL,
        offset: 0,
        stride: 1,
        count: 0x120,
        flags: 0x3000_5004,
        read: 0x4c..0x54,
    },
];

/// Digest-bind the shaders and snapshot every active data window with its measured layout.
/// The reader supplies coherent immutable bytes from the ordered guest memory view.
pub fn plan(
    request: &Request<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let shaders = [
        checked_shader(request.geometry, GS_DWORDS, GS_SHA, (112, 7, 2, 0))?,
        checked_shader(request.pixel, PS_DWORDS, PS_SHA, (1648, 37, 194, 5))?,
    ];
    let mut reads = Vec::new();
    let roots = [
        snapshot(
            &mut read,
            &mut reads,
            request.ps_global,
            PS_GLOBAL_BYTES,
            16,
        )?,
        snapshot(&mut read, &mut reads, request.ps_local, PS_LOCAL_BYTES, 8)?,
    ];
    let mut inputs = Vec::new();
    for (root, offset, bytes) in [
        (GLOBAL, 0x190, 0xac),
        (GLOBAL, 0x198, 0x91c),
        (LOCAL, 0xf0, 0xd0),
        (LOCAL, 0xf8, 0x1a0),
    ] {
        let va = address(words(&roots[root], offset));
        let contents = snapshot(&mut read, &mut reads, va, bytes, 8)?;
        // At PS +0x85c a uniform float compare controls the three +0x50 BC3 sample sites.
        if root == LOCAL && offset == 0xf8 && words::<1>(&contents, 0xdc) != [0] {
            return Err(
                "offscreen shader enables the unverified optional BC3 sampling path".into(),
            );
        }
        inputs.push(Input {
            root,
            offset,
            bind: Bind::Pointer,
            contents,
        });
    }
    for view in SCALAR_VIEWS {
        let raw: [u32; 4] = words(&roots[view.root], view.offset);
        if [raw[1] >> 16, raw[2], raw[3]] != [view.stride, view.count, view.flags] {
            return Err(format!(
                "offscreen scalar V# at {:#x} differs from capture",
                view.offset
            ));
        }
        let size = (view.stride * view.count) as usize;
        let va = address([raw[0], raw[1] & 0xffff]);
        range(va, size, 4)?;
        let read_va = va + view.read.start as u64;
        let active = snapshot(&mut read, &mut reads, read_va, view.read.len(), 4)?;
        let mut contents = vec![0; size];
        contents[view.read].copy_from_slice(&active);
        inputs.push(Input {
            root: view.root,
            offset: view.offset,
            bind: Bind::Buffer(raw),
            contents,
        });
    }
    for (root, offset, shape, bytes) in [
        (GLOBAL, 0x90, BC1, 2_797_568),
        (GLOBAL, 0x130, LUT, 256),
        (LOCAL, 0x10, BC1, 2_797_568),
        (LOCAL, 0x90, RGB9E5, 86_016),
        (LOCAL, 0xb0, RGB9E5, 86_016),
        (LOCAL, 0xd0, COVERAGE, 4096),
    ] {
        let t = TSharp(words(&roots[root], offset));
        let mut actual = words::<7>(&roots[root], offset + 4);
        actual[0] &= !0xff;
        if actual != shape || !tile::same_on_every_gfx10(t.tile_mode()) {
            return Err(format!(
                "offscreen texture T# at {offset:#x} differs from capture"
            ));
        }
        let format = tile::format(t.format()).ok_or("unsupported offscreen texture format")?;
        let layout = tile::Layout::new(&t.surface(format, t.max_mip() + 1, 1)?)?;
        if layout.total_size != bytes as u64 {
            return Err(format!(
                "offscreen texture T# at {offset:#x} has the wrong footprint"
            ));
        }
        let contents = snapshot(
            &mut read,
            &mut reads,
            t.base_field(),
            bytes,
            u64::from(layout.base_align),
        )?;
        inputs.push(Input {
            root,
            offset,
            bind: Bind::Texture(t),
            contents,
        });
    }
    reads.sort_unstable_by_key(|span| span.start);
    Ok(Plan {
        shaders,
        roots,
        inputs,
        reads,
    })
}

fn put_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (i, word) in words.iter().enumerate() {
        bytes[offset + 4 * i..offset + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
}

fn guarded_upload<'d>(device: &'d Device, bytes: &[u8]) -> Result<Buffer<'d>, String> {
    let mut bo = device.alloc((bytes.len() + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    range(bo.va, bo.size as usize, 4096)?;
    let memory = bo.try_bytes()?;
    memory.fill(GUARD);
    memory[GUARD_BYTES..GUARD_BYTES + bytes.len()].copy_from_slice(bytes);
    Ok(bo)
}

fn guarded_address(buffer: &Buffer<'_>) -> u64 {
    buffer.va + GUARD_BYTES as u64
}

fn verify_upload(buffer: &mut Buffer<'_>, bytes: &[u8]) -> Result<(), String> {
    let memory = buffer.try_bytes()?;
    let end = GUARD_BYTES + bytes.len();
    if memory[GUARD_BYTES..end] != *bytes
        || memory[..GUARD_BYTES]
            .iter()
            .chain(&memory[end..])
            .any(|&byte| byte != GUARD)
    {
        return Err("offscreen shader changed a read-only input or guard".into());
    }
    Ok(())
}

fn bind_input(input: &Input, root: &mut [u8], va: u64) {
    let address = address_words(va);
    match input.bind {
        Bind::Pointer => put_words(root, input.offset, &address),
        Bind::Buffer(mut descriptor) => {
            descriptor[0] = address[0];
            descriptor[1] = descriptor[1] & !0xffff | address[1];
            put_words(root, input.offset, &descriptor);
        }
        Bind::Texture(texture) => {
            let mut descriptor = texture.retargeted(va, texture.tile_mode()).0;
            // Keep raw image format, selectors and the complete original mip chain.
            descriptor[2] |= 1 << 31;
            descriptor[5] = descriptor[5] & 0xf0 | 4 << 20;
            put_words(root, input.offset, &descriptor);
        }
    }
}

/// Render from the immutable plan, returning tight 128² RGBA16F after the native fence.
/// The supplied preimage is needed for the guest RGB-only write mask and any discarded lanes.
pub fn execute(
    device: &Device,
    plan: &Plan,
    before_linear_rgba16f: &[u8],
) -> Result<Vec<u8>, String> {
    if before_linear_rgba16f.len() != OUTPUT_BYTES {
        return Err("offscreen draw needs a complete tight 128x128 RGBA16F preimage".into());
    }
    gfx::graphics_ring(device)?;
    let context = device.context()?;
    let mut geometry = device.alloc((plan.shaders[0].code.len() * 4) as u64, DOMAIN_GTT)?;
    let mut pixel = device.alloc((plan.shaders[1].code.len() * 4) as u64, DOMAIN_GTT)?;
    for (buffer, shader) in [&mut geometry, &mut pixel].into_iter().zip(&plan.shaders) {
        range(buffer.va, buffer.size as usize, 256)?;
        buffer.try_dwords()?[..shader.code.len()].copy_from_slice(&shader.code);
    }
    let mut roots = plan.roots.clone();
    let mut inputs = Vec::with_capacity(plan.inputs.len());
    for input in &plan.inputs {
        let buffer = guarded_upload(device, &input.contents)?;
        bind_input(input, &mut roots[input.root], guarded_address(&buffer));
        inputs.push(buffer);
    }
    let mut global = guarded_upload(device, &roots[GLOBAL])?;
    let mut local = guarded_upload(device, &roots[LOCAL])?;
    let references: Vec<_> = inputs.iter().collect();
    let result = unsafe {
        // The digest fixes the instruction graph, texture sampler controls and the full binding
        // proof above. Each referenced BO stays mapped and retained through the native fence.
        gfx::draw_ngg_fullscreen_fp16(
            device,
            &context,
            &NggFullscreenFp16Draw {
                geometry: &geometry,
                pixel: &pixel,
                ps_global: NggDataRange {
                    buffer: &global,
                    offset: GUARD_BYTES as u64,
                    bytes: PS_GLOBAL_BYTES as u64,
                },
                ps_local: NggDataRange {
                    buffer: &local,
                    offset: GUARD_BYTES as u64,
                    bytes: PS_LOCAL_BYTES as u64,
                },
                inputs: &references,
            },
            before_linear_rgba16f,
        )?
    };
    verify_upload(&mut global, &roots[GLOBAL])?;
    verify_upload(&mut local, &roots[LOCAL])?;
    for (buffer, input) in inputs.iter_mut().zip(&plan.inputs) {
        verify_upload(buffer, &input.contents)?;
    }
    Ok(result)
}
