//! Combines the checked coarse and fine world volumes and their sampled materials.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, complex, dwords,
    exact_span, native, overlap,
    propagation::{address_words, buffer_range, common, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{Buffer, Device};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::tile::{self, Layout};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const RECOMBINE_DWORDS: usize = 2696;
pub const RECOMBINE_SRT_BYTES: usize = 0xb0;
pub const RECOMBINE_RSRC: [u32; 3] = [0x402c_030a, 0x138c, 0];

const SHA256: [u8; 32] = [
    0x9b, 0x53, 0xd5, 0x87, 0xd1, 0x14, 0x04, 0xaf, 0x8f, 0x16, 0x48, 0x2e, 0x3e, 0xb4, 0xaa, 0xa5,
    0xbd, 0x69, 0x0a, 0xe2, 0x83, 0xda, 0xe1, 0x3b, 0x33, 0x5c, 0xb3, 0xb2, 0x37, 0xa5, 0x86, 0xd9,
];
const LOCAL_BYTES: usize = 0x138;
const COMMON_BYTES: usize = 0x230;
const CONSTANTS_PREFIX: usize = 0x11c;
const CONSTANTS_TAIL: usize = 0x1c0 - CONSTANTS_PREFIX;
const DETAIL_CAPACITY: usize = 2;
const DETAIL_STRIDE: usize = 60;
const LOCAL_IMAGES: usize = 3;

pub struct RecombineViews {
    pub inputs: Vec<ImageView>,
    pub outputs: Vec<ImageView>,
}

struct CompressedTexture {
    offset: usize,
    descriptor: TSharp,
    data: Vec<u8>,
}

struct Plan {
    views: RecombineViews,
    local_descriptor: [u32; 4],
    locals: [u8; LOCAL_BYTES],
    constants_tail: [u8; CONSTANTS_TAIL],
    detail_descriptor: [u32; 4],
    detail_data: [u8; DETAIL_STRIDE * DETAIL_CAPACITY],
    sampled: complex::SampledClosure,
    textures: Vec<CompressedTexture>,
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    dwords::<1>(&bytes[offset..])[0]
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}

fn read_checked(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    address: u64,
    bytes: &mut [u8],
    alignment: u64,
    reject_overlap: &[&Range<u64>],
) -> Result<(), String> {
    let range = checked_range(address, bytes.len() as u64, alignment)?;
    if reject_overlap.iter().any(|other| overlap(&range, other)) {
        return Err("volume recombine immutable binding overlaps a writable view".into());
    }
    read(address, bytes).map_err(|error| format!("volume recombine read at {address:#x}: {error}"))
}

fn check_locals(locals: &[u8; LOCAL_BYTES]) -> Result<(), String> {
    if [0x30, 0x90, 0xf0]
        .into_iter()
        .any(|offset| dwords::<3>(&locals[offset..]) != [64; 3])
        || [0x4c, 0xa8, 0x10c]
            .into_iter()
            .any(|offset| float(locals, offset) != 1.0)
        || [
            0, 0x18, 0x1c, 0x20, 0x78, 0x7c, 0x80, 0xc4, 0xd8, 0xdc, 0xe0, 0xfc, 0x100, 0x104,
        ]
        .into_iter()
        .any(|offset| !float(locals, offset).is_finite())
    {
        return Err("volume recombine needs the captured finite 64³ lattice".into());
    }
    Ok(())
}

fn capture_texture(
    roots: &[u8; COMMON_BYTES],
    offset: usize,
    [format, dimension, last_level]: [u32; 3],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    writable: &[&Range<u64>],
) -> Result<CompressedTexture, String> {
    let descriptor = TSharp(dwords(&roots[offset..]));
    let [_, hi, width_height, controls, depth, mip, extra, metadata] = descriptor.0;
    let minus_one = dimension - 1;
    if [
        hi & !0xff,
        width_height,
        controls,
        depth,
        mip,
        extra,
        metadata,
    ] != [
        0xc000_0000 | format << 20,
        (minus_one << 14) | (minus_one >> 2),
        0x9050_0fac | last_level << 16,
        0,
        0x0070_0000 | last_level << 4,
        0,
        0,
    ] {
        return Err(format!(
            "volume recombine sampled view at shared+{offset:#x} differs from capture"
        ));
    }
    let format = tile::format(format).ok_or("unknown volume recombine texture format")?;
    let surface = descriptor.surface(format, last_level + 1, 1)?;
    let layout = Layout::new(&surface)?;
    let mut data = vec![0; layout.total_size as usize];
    read_checked(
        &mut read,
        descriptor.base_field(),
        &mut data,
        u64::from(layout.base_align),
        writable,
    )?;
    Ok(CompressedTexture {
        offset,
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
    if request.groups != [16; 3]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RECOMBINE_RSRC
        || shader.len() != RECOMBINE_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume recombine differs from the captured shader or launch".into());
    }
    let [_, _, common_lo, common_hi, lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), RECOMBINE_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_descriptor = dwords(srt.bytes);
    let local = buffer_range(local_descriptor, LOCAL_BYTES, 1)?;
    let shared_root = checked_range(address(common_lo, common_hi), COMMON_BYTES as u64, 8)?;
    let outputs = vec![
        ImageView::from_srt(srt.bytes, 0x70, 64, 71)?,
        ImageView::from_srt(srt.bytes, 0x90, 64, 1)?,
    ];

    let writable: Vec<_> = outputs.iter().map(|view| &view.guest_range).collect();
    let mut locals = [0; LOCAL_BYTES];
    read_checked(&mut read, local.start, &mut locals, 4, &writable)?;
    check_locals(&locals)?;
    let (constants_descriptor, constants) = common(request, &outputs, &mut read)?;
    let constants_range = buffer_range(constants_descriptor, 0x2a8, 2)?;
    let mut constants_tail = [0; CONSTANTS_TAIL];
    read_checked(
        &mut read,
        constants_range.start + CONSTANTS_PREFIX as u64,
        &mut constants_tail,
        4,
        &writable,
    )?;
    let active_details = word(&constants_tail, 0) as usize;
    if word(&constants, 0x8c) != 0xf
        || !(1..=DETAIL_CAPACITY).contains(&active_details)
        || dwords::<3>(&constants_tail[0x140 - CONSTANTS_PREFIX..]) != [64; 3]
        || dwords::<3>(&constants_tail[0x1a0 - CONSTANTS_PREFIX..]) != [64, 64, 32]
        || [
            0x60, 0x64, 0x6c, 0x70, 0x74, 0x78, 0x7c, 0x80, 0x84, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8,
            0xcc, 0xd0, 0xd8, 0xdc,
        ]
        .into_iter()
        .any(|offset| !float(&constants, offset).is_finite())
        || (0x120..0x1c0)
            .step_by(4)
            .filter(|offset| !(0x140..0x14c).contains(offset) && !(0x1a0..0x1ac).contains(offset))
            .any(|offset| !float(&constants_tail, offset - CONSTANTS_PREFIX).is_finite())
    {
        return Err("volume recombine differs from the measured shared volume controls".into());
    }

    let mut roots = [0; COMMON_BYTES];
    for (offset, len) in [
        (0x10, 16),
        (0xd0, 32),
        (0x170, 32),
        (0x190, 32),
        (0x1f0, 64),
    ] {
        read_checked(
            &mut read,
            shared_root.start + offset as u64,
            &mut roots[offset..offset + len],
            8,
            &writable,
        )?;
    }
    let detail_descriptor = dwords(&roots[0x10..]);
    let details = buffer_range(detail_descriptor, DETAIL_STRIDE, DETAIL_CAPACITY as u32)?;
    let mut detail_data = [0; DETAIL_STRIDE * DETAIL_CAPACITY];
    // Both shader loops check the active count before indexing their 60-byte record.
    // Keep the descriptor's full capacity and leave inactive staged records zeroed.
    let active_data = &mut detail_data[..active_details * DETAIL_STRIDE];
    read_checked(&mut read, details.start, active_data, 4, &writable)?;
    if active_data
        .chunks_exact(4)
        .any(|word| !f32::from_bits(dwords::<1>(word)[0]).is_finite())
    {
        return Err("volume recombine detail records contain nonfinite coefficients".into());
    }

    // Bind guest volumes from the current execution order, including the
    // just-produced fine and coarse volumes referenced through the shared root.
    let inputs = vec![
        ImageView::from_srt(srt.bytes, 0x10, 64, 20)?,
        ImageView::from_srt(srt.bytes, 0x30, 64, 71)?,
        ImageView::from_srt(srt.bytes, 0x50, 64, 71)?,
        ImageView::from_srt(&roots, 0xd0, 64, 71)?,
        ImageView::from_srt(&roots, 0x190, 32, 71)?,
    ];
    let mut ranges = vec![&root, &local, &shared_root, &constants_range, &details];
    ranges.extend(inputs.iter().chain(&outputs).map(|view| &view.guest_range));
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|other| overlap(other, range)) {
            return Err("volume recombine needs disjoint resources".into());
        }
    }
    let textures = [
        (0x170, [169, 128, 5]),
        (0x1f0, [181, 512, 9]),
        (0x210, [181, 64, 6]),
    ]
    .into_iter()
    .map(|(offset, shape)| capture_texture(&roots, offset, shape, &mut read, &writable))
    .collect::<Result<Vec<_>, _>>()?;
    let sampled = complex::capture_sampled(
        request,
        &outputs,
        [0x78, 0x7c, 0x80].map(|offset| float(&locals, offset)),
        float(&locals, 0xa8),
        read,
    )?;
    Ok(Plan {
        views: RecombineViews { inputs, outputs },
        local_descriptor,
        locals,
        constants_tail,
        detail_descriptor,
        detail_data,
        sampled,
        textures,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<RecombineViews, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ordered: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, read)?;
    if ordered.len() != plan.views.inputs.len() {
        return Err("volume recombine input count differs from preflight".into());
    }
    for (span, view) in ordered.iter().zip(&plan.views.inputs) {
        exact_span(*span, &view.guest_range)?;
    }
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let shader = rdna2::lower(&words)?;
    rdna2::verify(&words, &shader)?;
    if (
        shader.code.len(),
        shader.vgprs,
        shader.mads,
        shader.branches,
    ) != (3224, 45, 199, 86)
        || shader.pc_relocs != 0
        || shader.image_sample_adjustments != 0
    {
        return Err("volume recombine lowering differs from the verified program".into());
    }
    let local = stage(device, &plan.locals, 4)?;
    let mut root: [u8; RECOMBINE_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, local.va),
    );
    let (local_views, shared_views) = plan.views.inputs.split_at(LOCAL_IMAGES);
    let (local_sources, shared_sources) = ordered.split_at(LOCAL_IMAGES);
    let local_inputs = native::bind_tiled_inputs(device, local_views, &mut root, local_sources)?;
    let mut targets = native::bind_images(device, &plan.views.outputs, &mut root, None)?;
    let root = stage(device, &root, 8)?;

    let mut sampled = plan
        .sampled
        .mount_extended(device, &plan.constants_tail, COMMON_BYTES)?;
    let details = stage(device, &plan.detail_data, 4)?;
    let common = sampled.common_bytes()?;
    put_words(
        &mut common[0x10..0x20],
        &rebase_vsharp(plan.detail_descriptor, details.va),
    );
    let shared_inputs = native::bind_tiled_inputs(device, shared_views, common, shared_sources)?;
    let mut textures: Vec<Buffer<'_>> = Vec::with_capacity(plan.textures.len());
    for image in plan.textures {
        let texture = stage(device, &image.data, 4096)?;
        let mut descriptor = image.descriptor.retargeted(texture.va, tile::S_4KB).0;
        descriptor[2] |= 1 << 31;
        descriptor[5] = (descriptor[5] & 0xf0) | 4 << 20;
        put_words(&mut common[image.offset..image.offset + 32], &descriptor);
        textures.push(texture);
    }
    let [global, common] = sampled.roots();
    let user = [global, common, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    let mut buffers = sampled.buffers();
    buffers.extend([&root, &local, &details]);
    buffers.extend(&textures);
    buffers.extend(
        local_inputs
            .iter()
            .chain(&shared_inputs)
            .chain(&targets)
            .map(|image| &image.buffer),
    );
    native::submit(device, request, &shader, user, &buffers)?;
    native::download_outputs(&mut targets, &plan.views.outputs)
}
