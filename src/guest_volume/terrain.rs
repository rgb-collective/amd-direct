//! Native terrain classification for the captured 64³ packed volume.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range,
    complex::sampled_height_layout,
    dwords, exact_span, native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::tile;
use sha2::{Digest, Sha256};

pub const TERRAIN_DWORDS: usize = 184;
pub const TERRAIN_SRT_BYTES: usize = 0xa0;
const RSRC: [u32; 3] = [0x402c_0142, 0x1388, 0];
const SHA256: [u8; 32] = [
    0x1c, 0x4d, 0xe9, 0x92, 0x49, 0xd5, 0x02, 0xc9, 0xc6, 0x27, 0xda, 0x52, 0x71, 0x06, 0x63, 0x3d,
    0x5c, 0x22, 0xd1, 0xed, 0x6c, 0xd7, 0x06, 0x3b, 0x1f, 0x5c, 0xaf, 0xad, 0x77, 0x98, 0x29, 0x16,
];
const GLOBAL_BYTES: usize = 0x170;
const LOCAL_BYTES: usize = 0x138;
const SHARED_BYTES: usize = 0x550;
const PARAMETER_BYTES: usize = 0x800;

struct Plan {
    destination: ImageView,
    global: [u8; GLOBAL_BYTES],
    local: [u8; LOCAL_BYTES],
    shared: [u8; 4],
    parameters: [u8; 0x24],
    height_view: TSharp,
    height_bytes: Vec<u8>,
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
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || shader.len() != TERRAIN_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume terrain differs from the captured shader or launch".into());
    }
    let [glo, ghi, lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), TERRAIN_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let global_range = checked_range(address(glo, ghi), GLOBAL_BYTES as u64, 16)?;
    let local_range = buffer_range(dwords(srt.bytes), LOCAL_BYTES, 1)?;
    let destination = ImageView::from_srt(srt.bytes, 0x80, 64, 20)?;

    let mut global = [0; GLOBAL_BYTES];
    for (offset, size) in [(0, 16), (0x40, 16), (0x150, 32)] {
        read(
            global_range.start + offset as u64,
            &mut global[offset..offset + size],
        )?;
    }
    let shared_range = buffer_range(dwords(&global), SHARED_BYTES / 2, 2)?;
    let parameter_range = buffer_range(dwords(&global[0x40..]), PARAMETER_BYTES, 1)?;
    let height_view = TSharp(dwords(&global[0x150..]));
    let layout = sampled_height_layout(height_view)?;
    let height_range = checked_range(
        height_view.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    let ranges = [
        &root,
        &global_range,
        &local_range,
        &shared_range,
        &parameter_range,
        &height_range,
        &destination.guest_range,
    ];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("volume terrain needs disjoint parameter and image backing".into());
        }
    }

    let mut local = [0; LOCAL_BYTES];
    read(local_range.start + 0x78, &mut local[0x78..0x84])?;
    read(local_range.start + 0xa8, &mut local[0xa8..0xac])?;
    let mut shared = [0; 4];
    read(shared_range.start + 8, &mut shared)?;
    let mut parameters = [0; 0x24];
    read(parameter_range.start + 0x6d0, &mut parameters)?;
    let finite = local[0x78..0x84]
        .chunks_exact(4)
        .chain(local[0xa8..0xac].chunks_exact(4))
        .chain(shared.chunks_exact(4))
        .chain(parameters.chunks_exact(4))
        .all(|word| f32::from_bits(dwords::<1>(word)[0]).is_finite());
    if !finite || f32::from_bits(dwords::<1>(&local[0xa8..])[0]) <= 0.0 {
        return Err("volume terrain needs finite transforms and positive spacing".into());
    }
    let mut height_bytes = vec![0; layout.total_size as usize];
    read(height_range.start, &mut height_bytes)?;
    Ok(Plan {
        destination,
        global,
        local,
        shared,
        parameters,
        height_view,
        height_bytes,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<ImageView, String> {
    Ok(plan(request, shader, srt, read)?.destination)
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    before: GuestSpan<'_>,
) -> Result<Output, String> {
    let mut plan = plan(request, shader, srt, read)?;
    exact_span(before, &plan.destination.guest_range)?;
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let program = rdna2::lower(&original)?;
    rdna2::verify(&original, &program)?;
    if (
        program.code.len(),
        program.vgprs,
        program.branches,
        program.pc_relocs,
    ) != (264, 12, 6, 0)
        || program.image_sample_adjustments != 0
    {
        return Err("volume terrain lowering differs from the verified program".into());
    }

    let local = stage(device, &plan.local, 4)?;
    let mut shared = [0; SHARED_BYTES];
    shared[8..12].copy_from_slice(&plan.shared);
    let shared = stage(device, &shared, 4)?;
    let mut parameters = [0; PARAMETER_BYTES];
    parameters[0x6d0..0x6f4].copy_from_slice(&plan.parameters);
    let parameters = stage(device, &parameters, 4)?;
    let height = device.alloc_initialized(&plan.height_bytes, DOMAIN_GTT)?;
    checked_range(height.va, height.size, 4096)?;
    for (offset, address) in [(0, shared.va), (0x40, parameters.va)] {
        let descriptor = rebase_vsharp(dwords(&plan.global[offset..]), address);
        put_words(&mut plan.global[offset..offset + 16], &descriptor);
    }
    let mut height_view = plan.height_view.retargeted(height.va, tile::S_4KB).0;
    height_view[2] |= 1 << 31;
    height_view[5] = (height_view[5] & 1) | 4 << 20;
    put_words(&mut plan.global[0x150..], &height_view);
    let global = stage(device, &plan.global, 16)?;

    let mut root: [u8; TERRAIN_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(&mut root[..16], &rebase_vsharp(dwords(srt.bytes), local.va));
    let images = [plan.destination];
    let mut targets = native::bind_images(device, &images, &mut root, Some(&[before]))?;
    let root = stage(device, &root, 8)?;
    let [glo, ghi] = address_words(global.va);
    let [lo, hi] = address_words(root.va);
    native::submit(
        device,
        request,
        &program,
        vec![glo, ghi, lo, hi],
        &[
            &root,
            &global,
            &local,
            &shared,
            &parameters,
            &height,
            &targets[0].buffer,
        ],
    )?;
    native::download_outputs(&mut targets, &images)?
        .pop()
        .ok_or_else(|| "volume terrain did not return its packed image".into())
}
