//! Native wave reduction from the 64-slice lattice into the coarse volume.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, dwords, exact_span,
    native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{Device, IpType};
use crate::gfx;
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};

pub const REDUCTION_DWORDS: usize = 164;
pub const REDUCTION_SRT_BYTES: usize = 0x50;
pub const REDUCTION_RSRC: [u32; 3] = [0x402c_0102, 0x1392, 0];

const SHA256: [u8; 32] = [
    0x7b, 0x2c, 0xc1, 0x7e, 0xdc, 0x44, 0x31, 0x64, 0x99, 0x62, 0xeb, 0x73, 0xd0, 0xb6, 0x40, 0x63,
    0xc9, 0x3d, 0x8b, 0x8f, 0x3f, 0x3e, 0x17, 0xd6, 0xd6, 0x6b, 0x88, 0x6c, 0x5b, 0x65, 0x1f, 0x40,
];
const GROUPS: u32 = 14;
const LOCAL_BYTES: usize = 0xb0;
const LOCAL_STRIDE: usize = 0x138;

pub struct ReductionViews {
    pub source: ImageView,
    pub destination: ImageView,
}

struct Plan {
    views: ReductionViews,
    local: [u8; LOCAL_BYTES],
    local_descriptor: [u32; 4],
    start: [u32; 3],
}

fn float(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(dwords::<1>(&data[offset..])[0])
}

fn bounds(local: &[u8; LOCAL_BYTES], start: [u32; 3]) -> Result<(), String> {
    if float(local, 0x48) != 4.0 || float(local, 0xa8) != 1.0 || float(local, 0xac) != 1.0 {
        return Err("volume reduction differs from its four-to-one lattice spacing".into());
    }
    for (axis, (origin, size)) in start.into_iter().zip([64, 64, 32]).enumerate() {
        if origin > size - GROUPS {
            return Err("volume reduction output falls outside the coarse view".into());
        }
        let delta = float(local, 0x24 + axis * 4) - float(local, 0x84 + axis * 4);
        let first = delta + (origin * 4) as f32;
        let last = first + (GROUPS * 4 - 1) as f32;
        if !(first >= 0.0 && last < 64.0) {
            return Err("volume reduction source falls outside the fine view".into());
        }
    }
    Ok(())
}

fn plan(
    request: &Request,
    start_z: u32,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != [GROUPS; 3]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != REDUCTION_RSRC
        || shader.len() != REDUCTION_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume reduction differs from the captured shader or launch".into());
    }
    let [_, _, _, _, lo, hi, x, y] = request.user_data;
    let root = checked_range(address(lo, hi), REDUCTION_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_descriptor = dwords(srt.bytes);
    let scalar = buffer_range(local_descriptor, LOCAL_STRIDE, 1)?;
    let source = ImageView::from_srt(srt.bytes, 0x10, 64, 71)?;
    let destination = ImageView::from_srt(srt.bytes, 0x30, 32, 71)?;
    let ranges = [
        &root,
        &scalar,
        &source.guest_range,
        &destination.guest_range,
    ];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("volume reduction needs disjoint resources".into());
        }
    }
    let mut local = [0; LOCAL_BYTES];
    read(scalar.start, &mut local)?;
    let start = [x, y, start_z];
    bounds(&local, start)?;
    Ok(Plan {
        views: ReductionViews {
            source,
            destination,
        },
        local,
        local_descriptor,
        start,
    })
}

pub fn validate(
    request: &Request,
    start_z: u32,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<ReductionViews, String> {
    Ok(plan(request, start_z, shader, srt, read)?.views)
}

pub fn execute(
    device: &Device,
    request: &Request,
    start_z: u32,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    source: GuestSpan<'_>,
    before: GuestSpan<'_>,
) -> Result<Output, String> {
    let plan = plan(request, start_z, shader, srt, read)?;
    exact_span(source, &plan.views.source.guest_range)?;
    exact_span(before, &plan.views.destination.guest_range)?;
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
    ) != (244, 10, 9, 1)
        || shader.pc_relocs != 0
        || shader.image_sample_adjustments != 0
    {
        return Err("volume reduction lowering differs from the verified program".into());
    }
    gfx::raphael_ring(device, IpType::Compute)?;
    let local = stage(device, &plan.local, 4)?;
    let mut root: [u8; REDUCTION_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, local.va),
    );
    let inputs = native::bind_tiled_inputs(device, &[plan.views.source], &mut root, &[source])?;
    let targets = [plan.views.destination];
    let mut outputs = native::bind_images(device, &targets, &mut root, Some(&[before]))?;
    let root = stage(device, &root, 8)?;
    let [lo, hi] = address_words(root.va);
    let [x, y, z] = plan.start;
    native::submit(
        device,
        request,
        &shader,
        vec![0, 0, 0, 0, lo, hi, x, y, z],
        &[&root, &local, &inputs[0].buffer, &outputs[0].buffer],
    )?;
    let [output]: [Output; 1] = native::download_outputs(&mut outputs, &targets)?
        .try_into()
        .map_err(|_| "volume reduction did not return one output")?;
    let layout = &targets[0].guest;
    let end = plan.start.map(|origin| origin + GROUPS);
    for z in 0..targets[0].extent[2] {
        for y in 0..64 {
            for x in 0..64 {
                if (plan.start[0]..end[0]).contains(&x)
                    && (plan.start[1]..end[1]).contains(&y)
                    && (plan.start[2]..end[2]).contains(&z)
                {
                    continue;
                }
                let offset = layout.offset(0, x, y, z) as usize;
                if output.guest_bytes[offset..offset + 8] != before.bytes[offset..offset + 8] {
                    return Err("volume reduction modified an unassigned coarse voxel".into());
                }
            }
        }
    }
    Ok(output)
}
