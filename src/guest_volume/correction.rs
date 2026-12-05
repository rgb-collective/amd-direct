//! Captured 2cb9 correction of an ordered RGBA16F volume from a disjoint RG16F halo.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, dwords, exact_span,
    filter::{FilterViews, output_view},
    native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{Device, IpType};
use crate::gfx;
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};

pub const CORRECTION_DWORDS: usize = 180;
pub const CORRECTION_SRT_BYTES: usize = 0x70;
pub const CORRECTION_RSRC: [u32; 3] = [0x402c_00c3, 0x0001_138c, 0];

const SHA256: [u8; 32] = [
    0x21, 0x62, 0x24, 0x30, 0xfa, 0xd1, 0xb6, 0x2f, 0xa0, 0x33, 0x30, 0x09, 0xdf, 0x67, 0x79, 0x10,
    0x67, 0xbd, 0x5c, 0x1f, 0x53, 0xad, 0x21, 0x9b, 0xc9, 0xc1, 0x9a, 0xf8, 0x35, 0x6a, 0xb2, 0x7e,
];
const LOCAL_BYTES: usize = 0x138;
const OFFSETS: [usize; 2] = [0xac, 0xc4];

struct Plan {
    views: FilterViews,
    local_descriptor: [u32; 4],
    scalars: [[u8; 4]; 2],
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || !matches!(request.groups, [16, 16, 8 | 16])
        || [request.rsrc1, request.rsrc2, request.rsrc3] != CORRECTION_RSRC
        || shader.len() != CORRECTION_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume correction differs from its captured shader or launch".into());
    }
    let [_, _, _, _, lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), CORRECTION_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    if srt.bytes[0x10..0x30] != srt.bytes[0x30..0x50] {
        return Err("volume correction SRT+0x10 must duplicate its destination view".into());
    }

    let local_descriptor = dwords(srt.bytes);
    let local = buffer_range(local_descriptor, LOCAL_BYTES, 1)?;
    let depth = request.groups[2] * THREADS[2];
    let destination = ImageView::from_srt(srt.bytes, 0x30, depth, 71)?;
    let source = output_view(srt.bytes, 0x50)?;
    let ranges = [&root, &local, &destination.guest_range, &source.guest_range];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err(
                "volume correction needs disjoint source, destination and scalar resources".into(),
            );
        }
    }

    let mut scalars = [[0; 4]; 2];
    for (offset, bytes) in OFFSETS.into_iter().zip(&mut scalars) {
        read(local.start + offset as u64, bytes)
            .map_err(|error| format!("volume correction local scalar +{offset:#x}: {error}"))?;
    }
    let [reciprocal, clamp] = scalars.map(u32::from_le_bytes);
    if clamp != 0x41f0_0001
        || !matches!(
            (depth, reciprocal),
            (32, 0x4000_0000 | 0x3e80_0000) | (64, 0x3f80_0000)
        )
    {
        return Err("volume correction needs the measured reciprocal and clamp controls".into());
    }

    Ok(Plan {
        views: FilterViews {
            scalar: local.start + OFFSETS[0] as u64..local.start + OFFSETS[1] as u64 + 4,
            inputs: vec![source],
            outputs: vec![destination],
        },
        local_descriptor,
        scalars,
    })
}

/// Verifies the shader, halo and destination geometry, and both scalar values.
/// The read callback supplies the two reachable dwords rather than the gap between them.
pub fn validate_correction(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<FilterViews, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let mut lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
    ) != (260, 17, 3, 2)
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("volume correction lowering differs from the verified GFX10.3 program".into());
    }
    // Preserve the verified arithmetic and use the same direct halo reads as
    // relaxation, avoiding intermittent results from the original LDS path.
    lowered.code = include_bytes!(concat!(
        env!("OUT_DIR"),
        "/guest_volume_correction_direct.bin"
    ))
    .chunks_exact(4)
    .map(|word| dwords::<1>(word)[0])
    .collect();
    lowered.vgprs = 22;
    Ok(lowered)
}

/// Runs the exact shader. Each invocation reads its own old RGBA value and uses
/// the disjoint source for the center and six halo neighbors. Every destination
/// texel is written, including explicit zero RGBA when the source center is NaN.
pub fn execute_correction(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ordered_inputs: &[GuestSpan<'_>],
    output_before: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, read)?;
    let ([source], [destination]) = (ordered_inputs, output_before) else {
        return Err(
            "volume correction needs one ordered source and one destination preimage".into(),
        );
    };
    exact_span(*source, &plan.views.inputs[0].guest_range)?;
    exact_span(*destination, &plan.views.outputs[0].guest_range)?;
    let shader = lower(shader)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let mut locals = [0; LOCAL_BYTES];
    for (offset, scalar) in OFFSETS.into_iter().zip(plan.scalars) {
        locals[offset..offset + 4].copy_from_slice(&scalar);
    }
    let locals = stage(device, &locals, 4)?;
    let mut root: [u8; CORRECTION_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, locals.va),
    );
    let input = native::bind_images(device, &plan.views.inputs, &mut root, Some(ordered_inputs))?;
    let mut output =
        native::bind_images(device, &plan.views.outputs, &mut root, Some(output_before))?;
    root.copy_within(0x30..0x50, 0x10);
    let root = stage(device, &root, 8)?;
    let user = [0, 0, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    native::submit(
        device,
        request,
        &shader,
        user,
        &[&root, &locals, &input[0].buffer, &output[0].buffer],
    )?;
    native::download_outputs(&mut output, &plan.views.outputs)
}
