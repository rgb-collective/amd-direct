//! Measured 5367 relaxation of disjoint RG16_FLOAT volume pairs.

use super::{
    INITIATOR, Output, Request, THREADS, address, checked_range, dwords, exact_span,
    filter::{FilterViews, output_view, publish},
    native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{Device, IpType};
use crate::gfx;
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};

pub const RELAXATION_DWORDS: usize = 148;
pub const RELAXATION_SRT_BYTES: usize = 0x50;
pub const RELAXATION_RSRC: [u32; 3] = [0x402c_0083, 0x0001_138c, 0];

const SHA256: [u8; 32] = [
    0x9c, 0xcf, 0x93, 0x5b, 0x00, 0x16, 0xeb, 0xdb, 0x4b, 0x36, 0xc0, 0x59, 0x42, 0x3b, 0x4a, 0x2a,
    0xb5, 0x24, 0x53, 0x31, 0x75, 0x15, 0xaa, 0xcb, 0xb9, 0x69, 0xdc, 0x71, 0x54, 0x13, 0xea, 0x1d,
];
const LOCAL_BYTES: usize = 0x138;
const SCALAR_OFFSET: usize = 0xa8;

struct Plan {
    views: FilterViews,
    local_descriptor: [u32; 4],
    scalar: [u8; 4],
    depth: u32,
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
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RELAXATION_RSRC
        || shader.len() != RELAXATION_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume relaxation differs from its captured shader or launch".into());
    }
    let depth = request.groups[2] * THREADS[2];
    let [_, _, _, _, lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), RELAXATION_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;

    let local_descriptor = dwords(srt.bytes);
    let local = buffer_range(local_descriptor, LOCAL_BYTES, 1)?;
    let scalar = local.start + SCALAR_OFFSET as u64..local.start + SCALAR_OFFSET as u64 + 4;
    let destination = output_view(srt.bytes, 0x10)?;
    let source = output_view(srt.bytes, 0x30)?;
    let ranges = [&root, &local, &destination.guest_range, &source.guest_range];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err(
                "volume relaxation needs disjoint source, destination and scalar resources".into(),
            );
        }
    }
    let mut bytes = [0; 4];
    read(scalar.start, &mut bytes)
        .map_err(|error| format!("volume relaxation local scalar: {error}"))?;
    if !matches!(
        (depth, u32::from_le_bytes(bytes)),
        (32, 0x3f00_0000 | 0x4080_0000) | (64, 0x3f80_0000)
    ) {
        return Err("volume relaxation scalar differs from the captured step size".into());
    }
    Ok(Plan {
        views: FilterViews {
            scalar,
            inputs: vec![source],
            outputs: vec![destination],
        },
        local_descriptor,
        scalar: bytes,
        depth,
    })
}

/// Validates one ping-pong dispatch. Both volume views refer to whole writable/readable
/// tile5 allocations. Runtime views must contain the latest bytes in queue order.
pub fn validate_relaxation(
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
    ) != (228, 15, 1, 1)
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("volume relaxation lowering differs from the verified GFX10.3 program".into());
    }
    // The checked equation uses direct neighbor loads on Raphael. The original
    // LDS path can deliver different values to consumers across repeated runs.
    lowered.code = include_bytes!(concat!(
        env!("OUT_DIR"),
        "/guest_volume_relaxation_direct.bin"
    ))
    .chunks_exact(4)
    .map(|word| dwords::<1>(word)[0])
    .collect();
    lowered.vgprs = 11;
    Ok(lowered)
}

fn updates(x: u32, y: u32, z: u32, depth: u32, center: impl FnOnce() -> u16) -> bool {
    if !(1..=64).contains(&x) || !(1..=64).contains(&y) || !(1..=depth).contains(&z) {
        return false;
    }
    let bits = center();
    bits & 0x7c00 != 0x7c00 || bits & 0x03ff == 0
}

/// Runs the captured shader with ordered source and destination snapshots. Each lane
/// reads its own old destination G, while neighbor reads are from the disjoint source.
/// Halo voxels, skipped NaN centers, and physical padding retain their exact prior bytes.
pub fn execute_relaxation(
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
            "volume relaxation needs one ordered source and one destination preimage".into(),
        );
    };
    let view = &plan.views.outputs[0];
    let import = &plan.views.inputs[0];
    exact_span(*source, &import.guest_range)?;
    exact_span(*destination, &view.guest_range)?;
    let shader = lower(shader)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let mut locals = [0; LOCAL_BYTES];
    locals[SCALAR_OFFSET..SCALAR_OFFSET + 4].copy_from_slice(&plan.scalar);
    let locals = stage(device, &locals, 4)?;
    let mut root: [u8; RELAXATION_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, locals.va),
    );
    let source_image =
        native::bind_images(device, &plan.views.inputs, &mut root, Some(ordered_inputs))?;
    let mut output_images =
        native::bind_images(device, &plan.views.outputs, &mut root, Some(output_before))?;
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
        &[
            &root,
            &locals,
            &source_image[0].buffer,
            &output_images[0].buffer,
        ],
    )?;
    let bytes = native::checked_texels(view, output_images[0].buffer.try_bytes()?)?;
    let guest_bytes = publish(view, bytes, destination.bytes, |x, y, z| {
        updates(x, y, z, plan.depth, || {
            let index = import.guest.offset(0, x, y, z) as usize;
            u16::from_le_bytes(source.bytes[index..index + 2].try_into().unwrap())
        })
    })?;
    Ok(vec![Output {
        guest_va: view.guest_range.start,
        guest_bytes,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxation_preserves_halo_and_all_nan_center_encodings() {
        for (x, y, z, depth) in [
            (0, 1, 1, 32),
            (64, 65, 1, 64),
            (64, 64, 33, 32),
            (1, 1, 0, 64),
        ] {
            assert!(!updates(x, y, z, depth, || panic!(
                "halo must not inspect source"
            )));
        }
        for bits in [0x7c01, 0x7e00, 0xfc01, 0xffff] {
            assert!(!updates(1, 1, 32, 32, || bits));
            assert!(!updates(64, 64, 64, 64, || bits));
        }
        for bits in [0, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x3c00] {
            assert!(updates(1, 1, 32, 32, || bits));
            assert!(updates(64, 64, 64, 64, || bits));
        }
    }
}
