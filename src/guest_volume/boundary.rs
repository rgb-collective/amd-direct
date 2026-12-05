//! Native 32-depth RGBA16F volume face updates from the sampled world inputs.

use super::{
    INITIATOR, ImageView, Output, Request, address, checked_range, complex, dwords, exact_span,
    native, overlap,
    propagation::{
        Noise, address_words, buffer_range, noise_view, put_words, rebase_vsharp, stage,
    },
};
use crate::{amdgpu::Device, guest_resources::GuestSpan, isa::rdna2};
use sha2::{Digest, Sha256};

pub const BOUNDARY_DWORDS: [usize; 2] = [408, 404];
pub const BOUNDARY_SRT_BYTES: usize = 0x50;
const LOCAL_BYTES: usize = 0x138;
const RSRC: [u32; 3] = [0x402c_01c6, 0xb8c, 0];
const EXTENT: [u32; 3] = [64, 64, 32];
const X_DIGEST: [u8; 32] = [
    0x41, 0x25, 0x69, 0xd8, 0xa3, 0xdd, 0xdc, 0x9e, 0x4b, 0x5d, 0x78, 0xac, 0x2f, 0x70, 0xa8, 0x0a,
    0xa7, 0x6a, 0xa9, 0x06, 0x6f, 0x17, 0xaf, 0x8a, 0xcb, 0x25, 0x53, 0x38, 0xf9, 0xe6, 0x7c, 0x81,
];
const Y_DIGEST: [u8; 32] = [
    0xbb, 0xa8, 0x5f, 0x4e, 0x28, 0x39, 0x29, 0x24, 0x5c, 0x32, 0x3b, 0x59, 0x6e, 0xa6, 0x89, 0xdc,
    0x7f, 0x19, 0xf2, 0x79, 0x55, 0x92, 0xeb, 0x13, 0xc7, 0x38, 0x83, 0x4d, 0xbb, 0xfb, 0x8e, 0x03,
];
const Z_DIGEST: [u8; 32] = [
    0x4a, 0x96, 0x6e, 0x2b, 0xd7, 0x25, 0xf1, 0x64, 0xf7, 0x19, 0xf2, 0x75, 0x11, 0xc9, 0xfd, 0x0d,
    0x51, 0x60, 0xf0, 0xb6, 0x6c, 0xdc, 0x5e, 0xae, 0x72, 0xdb, 0xb0, 0x0c, 0x2c, 0x94, 0xf0, 0x19,
];

#[derive(Clone, Copy)]
enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    fn contains(self, [x, y, z]: [u32; 3]) -> bool {
        match self {
            Self::X => (x == 0 || x == 63) && (1..31).contains(&z),
            Self::Y => (y == 0 || y == 63) && (1..63).contains(&x),
            Self::Z => (z == 0 || z == 31) && (1..63).contains(&y),
        }
    }
}

struct Plan {
    axis: Axis,
    destination: ImageView,
    local: [u8; LOCAL_BYTES],
    noise: Noise,
    sampled: complex::SampledClosure,
}

fn float(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(dwords::<1>(&data[offset..])[0])
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.initiator != INITIATOR
        || request.threads != [8, 4, 1]
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("volume face differs from the verified launch registers".into());
    }
    let digest: [u8; 32] = Sha256::digest(shader).into();
    let axis = match (shader.len() / 4, request.groups, digest) {
        (408, [8, 8, 2], X_DIGEST) => Axis::X,
        (404, [8, 8, 2], Y_DIGEST) => Axis::Y,
        (408, [8, 16, 2], Z_DIGEST) => Axis::Z,
        _ => return Err("volume face differs from the verified program or workgroups".into()),
    };
    let [_, _, _, _, root_lo, root_hi, ..] = request.user_data;
    let root = checked_range(address(root_lo, root_hi), BOUNDARY_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_range = buffer_range(dwords(srt.bytes), LOCAL_BYTES, 1)?;
    let (noise_descriptor, noise_range) = noise_view(&srt.bytes[0x10..0x30])?;
    let destination = ImageView::from_srt(srt.bytes, 0x30, EXTENT[2], 71)?;
    let ranges = [&root, &local_range, &noise_range, &destination.guest_range];
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|previous| overlap(previous, range))
        {
            return Err("volume face requires disjoint local and image backing".into());
        }
    }
    let mut local = [0; LOCAL_BYTES];
    read(local_range.start, &mut local)?;
    if dwords::<3>(&local[0x90..]) != EXTENT
        || (0xc..0x18)
            .chain(0x78..0x84)
            .chain(0x9c..0xb0)
            .step_by(4)
            .any(|offset| !float(&local, offset).is_finite())
        || (0x9c..=0xa8)
            .step_by(4)
            .any(|offset| float(&local, offset) <= 0.0)
    {
        return Err("volume face requires finite measured lattice controls".into());
    }
    let origin = [0x78, 0x7c, 0x80].map(|offset| float(&local, offset));
    let sampled = complex::capture_sampled_at_depth(
        request,
        std::slice::from_ref(&destination),
        origin,
        float(&local, 0xa8),
        EXTENT[2] as usize,
        &mut read,
    )?;
    let noise = Noise::snapshot(noise_descriptor, &noise_range, &mut read)?;
    Ok(Plan {
        axis,
        destination,
        local,
        noise,
        sampled,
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
    let plan = plan(request, shader, srt, read)?;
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
        program.mads,
        program.branches,
        program.pc_relocs,
        program.image_sample_adjustments,
    ) != (original.len() + 208, 29, 63, 8, 0, 0)
    {
        return Err("volume face lowering differs from the verified program".into());
    }
    let local = stage(device, &plan.local, 4)?;
    let (noise, noise_descriptor) = plan.noise.bind(device)?;
    let sampled = plan.sampled.mount(device)?;
    let mut root: [u8; BOUNDARY_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..0x10],
        &rebase_vsharp(dwords(srt.bytes), local.va),
    );
    put_words(&mut root[0x10..0x30], &noise_descriptor);
    let images = [plan.destination];
    let mut targets = native::bind_images(device, &images, &mut root, Some(&[before]))?;
    let root = stage(device, &root, 8)?;
    let [global, common] = sampled.roots();
    let user = [global, common, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    let mut bindings = sampled.buffers();
    bindings.extend([&root, &local, &noise, &targets[0].buffer]);
    native::submit(device, request, &program, user, &bindings)?;
    let output = native::download_outputs(&mut targets, &images)?
        .pop()
        .ok_or("volume face did not return its destination")?;
    for z in 0..EXTENT[2] {
        for y in 0..EXTENT[1] {
            for x in 0..EXTENT[0] {
                let offset = images[0].guest.offset(0, x, y, z) as usize;
                let texel = &output.guest_bytes[offset..offset + 8];
                if texel != &before.bytes[offset..offset + 8]
                    && (!plan.axis.contains([x, y, z])
                        || texel[..6]
                            .chunks_exact(2)
                            .any(|half| half[1] & 0x7c == 0x7c)
                        || u16::from_le_bytes(texel[6..8].try_into().unwrap()) > 0x3c00)
                {
                    return Err(
                        "volume face changed texels outside its checked result footprint".into(),
                    );
                }
            }
        }
    }
    Ok(output)
}
