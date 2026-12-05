//! Native volume filters with ordered 66³ border and physical padding preservation.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, complex, dwords,
    exact_span, native, null_descriptor, overlap,
    propagation::{
        CommonBindings, Shared, address_words, buffer_range, check_mixed_source, common, put_words,
        rebase_vsharp, stage,
    },
};
use crate::amdgpu::{Device, IpType};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, tile};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const FILTER_DWORDS: usize = 780;
pub const FILTER_MIXED_DWORDS: usize = 576;
pub const FILTER_SRT_BYTES: usize = 0xd0;
pub const FILTER_RSRC: [u32; 3] = [0x402c_0208, 0x0003_138c, 0];
pub const FILTER_OUTPUT_BYTES: usize = 1_658_880;

const SHA256: [u8; 32] = [
    0x86, 0xc0, 0x68, 0x7a, 0x2b, 0x7c, 0xa4, 0x71, 0x5b, 0xfb, 0x74, 0xb3, 0x7e, 0xb1, 0x96, 0xd4,
    0x34, 0x59, 0x54, 0x5f, 0x24, 0x5a, 0x60, 0x14, 0x41, 0x6d, 0xbc, 0xa6, 0x96, 0x7b, 0x6e, 0xb1,
];
const MIXED_SHA256: [u8; 32] = [
    0xc4, 0x4a, 0x74, 0xb8, 0x12, 0x8b, 0x1f, 0xd0, 0xeb, 0x28, 0xf5, 0x94, 0x7e, 0xc8, 0x77, 0x31,
    0xb9, 0x88, 0xe2, 0xad, 0xc4, 0xa3, 0x4f, 0x20, 0xd9, 0x04, 0x5c, 0x95, 0xf5, 0x9c, 0x7a, 0xff,
];
const MIXED_RSRC: [u32; 3] = [0x402c_0247, 0x0003_138c, 0];
const LOCAL_BYTES: usize = 0xd8;
const LOCAL_STRIDE: usize = 0x138;
const AUXILIARY: u32 = 1 << 30;
const OUTPUT_SIDE: u32 = 66;
const OUTPUT_FORMAT: u32 = 29;

#[derive(Debug)]
pub struct FilterViews {
    pub scalar: Range<u64>,
    pub inputs: Vec<ImageView>,
    /// Complete ordered read/write allocations, including unmodified faces and padding.
    pub outputs: Vec<ImageView>,
}

struct Plan {
    views: FilterViews,
    depth: u32,
    mixed: bool,
    local_descriptor: [u32; 4],
    locals: [u8; LOCAL_BYTES],
    common: Shared,
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    dwords::<1>(&bytes[offset..offset + 4])[0]
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}

fn check_shader(request: &Request, shader: &[u8]) -> Result<bool, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || !matches!(request.groups, [16, 16, 8 | 16])
    {
        return Err("volume filter differs from the captured shader or launch".into());
    }
    let registers = [request.rsrc1, request.rsrc2, request.rsrc3];
    let digest = Sha256::digest(shader);
    if registers == FILTER_RSRC && shader.len() == FILTER_DWORDS * 4 && digest.as_slice() == SHA256
    {
        return Ok(false);
    }
    if registers == MIXED_RSRC
        && request.groups[2] == 16
        && shader.len() == FILTER_MIXED_DWORDS * 4
        && digest.as_slice() == MIXED_SHA256
    {
        return Ok(true);
    }
    Err("volume filter differs from the captured shader or launch".into())
}

fn filter_controls(locals: &[u8; LOCAL_BYTES], depth: u32, mixed: bool) -> Result<bool, String> {
    let sampled = match (mixed, depth, [word(locals, 4), word(locals, 0xd4)]) {
        (false, 32, [1, 0]) | (true, 64, [_, AUXILIARY]) => false,
        (false, 32, [0, 0]) | (false, 64, [0, AUXILIARY]) => true,
        _ => return Err("volume filter branch controls differ from its capture".into()),
    };
    if dwords::<3>(&locals[0x90..]) != [64, 64, depth] {
        return Err(
            "volume filter core dimensions or branch controls differ from its capture".into(),
        );
    }
    if [0x78, 0x7c, 0x80, 0xa8, 0xac, 0xb0, 0xb4]
        .into_iter()
        .any(|offset| !float(locals, offset).is_finite())
        || float(locals, 0xa8) <= 0.0
    {
        return Err(
            "volume filter coordinates or coefficients are outside its finite lattice".into(),
        );
    }
    if mixed {
        check_mixed_source(locals)?;
        if [0x84, 0x88, 0x8c]
            .into_iter()
            .any(|offset| !float(locals, offset).is_finite())
        {
            return Err("mixed-depth volume filter has invalid destination origin".into());
        }
    }
    Ok(sampled)
}

pub(super) fn output_view(srt: &[u8], offset: usize) -> Result<ImageView, String> {
    let raw = TSharp(dwords(&srt[offset..offset + 32]));
    let mut fields: [u32; 7] = raw.0[1..].try_into().unwrap();
    fields[0] &= !0xff;
    if fields != [0x41d0_0000, 0x0010_4010, 0xa050_022c, 65, 0x0070_0000, 0, 0] {
        return Err(format!(
            "volume filter T# SRT+{offset:#x} requires its captured 66³ RG16_FLOAT tile5 image"
        ));
    }
    let format = tile::format(OUTPUT_FORMAT).ok_or("missing RG16_FLOAT texture format")?;
    let surface = raw.surface(format, 1, 1)?;
    let guest = tile::Layout::new(&surface)?;
    let linear = tile::Layout::new(&surface.with_mode(tile::LINEAR))?;
    if guest.total_size != FILTER_OUTPUT_BYTES as u64
        || guest.base_align != 4096
        || linear.slice_size != u64::from(OUTPUT_SIDE * 512)
        || linear.total_size != linear.slice_size * u64::from(OUTPUT_SIDE)
    {
        return Err("volume filter physical image differs from the captured 66³ footprint".into());
    }
    let guest_range = checked_range(
        raw.base_field(),
        guest.total_size,
        u64::from(guest.base_align),
    )?;
    Ok(ImageView {
        srt_offset: offset,
        guest_range,
        extent: [OUTPUT_SIDE; 3],
        format: OUTPUT_FORMAT,
        raw,
        guest,
        linear,
    })
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let mixed = check_shader(request, shader)?;
    let [_, _, _, _, lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), FILTER_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_descriptor = dwords(srt.bytes);
    let local_range = buffer_range(local_descriptor, LOCAL_STRIDE, 1)?;
    let scalar = local_range.start..local_range.start + LOCAL_BYTES as u64;
    let mut locals = [0; LOCAL_BYTES];
    read(scalar.start, &mut locals)
        .map_err(|error| format!("volume filter local scalar record: {error}"))?;
    let depth = request.groups[2] * THREADS[2];
    let sampled = filter_controls(&locals, depth, mixed)?;
    let mut inputs = Vec::with_capacity(3);
    if mixed {
        inputs.push(ImageView::from_srt(srt.bytes, 0x10, 32, 71)?);
    } else {
        null_descriptor(srt.bytes, 0x10)?;
    }
    if depth == 64 {
        inputs.push(ImageView::from_srt(srt.bytes, 0x30, depth, 20)?);
    } else {
        null_descriptor(srt.bytes, 0x30)?;
    }
    inputs.push(ImageView::from_srt(srt.bytes, 0x50, depth, 71)?);
    // SRT+0x70 is populated in both captures. The shader loads only the +0x30/+0x50 pair.
    ImageView::from_srt(srt.bytes, 0x70, depth, 13)?;
    let outputs = vec![output_view(srt.bytes, 0x90)?, output_view(srt.bytes, 0xb0)?];
    let mut ranges = vec![&root, &local_range];
    ranges.extend(inputs.iter().chain(&outputs).map(|view| &view.guest_range));
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|earlier| overlap(earlier, range))
        {
            return Err("volume filter aliases its checked resources".into());
        }
    }

    let (descriptor, data) = common(request, &outputs, &mut read)?;
    if float(&data, 0xc) == 0.0
        || float(&data, 0x10) == float(&data, 0x14)
        || !(float(&data, 0x10) - float(&data, 0x14)).is_finite()
    {
        return Err("volume filter shared coefficient divisors are invalid".into());
    }
    let common = if sampled {
        Shared::Sampled(complex::capture_sampled(
            request,
            &outputs,
            [0x78, 0x7c, 0x80].map(|offset| float(&locals, offset)),
            float(&locals, 0xa8),
            read,
        )?)
    } else {
        Shared::Constants { descriptor, data }
    };
    Ok(Plan {
        views: FilterViews {
            scalar,
            inputs,
            outputs,
        },
        depth,
        mixed,
        locals,
        local_descriptor,
        common,
    })
}

/// Validates captured filter state and snapshots immutable scalars and sampled assets.
/// The caller supplies the ordered volume input and destination backing at execution.
pub fn validate_filter(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<FilterViews, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

fn lower(shader: &[u8], mixed: bool) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    let expected = if mixed {
        (656, 33, 20, 12)
    } else {
        (988, 36, 65, 16)
    };
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
    ) != expected
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("volume filter lowering differs from the verified GFX10.3 program".into());
    }
    Ok(lowered)
}

fn written(x: u32, y: u32, z: u32, depth: u32) -> bool {
    // The shader offsets the core by one and copies a face's interior from its adjacent
    // boundary voxels. It never assigns two or three exterior coordinates to one store.
    if z > depth + 1 {
        return false;
    }
    let borders = u32::from(x == 0 || x == 65)
        + u32::from(y == 0 || y == 65)
        + u32::from(z == 0 || z == depth + 1);
    borders <= 1
}

pub(super) fn publish(
    image: &ImageView,
    native: &[u8],
    original: &[u8],
    writes: impl Fn(u32, u32, u32) -> bool,
) -> Result<Vec<u8>, String> {
    let mut bytes = original.to_vec();
    let stride = image.guest.surface.bytes as usize;
    for z in 0..OUTPUT_SIDE {
        for y in 0..OUTPUT_SIDE {
            for x in 0..OUTPUT_SIDE {
                let source = image.linear.offset(0, x, y, z) as usize;
                let destination = image.guest.offset(0, x, y, z) as usize;
                let native_texel = &native[source..source + stride];
                let prior = &mut bytes[destination..destination + stride];
                if writes(x, y, z) {
                    prior.copy_from_slice(native_texel);
                } else if prior != native_texel {
                    return Err(format!(
                        "native volume filter touched an unassigned voxel [{x},{y},{z}] at SRT+{:#x}",
                        image.srt_offset
                    ));
                }
            }
        }
    }
    Ok(bytes)
}

/// Executes the measured filter with complete ordered inputs and destination preimages.
/// Preserves all logical holes and physical tile padding in its returned guest outputs.
pub fn execute_filter(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ordered_inputs: &[GuestSpan<'_>],
    output_before: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, read)?;
    if ordered_inputs.len() != plan.views.inputs.len()
        || output_before.len() != plan.views.outputs.len()
    {
        return Err(
            "volume filter ordered input or output preimage count differs from preflight".into(),
        );
    }
    for (span, view) in ordered_inputs
        .iter()
        .chain(output_before)
        .zip(plan.views.inputs.iter().chain(&plan.views.outputs))
    {
        exact_span(*span, &view.guest_range)?;
    }
    let shader = lower(shader, plan.mixed)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let common = CommonBindings::bind(device, plan.common)?;
    let local = stage(device, &plan.locals, 4)?;
    let mut root: [u8; FILTER_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, local.va),
    );
    // Remove the unreachable +0x70 pointer from native-visible data.
    root[0x70..0x90].fill(0);
    let inputs = if plan.mixed {
        native::bind_tiled_inputs(device, &plan.views.inputs, &mut root, ordered_inputs)?
    } else {
        native::bind_images(device, &plan.views.inputs, &mut root, Some(ordered_inputs))?
    };
    let mut outputs =
        native::bind_images(device, &plan.views.outputs, &mut root, Some(output_before))?;
    let root = stage(device, &root, 8)?;
    let [global, shared] = common.roots();
    let user = [global, shared, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    let mut buffers = common.buffers();
    buffers.extend([&root, &local]);
    buffers.extend(inputs.iter().chain(&outputs).map(|image| &image.buffer));
    native::submit(device, request, &shader, user, &buffers)?;

    outputs
        .iter_mut()
        .zip(plan.views.outputs.iter().zip(output_before))
        .map(|(native, (view, before))| {
            let bytes = native::checked_texels(view, native.buffer.try_bytes()?)?;
            Ok(Output {
                guest_va: view.guest_range.start,
                guest_bytes: publish(view, bytes, before.bytes, |x, y, z| {
                    written(x, y, z, plan.depth)
                })?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> ImageView {
        let descriptor = [
            0xfb33_2200,
            0x41d0_0000,
            0x0010_4010,
            0xa050_022c,
            65,
            0x0070_0000,
            0,
            0,
        ];
        let mut srt = [0; FILTER_SRT_BYTES];
        put_words(&mut srt[0x90..0xb0], &descriptor);
        output_view(&srt, 0x90).unwrap()
    }

    #[test]
    fn filter_publication_retains_logical_holes_and_all_physical_padding() {
        let view = view();
        let mut original = vec![0x91; FILTER_OUTPUT_BYTES];
        let stride = 4;
        for z in 0..OUTPUT_SIDE {
            for y in 0..OUTPUT_SIDE {
                for x in 0..OUTPUT_SIDE {
                    let at = view.guest.offset(0, x, y, z) as usize;
                    original[at..at + stride].fill(0x37);
                }
            }
        }
        assert_eq!(
            original.iter().filter(|&&byte| byte == 0x91).count(),
            508_896
        );
        for (depth, written_bytes) in [(32, 589_824), (64, 1_146_880)] {
            let mut memory = vec![0xa5; view.linear.total_size as usize];
            for z in 0..OUTPUT_SIDE {
                for y in 0..OUTPUT_SIDE {
                    for x in 0..OUTPUT_SIDE {
                        let at = view.linear.offset(0, x, y, z) as usize;
                        let core = (1..=64).contains(&x) && (1..=64).contains(&y);
                        let face_x = (x == 0 || x == 65) && (1..=64).contains(&y);
                        let face_y = (y == 0 || y == 65) && (1..=64).contains(&x);
                        let valid_z = (1..=depth).contains(&z);
                        let face_z = z == 0 || z == depth + 1;
                        let expected_write =
                            (core && (valid_z || face_z)) || ((face_x || face_y) && valid_z);
                        memory[at..at + stride].fill(if expected_write { 0x24 } else { 0x37 });
                    }
                }
            }
            let guest =
                publish(&view, &memory, &original, |x, y, z| written(x, y, z, depth)).unwrap();
            assert_eq!(
                guest.iter().filter(|&&byte| byte == 0x24).count(),
                written_bytes
            );
            assert_eq!(guest.iter().filter(|&&byte| byte == 0x91).count(), 508_896);
            let edge = view.linear.offset(0, 0, 0, 1) as usize;
            memory[edge] ^= 1;
            assert!(publish(&view, &memory, &original, |x, y, z| written(x, y, z, depth)).is_err());
        }
    }
}
