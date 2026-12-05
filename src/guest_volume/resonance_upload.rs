//! Native upload of the captured single-channel integer volumes.

use super::{ImageView, Output, Request, checked_range, dwords, exact_span, native, overlap};
use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::tile::{self, Layout};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_DWORDS: usize = 60;
pub const CONTROLS_BYTES: usize = 0x38;

const SHADER_SHA256: [u8; 32] = [
    0xcf, 0x55, 0x97, 0x2b, 0x73, 0x51, 0xe0, 0x0b, 0x47, 0x4b, 0x79, 0x6e, 0x89, 0x48, 0x1c, 0x4d,
    0x49, 0xcd, 0xd0, 0xfa, 0x9e, 0x08, 0x8a, 0x7c, 0xaa, 0x72, 0xc8, 0xf1, 0xe1, 0x21, 0xa4, 0xa2,
];

#[derive(Debug)]
pub struct UploadViews {
    pub controls: Range<u64>,
    pub source: Range<u64>,
    pub destination: ImageView,
    pub requires_before: bool,
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    buffers: [u32; 8],
    controls: GuestSpan<'_>,
) -> Result<UploadViews, String> {
    if shader.len() != SHADER_DWORDS * 4 || Sha256::digest(shader).as_slice() != SHADER_SHA256 {
        return Err("volume upload shader differs from the audited program".into());
    }
    if request.threads != [8, 8, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00c1, 0x0000_0ba0, 0]
    {
        return Err("volume upload launch differs from the audited wave64 program".into());
    }

    let raw = TSharp(request.user_data);
    let number = raw.format();
    let mode = raw.tile_mode();
    let (dimension, guest_bytes) = match (request.groups, number, mode) {
        ([1, 1, 1], 20, tile::R_X_64KB) => (1, 0x10000),
        ([2, 2, 16], 20, tile::LINEAR) => (16, 0x10000),
        ([2, 2, 16], 11, tile::S_4KB) => (16, 0x2000),
        _ => return Err("volume upload destination differs from the three audited views".into()),
    };
    let [
        _,
        hi,
        width_height,
        image_controls,
        depth,
        mip,
        extra,
        metadata,
    ] = raw.0;
    let last = dimension - 1;
    if [
        hi & !0xff,
        width_height,
        image_controls,
        depth,
        mip,
        extra,
        metadata,
    ] != [
        (last & 3) << 30 | number << 20,
        (last >> 2) | last << 14,
        0xa000_0004 | mode << 20,
        last,
        0x0070_0000,
        0,
        0,
    ] {
        return Err("volume upload T# metadata or swizzle differs from the audited view".into());
    }

    let format = tile::format(number).ok_or("unknown volume upload format")?;
    let surface = raw.surface(format, 1, 1)?;
    let guest = Layout::new(&surface)?;
    let linear = Layout::new(&surface.with_mode(tile::LINEAR))?;
    if guest.total_size != guest_bytes || surface.pipe_bank_xor != 0 {
        return Err("volume upload physical layout differs from the audited view".into());
    }
    let destination = checked_range(raw.base_field(), guest_bytes, u64::from(guest.base_align))?;

    let [
        source_lo,
        source_hi,
        source_records,
        source_mode,
        control_lo,
        control_hi,
        control_records,
        control_mode,
    ] = buffers;
    let records = dimension.pow(3);
    if [source_hi >> 16, source_records, source_mode] != [format.bytes, records, number << 12 | 4]
        || [control_hi >> 16, control_records, control_mode] != [16, 4, 0x0004_dfac]
    {
        return Err("volume upload V# format, stride, bounds, or record count changed".into());
    }
    let source_bytes = u64::from(records * format.bytes);
    let source = checked_range(
        super::address(source_lo, source_hi & super::ADDRESS_HI),
        source_bytes,
        u64::from(format.bytes),
    )?;
    let control_range = checked_range(
        super::address(control_lo, control_hi & super::ADDRESS_HI),
        CONTROLS_BYTES as u64,
        16,
    )?;
    exact_span(controls, &control_range)?;
    // The authenticated shader masks x/y/z against this extent, then uses
    // these strides to load four consecutive integer components. The output
    // has one component. Preserve the source record count and its OOB mode
    // so the extra loads at the end of the allocation retain their semantics.
    let expected = [
        dimension * dimension,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        dimension,
        dimension,
        dimension,
        0,
        dimension,
        1,
    ];
    if dwords::<14>(controls.bytes) != expected {
        return Err("volume upload origins, extent, or source strides changed".into());
    }
    if overlap(&source, &control_range)
        || overlap(&source, &destination)
        || overlap(&control_range, &destination)
    {
        return Err("volume upload source, controls, or destination overlap".into());
    }

    Ok(UploadViews {
        controls: control_range,
        source,
        destination: ImageView {
            srt_offset: 0,
            guest_range: destination,
            extent: [dimension; 3],
            format: number,
            raw,
            guest,
            linear,
        },
        requires_before: guest_bytes != source_bytes,
    })
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    buffers: [u32; 8],
    controls: GuestSpan<'_>,
    source: GuestSpan<'_>,
    destination_before: Option<GuestSpan<'_>>,
) -> Result<Output, String> {
    let views = validate(request, shader, buffers, controls)?;
    exact_span(source, &views.source)?;
    let view = &views.destination;
    let mut guest_bytes = match destination_before {
        Some(before) => {
            exact_span(before, &view.guest_range)?;
            before.bytes.to_vec()
        }
        None if !views.requires_before => vec![0; view.guest.total_size as usize],
        None => {
            return Err("volume upload needs destination backing to preserve guest padding".into());
        }
    };

    let original: Vec<u32> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    if lowered.code.len() != 76
        || lowered.vgprs != 7
        || lowered.mads != 0
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("volume upload lowering differs from the verified native shader".into());
    }

    let source = device.alloc_initialized(source.bytes, DOMAIN_GTT)?;
    let controls = device.alloc_initialized(controls.bytes, DOMAIN_GTT)?;
    checked_range(source.va, source.size, 16)?;
    checked_range(controls.va, controls.size, 16)?;
    let mut descriptor = [0; 32];
    let mut images =
        native::bind_images(device, std::slice::from_ref(view), &mut descriptor, None)?;
    let mut user_data = dwords::<8>(&descriptor).to_vec();
    user_data.extend(super::propagation::rebase_vsharp(
        buffers[..4].try_into().unwrap(),
        source.va,
    ));
    user_data.extend(super::propagation::rebase_vsharp(
        buffers[4..].try_into().unwrap(),
        controls.va,
    ));
    let image = &mut images[0].buffer;
    native::submit(
        device,
        request,
        &lowered,
        user_data,
        &[&source, &controls, image],
    )?;

    let native_bytes = native::checked_texels(view, image.try_bytes()?)?;
    let levels = tile::detile(&view.linear.surface, native_bytes)?;
    tile::tile_into(&view.guest.surface, &levels, &mut guest_bytes)?;
    Ok(Output {
        guest_va: view.guest_range.start,
        guest_bytes,
    })
}
