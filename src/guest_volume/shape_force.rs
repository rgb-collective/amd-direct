//! Native partial RGBA16F volume updates from the measured kind-four shape records.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, dwords, exact_span,
    native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::{amdgpu::Device, guest_resources::GuestSpan, isa::rdna2};
use sha2::{Digest, Sha256};

pub const SHAPE_DWORDS: usize = 2012;
pub const SHAPE_SRT_BYTES: usize = 0x40;
const RSRC: [u32; 3] = [0x402c_020b, 0x138e, 0];
const SHA256: [u8; 32] = [
    0x44, 0x06, 0x59, 0x04, 0x6a, 0x8b, 0x19, 0xf5, 0x53, 0xb5, 0xe9, 0xa9, 0xf1, 0x5e, 0xeb, 0xb5,
    0xef, 0xea, 0xe5, 0x0b, 0xc7, 0x79, 0x4a, 0x7c, 0x3f, 0x91, 0x87, 0xc9, 0x00, 0x7d, 0x70, 0x6f,
];
const LOCAL_BYTES: usize = 0x138;
const RECORD_BYTES: usize = 0x31c;
const RECORD_CAPACITY: u32 = 128;
const MAX_ACTIVE_RECORDS: u32 = 32;
const COMMON_BYTES: usize = 0x550;
const CLAMP_OFFSET: usize = 0xc4;
const COMMON_COEFFICIENT: usize = 0x90;

struct Plan {
    destination: ImageView,
    local: [u8; LOCAL_BYTES],
    records: Vec<u8>,
    common_descriptor: [u32; 4],
    common_value: [u8; 4],
}

fn word(data: &[u8], offset: usize) -> u32 {
    dwords::<1>(&data[offset..])[0]
}

fn float(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(data, offset))
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let [_, _, common_lo, common_hi, root_lo, root_hi, count, _] = request.user_data;
    if !matches!(request.groups, [16, 16, 8 | 16])
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || !(1..=MAX_ACTIVE_RECORDS).contains(&count)
        || shader.len() != SHAPE_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume shape forces differ from the verified shader or launch".into());
    }
    let root = checked_range(address(root_lo, root_hi), SHAPE_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_range = buffer_range(dwords(srt.bytes), LOCAL_BYTES, 1)?;
    let records = buffer_range(dwords(&srt.bytes[0x10..]), RECORD_BYTES, RECORD_CAPACITY)?;
    let common_root = checked_range(address(common_lo, common_hi), 16, 8)?;
    let destination = ImageView::from_srt(srt.bytes, 0x20, request.groups[2] * THREADS[2], 71)?;
    let mut common_bytes = [0; 16];
    read(common_root.start, &mut common_bytes)?;
    let common_descriptor = dwords(&common_bytes);
    let common_range = buffer_range(common_descriptor, COMMON_BYTES / 2, 2)?;
    let ranges = [
        &root,
        &local_range,
        &records,
        &common_root,
        &common_range,
        &destination.guest_range,
    ];
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|previous| overlap(previous, range))
        {
            return Err("volume shape forces require disjoint control and image backing".into());
        }
    }

    let mut local = [0; LOCAL_BYTES];
    for (offset, size) in [(0x78, 12), (0xa8, 4), (CLAMP_OFFSET, 4)] {
        read(
            local_range.start + offset as u64,
            &mut local[offset..offset + size],
        )?;
    }
    if [0x78, 0x7c, 0x80, 0xa8, CLAMP_OFFSET]
        .into_iter()
        .any(|offset| !float(&local, offset).is_finite())
        || float(&local, 0xa8) <= 0.0
        || !(0.0..=65504.0).contains(&float(&local, CLAMP_OFFSET))
    {
        return Err(
            "volume shape forces require finite lattice and half-float clamp controls".into(),
        );
    }
    let mut common_value = [0; 4];
    read(
        common_range.start + COMMON_COEFFICIENT as u64,
        &mut common_value,
    )?;
    if !float(&common_value, 0).is_finite() {
        return Err("volume shape force coefficient must be finite".into());
    }

    let mut active = vec![0; count as usize * RECORD_BYTES];
    for (index, record) in active.chunks_exact_mut(RECORD_BYTES).enumerate() {
        read(records.start + (index * RECORD_BYTES) as u64, record)?;
        // Kind four branches before the variable-length node loads. Its reads
        // are fixed offsets in the record, with one reciprocal using +0x8c.
        if word(record, 0x4c) != 4
            || word(record, 0x58) != 1
            || (0..0x98)
                .step_by(4)
                .filter(|offset| !matches!(offset, 0x4c | 0x58))
                .any(|offset| !float(record, offset).is_finite())
            || float(record, 0x8c) <= 0.0
        {
            return Err(format!(
                "volume shape force record {index} differs from the measured kind-four profile"
            ));
        }
    }
    Ok(Plan {
        destination,
        local,
        records: active,
        common_descriptor,
        common_value,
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
    ) != (3116, 49, 420, 41, 0, 0)
    {
        return Err("volume shape force lowering differs from the verified program".into());
    }

    let local = stage(device, &plan.local, 4)?;
    let records = stage(device, &plan.records, 4)?;
    let mut common = [0; COMMON_BYTES];
    common[COMMON_COEFFICIENT..COMMON_COEFFICIENT + 4].copy_from_slice(&plan.common_value);
    let common = stage(device, &common, 4)?;
    let mut common_root = [0; 16];
    put_words(
        &mut common_root,
        &rebase_vsharp(plan.common_descriptor, common.va),
    );
    let common_root = stage(device, &common_root, 8)?;

    let mut root: [u8; SHAPE_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..0x10],
        &rebase_vsharp(dwords(srt.bytes), local.va),
    );
    let mut record_descriptor = rebase_vsharp(dwords(&srt.bytes[0x10..]), records.va);
    record_descriptor[2] = request.user_data[6];
    put_words(&mut root[0x10..0x20], &record_descriptor);
    let images = [plan.destination];
    let mut targets = native::bind_images(device, &images, &mut root, Some(&[before]))?;
    let root = stage(device, &root, 8)?;
    let [common_lo, common_hi] = address_words(common_root.va);
    let [root_lo, root_hi] = address_words(root.va);
    native::submit(
        device,
        request,
        &program,
        vec![
            0,
            0,
            common_lo,
            common_hi,
            root_lo,
            root_hi,
            request.user_data[6],
        ],
        &[
            &common_root,
            &common,
            &root,
            &local,
            &records,
            &targets[0].buffer,
        ],
    )?;

    let output = native::download_outputs(&mut targets, &images)?
        .pop()
        .ok_or("volume shape forces did not return their image")?;
    for (texel, previous) in output
        .guest_bytes
        .chunks_exact(8)
        .zip(before.bytes.chunks_exact(8))
    {
        if texel != previous
            && (texel[6..8] != [0, 0x3c]
                || texel[..6]
                    .chunks_exact(2)
                    .any(|half| half[1] & 0x7c == 0x7c))
        {
            return Err("volume shape forces returned an invalid updated texel".into());
        }
    }
    Ok(output)
}
