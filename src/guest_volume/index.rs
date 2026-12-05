//! Native generation of the captured one- and two-record dense volume indices.

use super::{
    INITIATOR, Output, Request, THREADS, address, checked_range, dwords, exact_span, native,
    overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{DOMAIN_GTT, Device, IpType};
use crate::gfx;
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const INDEX_DWORDS: usize = 132;
pub const INDEX_SRT_BYTES: usize = 0x30;
pub const INDEX_OUTPUT_BYTES: usize = 64 * 64 * 64 * size_of::<u32>();
pub const INDEX_RSRC: [u32; 3] = [0x402c_0103, 0x138a, 0];

const SHA256: [u8; 32] = [
    0x20, 0xfc, 0x60, 0x85, 0x39, 0xb7, 0x34, 0x32, 0x6c, 0xa5, 0x84, 0xb8, 0x9c, 0x87, 0x49, 0x27,
    0x9e, 0xa8, 0xd9, 0x0b, 0x02, 0x51, 0x73, 0xce, 0x61, 0x4b, 0x9b, 0x97, 0x67, 0x13, 0x0e, 0xf4,
];
const LOCAL_BYTES: usize = 0x138;
const RECORD_BYTES: usize = 0x64;
const GUARD_BYTES: usize = 64 * 1024;
const POISON: u8 = 0xa5;

struct Plan {
    destination: Range<u64>,
    locals: [u8; LOCAL_BYTES],
    records: Vec<u8>,
}

fn float(data: &[u8], offset: usize) -> f32 {
    f32::from_bits(dwords::<1>(&data[offset..])[0])
}

fn validate_records(records: &[u8]) -> Result<(), String> {
    for record in records.chunks_exact(RECORD_BYTES) {
        // The scalar loop uses one affine transform, three min/max pairs and three dimensions.
        if !(0..0x48)
            .step_by(4)
            .all(|offset| float(record, offset).is_finite())
            || dwords::<3>(&record[0x48..]) != [1; 3]
            || !(0..3).all(|axis| {
                let width = float(record, 0x3c + 4 * axis) - float(record, 0x30 + 4 * axis);
                width.is_finite() && width > 0.0 && width.recip().is_finite()
            })
        {
            return Err("dense volume index record has unsupported transform or bounds".into());
        }
    }
    Ok(())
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
        || [request.rsrc1, request.rsrc2, request.rsrc3] != INDEX_RSRC
        || !matches!(request.user_data[4], 1 | 2)
        || shader.len() != INDEX_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("dense volume index differs from the captured shader or launch".into());
    }
    let root = checked_range(
        address(request.user_data[2], request.user_data[3]),
        INDEX_SRT_BYTES as u64,
        8,
    )?;
    exact_span(srt, &root)?;
    let local = buffer_range(dwords(srt.bytes), LOCAL_BYTES, 1)?;
    let record_table = buffer_range(dwords(&srt.bytes[0x10..]), RECORD_BYTES, 128)?;
    let destination = buffer_range(dwords(&srt.bytes[0x20..]), size_of::<u32>(), 64 * 64 * 64)?;
    let ranges = [&root, &local, &record_table, &destination];
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|previous| overlap(previous, range))
        {
            return Err(
                "dense volume index needs disjoint scalar, record, and output backing".into(),
            );
        }
    }

    let mut locals = [0; LOCAL_BYTES];
    for range in [0x78..0x84, 0x90..0x98, 0xa8..0xac] {
        read(local.start + range.start as u64, &mut locals[range])
            .map_err(|error| format!("dense volume index parameters: {error}"))?;
    }
    if dwords::<2>(&locals[0x90..]) != [64; 2]
        || float(&locals, 0xa8) != 1.0
        || !(0x78..0x84)
            .step_by(4)
            .all(|offset| float(&locals, offset).is_finite())
    {
        return Err("dense volume index parameters differ from the 64³ launch".into());
    }
    let mut records = vec![0; RECORD_BYTES * request.user_data[4] as usize];
    read(record_table.start, &mut records)
        .map_err(|error| format!("dense volume index records: {error}"))?;
    validate_records(&records)?;
    Ok(Plan {
        destination,
        locals,
        records,
    })
}

/// Validates the captured dispatch and returns the exact raw destination range.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Range<u64>, String> {
    Ok(plan(request, shader, srt, read)?.destination)
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let native = rdna2::lower(&words)?;
    rdna2::verify(&words, &native)?;
    if native.pc_relocs != 0 || native.image_sample_adjustments != 0 {
        return Err("dense volume index lowering introduced an unexpected dependency".into());
    }
    Ok(native)
}

fn checked_output(memory: &[u8], record_count: u32) -> Result<&[u8], String> {
    let end = GUARD_BYTES + INDEX_OUTPUT_BYTES;
    let output = memory
        .get(GUARD_BYTES..end)
        .filter(|_| memory.len() >= end + GUARD_BYTES)
        .ok_or("dense volume index native allocation is too small")?;
    if memory[..GUARD_BYTES]
        .iter()
        .chain(&memory[end..])
        .any(|&byte| byte != POISON)
    {
        return Err("dense volume index modified a native allocation guard".into());
    }
    // IDs are one-based and packed in increasing row order. Poison cannot be a valid result.
    if output
        .chunks_exact(4)
        .any(|record| match dwords::<1>(record)[0] {
            0 | 1 => false,
            2 | 0x0201 => record_count != 2,
            _ => true,
        })
    {
        return Err(
            "dense volume index output is incomplete or contains an invalid record ID".into(),
        );
    }
    Ok(output)
}

/// Runs the original shader through the GFX1036 lowering and returns only its fenced output.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Output, String> {
    let plan = plan(request, shader, srt, read)?;
    let program = lower(shader)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let locals = stage(device, &plan.locals, 4)?;
    let records = stage(device, &plan.records, 4)?;
    let mut output = device.alloc((INDEX_OUTPUT_BYTES + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    checked_range(output.va, output.size, 4)?;
    output.try_bytes()?.fill(POISON);

    let mut root: [u8; INDEX_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(
        &mut root[..16],
        &rebase_vsharp(dwords(srt.bytes), locals.va),
    );
    let mut record_descriptor = rebase_vsharp(dwords(&srt.bytes[0x10..]), records.va);
    // Expose only the rows staged in the private buffer.
    let record_count = request.user_data[4];
    record_descriptor[2] = record_count;
    put_words(&mut root[0x10..0x20], &record_descriptor);
    put_words(
        &mut root[0x20..],
        &rebase_vsharp(dwords(&srt.bytes[0x20..]), output.va + GUARD_BYTES as u64),
    );
    let root = stage(device, &root, 8)?;
    let [lo, hi] = address_words(root.va);
    native::submit(
        device,
        request,
        &program,
        vec![0, 0, lo, hi, record_count],
        &[&root, &locals, &records, &output],
    )?;
    Ok(Output {
        guest_va: plan.destination.start,
        guest_bytes: checked_output(output.try_bytes()?, record_count)?.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_requires_complete_bounded_indices_and_intact_guards() {
        let mut buffer = vec![POISON; INDEX_OUTPUT_BYTES + 2 * GUARD_BYTES];
        assert!(checked_output(&buffer, 2).is_err());
        let end = GUARD_BYTES + INDEX_OUTPUT_BYTES;
        buffer[GUARD_BYTES..end].fill(0);
        put_words(&mut buffer[GUARD_BYTES..end], &[1, 2, 0x0201]);
        assert_eq!(
            checked_output(&buffer, 2).unwrap().len(),
            INDEX_OUTPUT_BYTES
        );
        assert!(checked_output(&buffer, 1).is_err());
        put_words(&mut buffer[GUARD_BYTES..end], &[0x0102]);
        assert!(checked_output(&buffer, 2).is_err());
        buffer[GUARD_BYTES..end].fill(0);
        buffer[end] = 0;
        assert!(checked_output(&buffer, 2).is_err());
    }
}
