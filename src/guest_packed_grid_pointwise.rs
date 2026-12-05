//! The captured in-place packed-half multiplication and addition passes.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_packed_grid_followup::{Views, bind_buffer, exact, readback, stage};
use crate::guest_resources::GuestSpan;
use crate::guest_worklist::Request;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 160;
pub const SRT_BYTES: usize = 48;
const MULTIPLY_SHA: [u8; 32] = [
    0x64, 0x13, 0xe7, 0x41, 0x81, 0x5d, 0x25, 0x03, 0x9b, 0x71, 0x28, 0x05, 0x04, 0x21, 0x7c, 0xcb,
    0x05, 0x1b, 0xc1, 0xf2, 0xf1, 0x25, 0x5c, 0xef, 0x7b, 0x7a, 0xc0, 0xec, 0xba, 0x93, 0x15, 0xc7,
];
const ADD_SHA: [u8; 32] = [
    0x3a, 0x1b, 0x12, 0x40, 0x14, 0xd8, 0x0b, 0x8e, 0x08, 0x98, 0x34, 0xe1, 0x93, 0x41, 0xd9, 0xa9,
    0xa4, 0x7e, 0xbb, 0x17, 0x33, 0x21, 0x93, 0xd0, 0x1f, 0x03, 0x40, 0x07, 0xc4, 0xb6, 0x68, 0xf3,
];
const ARENA_RECORDS: u32 = 0x30_0000;
const MAX_ACTIVE_RECORDS: u32 = 1600;
const STRIDE: u64 = 8;
const VA_LIMIT: u64 = 1 << 48;

fn range(address: u64, bytes: u64) -> Result<Range<u64>, String> {
    let end = address.checked_add(bytes).filter(|&end| end <= VA_LIMIT);
    if let Some(end) = end
        && address != 0
        && address.is_multiple_of(STRIDE)
        && bytes != 0
    {
        return Ok(address..end);
    }
    Err("packed-grid pointwise range is invalid".into())
}

fn overlap(first: &Range<u64>, second: &Range<u64>) -> bool {
    first.start < second.end && second.start < first.end
}

fn descriptor(bytes: &[u8]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn buffer([lo, hi, count, flags]: [u32; 4]) -> Result<Range<u64>, String> {
    if hi >> 16 != STRIDE as u32 || flags != 0x0004_5fac {
        return Err("packed-grid pointwise needs the verified packed UINT descriptor".into());
    }
    range(
        u64::from(lo) | u64::from(hi & 0xffff) << 32,
        u64::from(count) * STRIDE,
    )
}

fn records(allocation: &Range<u64>, bias: u32, count: u32) -> Result<Range<u64>, String> {
    // The guest computes the index in a 32-bit VGPR before shifting right two bits.
    let last_scaled_index = u64::from(bias) * 8 + u64::from(count - 1) * 4;
    let start = allocation.start + u64::from(bias) * 16;
    let end = start + u64::from(count) * STRIDE;
    if last_scaled_index > u64::from(u32::MAX) || end > allocation.end {
        return Err("packed-grid pointwise index exceeds its verified backing".into());
    }
    Ok(start..end)
}

pub fn validate(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Views, String> {
    let [lo, hi, dst, lhs, rhs, count] = request.user_data;
    if shader.len() != SHADER_BYTES
        || !(1..=MAX_ACTIVE_RECORDS).contains(&count)
        || request.groups != [count.div_ceil(64), 1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0081, 0x8c, 0]
    {
        return Err("packed-grid pointwise launch differs from verified wave64".into());
    }
    let digest: [u8; 32] = Sha256::digest(shader).into();
    if !matches!(digest, MULTIPLY_SHA | ADD_SHA) {
        return Err("packed-grid pointwise requires the exact multiply or add program".into());
    }
    let root = range(u64::from(lo) | u64::from(hi) << 32, SRT_BYTES as u64)?;
    exact(srt, &root)?;
    let left = descriptor(srt.bytes);
    let right = descriptor(&srt.bytes[0x10..]);
    let output = descriptor(&srt.bytes[0x20..]);
    if left != output || left[2] != ARENA_RECORDS || dst != lhs {
        return Err("packed-grid pointwise needs the observed in-place output".into());
    }
    let left_allocation = buffer(left)?;
    let right_allocation = buffer(right)?;
    let separate_asset =
        matches!(right[2], 0xe358 | 0xe360) && !overlap(&left_allocation, &right_allocation);
    let measured_operand = separate_asset || digest == ADD_SHA && left == right;
    if overlap(&root, &left_allocation) || overlap(&root, &right_allocation) || !measured_operand {
        return Err(
            "packed-grid pointwise bindings differ from the verified arena and operand".into(),
        );
    }
    let left = records(&left_allocation, lhs, count)?;
    let right = records(&right_allocation, rhs, count)?;
    if overlap(&left, &right) {
        return Err("packed-grid pointwise output overlaps its other source".into());
    }
    Ok(Views {
        inputs: vec![left.clone(), right],
        output: left,
    })
}

/// Execute against the exact ordered snapshots and return the in-place result.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let views = validate(request, shader, srt)?;
    let [left, right] = inputs else {
        return Err(
            "packed-grid pointwise requires the in-place preimage and the other operand".into(),
        );
    };
    exact(*left, &views.inputs[0])?;
    exact(*right, &views.inputs[1])?;
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    if !lowered.code.starts_with(&words) || lowered.vgprs > 8 {
        return Err("packed-grid pointwise lowering differs from the verified program".into());
    }

    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    range(code.va, code.size)?;
    if !code.va.is_multiple_of(256) {
        return Err("native packed-grid pointwise program is not aligned".into());
    }
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let bytes = left.bytes.len();
    let mut output = stage(device, bytes, Some(left.bytes))?;
    let mut operand = stage(device, bytes, Some(right.bytes))?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    range(root.va, SRT_BYTES as u64)?;
    let table = root.try_bytes()?;
    let count = request.user_data[5];
    bind_buffer(table, 0, &output, u64::from(count));
    bind_buffer(table, 0x10, &operand, u64::from(count));
    bind_buffer(table, 0x20, &output, u64::from(count));
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32, 0, 0, 0, count],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let bos = [&ib, &code, &root, &output, &operand];
    let completion =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bos, Duration::from_secs(2));
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native packed-grid pointwise did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    if readback(&mut operand, bytes)? != right.bytes {
        return Err("native packed-grid pointwise changed its read-only operand".into());
    }
    Ok(readback(&mut output, bytes)?.to_vec())
}
