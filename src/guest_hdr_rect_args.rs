//! B226 initializes the rectangular HDR pass's indirect draw records.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::{Output, Request};
use crate::guest_resources::{Access, GuestSpan};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_BYTES: usize = 28 * 4;
pub const CHILD_OFFSET: u64 = 0x1288;
pub const SCALARS_OFFSET: u64 = 8;
pub const GROUPS: [u32; 3] = [4, 1, 1];
pub const THREADS: [u32; 3] = [32, 1, 1];
pub const RSRC: [u32; 3] = [0x402c_0041, 0x88, 0];
const CODE_HASH: [u8; 32] = [
    0x44, 0x09, 0x81, 0x6f, 0xe5, 0x3a, 0xdc, 0x9f, 0x29, 0xab, 0x4b, 0x9a, 0x9b, 0x73, 0x78, 0x22,
    0x1c, 0x75, 0x77, 0x53, 0xc6, 0xd4, 0x6f, 0xc0, 0x20, 0x34, 0x39, 0x28, 0x78, 0x46, 0xd6, 0xac,
];
const RECORDS: usize = 120;
const RECORD_BYTES: usize = 16;
const OUTPUT_BYTES: usize = RECORDS * RECORD_BYTES;
const GUARD_BYTES: usize = 4096;
const GUARD: u32 = 0x92ea_b226;
const LIMIT: u64 = 1 << 48;
const DESCRIPTOR_CONTROL: u32 = 0x0001_0000;
const DESCRIPTOR_FORMAT: u32 = 0x3000_5004;

#[derive(Clone, Copy)]
pub struct Bindings<'a> {
    pub child_pointer: GuestSpan<'a>,
    pub child_scalars: GuestSpan<'a>,
    pub destination_view: GuestSpan<'a>,
}

struct Plan {
    destination: Range<u64>,
    scalars: [u32; 4],
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|index| {
        u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
    })
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    if base == 0 || base >= LIMIT || !base.is_multiple_of(alignment) || size > LIMIT - base {
        return Err("HDR rectangle argument initialization has an invalid address range".into());
    }
    Ok(base..base + size)
}

fn check_span(
    span: GuestSpan<'_>,
    base: u64,
    offset: u64,
    bytes: u64,
    alignment: u64,
) -> Result<Range<u64>, String> {
    let range = checked_range(base, offset + bytes, alignment)?;
    let va = range.start + offset;
    if span.access != Access::ReadOnly || span.guest_va != va || span.bytes.len() != bytes as usize
    {
        return Err(
            "HDR rectangle argument initialization needs its exact scalar and V# snapshots".into(),
        );
    }
    Ok(va..range.end)
}

fn plan(request: &Request, shader: &[u8], bindings: Bindings<'_>) -> Result<Plan, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != CODE_HASH {
        return Err("HDR rectangle argument initializer must be the original B226 program".into());
    }
    if request.dimensions != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("B226 launch differs from the checked wave64 dispatch".into());
    }
    let [global_lo, global_hi, local_lo, local_hi, ..] = request.user_data;
    let child_pointer = check_span(
        bindings.child_pointer,
        address(global_lo, global_hi),
        CHILD_OFFSET,
        8,
        8,
    )?;
    let [child_lo, child_hi] = words(bindings.child_pointer.bytes);
    let child_scalars = check_span(
        bindings.child_scalars,
        address(child_lo, child_hi),
        SCALARS_OFFSET,
        16,
        8,
    )?;
    let destination_view = check_span(
        bindings.destination_view,
        address(local_lo, local_hi),
        0,
        16,
        16,
    )?;
    let [lo, hi, bytes, format] = words(bindings.destination_view.bytes);
    if hi & !0xffff != DESCRIPTOR_CONTROL
        || bytes != OUTPUT_BYTES as u32
        || format != DESCRIPTOR_FORMAT
    {
        return Err("B226 requires the checked raw 120-record destination V#".into());
    }
    let destination = checked_range(address(lo, hi & 0xffff), u64::from(bytes), 16)?;
    if [child_pointer, child_scalars, destination_view]
        .iter()
        .any(|input| input.start < destination.end && destination.start < input.end)
    {
        return Err("B226 destination overlaps an input window".into());
    }
    Ok(Plan {
        destination,
        scalars: words(bindings.child_scalars.bytes),
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    bindings: Bindings<'_>,
) -> Result<Range<u64>, String> {
    Ok(plan(request, shader, bindings)?.destination)
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    bindings: Bindings<'_>,
) -> Result<Output, String> {
    let plan = plan(request, shader, bindings)?;
    let code = guest_buffer_dispatch::lower_exact(shader, 5)?;
    let mut output = device.alloc((2 * GUARD_BYTES + OUTPUT_BYTES) as u64, DOMAIN_GTT)?;
    output.try_dwords()?.fill(GUARD);
    checked_range(output.va, output.size, 16)?;
    let destination = output.va + GUARD_BYTES as u64;

    // Keep both original SGPR pointer chains and the exact descriptor controls.
    const CHILD: usize = 0x12a0;
    const LOCAL: usize = 0x12c0;
    let mut tables = device.alloc(8192, DOMAIN_GTT)?;
    checked_range(tables.va, tables.size, 16)?;
    let child_va = tables.va + CHILD as u64;
    let local_va = tables.va + LOCAL as u64;
    let mut snapshots = [0u32; LOCAL / 4 + 4];
    let pointer = CHILD_OFFSET as usize / 4;
    let scalar = (CHILD + SCALARS_OFFSET as usize) / 4;
    snapshots[pointer..pointer + 2].copy_from_slice(&[child_va as u32, (child_va >> 32) as u32]);
    snapshots[scalar..scalar + 4].copy_from_slice(&plan.scalars);
    snapshots[LOCAL / 4..].copy_from_slice(&[
        destination as u32,
        (destination >> 32) as u32 | DESCRIPTOR_CONTROL,
        OUTPUT_BYTES as u32,
        DESCRIPTOR_FORMAT,
    ]);
    tables.try_dwords()?[..snapshots.len()].copy_from_slice(&snapshots);
    let mut bound = *request;
    bound.user_data[..4].copy_from_slice(&[
        tables.va as u32,
        (tables.va >> 32) as u32,
        local_va as u32,
        (local_va >> 32) as u32,
    ]);

    // The original shader bounds the linear lane index to <120. Each live lane
    // stores four dwords at index*16, through this sole rebound buffer descriptor.
    unsafe {
        guest_buffer_dispatch::submit_inline(
            device,
            &bound,
            GROUPS[0],
            &code,
            &[&tables, &output],
        )?;
    }

    let [scale, _, columns, rows] = plan.scalars;
    let vertex_count = columns.wrapping_mul(rows).wrapping_mul(scale);
    let start = GUARD_BYTES / 4;
    let end = start + OUTPUT_BYTES / 4;
    let words = output.try_dwords()?;
    let expected = [vertex_count, 0, 0, 0];
    if words[..start]
        .iter()
        .chain(&words[end..])
        .any(|&word| word != GUARD)
        || words[start..end]
            .chunks_exact(4)
            .any(|record| record != expected)
        || tables.try_dwords()?[..snapshots.len()] != snapshots
    {
        return Err("B226 native argument records, guards or scalar bindings differ".into());
    }
    Ok(Output {
        guest_va: plan.destination.start,
        guest_bytes: output.try_bytes()?[GUARD_BYTES..GUARD_BYTES + OUTPUT_BYTES].to_vec(),
    })
}
