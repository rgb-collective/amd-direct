//! Native DF91 depth-worklist record initialization for an exact archived launch.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::Output;
pub use crate::guest_lut::Request;
use crate::guest_resources::{Access, GuestSpan};
use crate::isa::rdna2::Lowered;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 20;
pub const SRT_BYTES: usize = 24;
pub const SCALAR_OFFSET: u64 = 0x30;
pub const SCALAR_BYTES: usize = 4;
pub const GROUPS: [u32; 3] = [1; 3];
pub const THREADS: [u32; 3] = [1024, 1, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC: [u32; 3] = [0x402c_0000, 0x84, 0];

const SHA256: [u8; 32] = [
    0xd5, 0x47, 0xef, 0x2a, 0xe7, 0x63, 0x3f, 0xa3, 0xb0, 0xbc, 0x40, 0x9a, 0x88, 0x5c, 0xdd, 0xf5,
    0x4b, 0x4a, 0x2f, 0x5f, 0xb1, 0x54, 0x67, 0x28, 0x9a, 0x02, 0x6f, 0xf0, 0x3a, 0x63, 0xb1, 0x2d,
];
const CAPACITY: u32 = 0x322;
const RECORD_BYTES: u64 = 8;
const STRIDE: u32 = 8 << 16;
const FORMAT: u32 = 0x5204;
const GUEST_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u32 = 0x7983_b51a;
const RECORD: [u32; 2] = [0, 0xf00];

struct Plan {
    code: Lowered,
    destination: Range<u64>,
    count: u32,
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn range(base: u64, bytes: u64, align: u64) -> Result<Range<u64>, String> {
    if base == 0 || !base.is_multiple_of(align) || base >= GUEST_LIMIT || bytes > GUEST_LIMIT - base
    {
        return Err("DF91 resource exceeds the aligned 48-bit address range".into());
    }
    Ok(base..base + bytes)
}

fn readonly(span: GuestSpan<'_>, va: u64, size: usize, align: u64) -> Result<Range<u64>, String> {
    if span.guest_va != va || span.bytes.len() != size || span.access != Access::ReadOnly {
        return Err("DF91 root or scalar differs from its exact read-only snapshot".into());
    }
    range(va, size as u64, align)
}

fn output_range(
    request: &Request,
    srt: GuestSpan<'_>,
    scalar: GuestSpan<'_>,
) -> Result<(Range<u64>, u32), String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("DF91 requires the verified single 1024-thread wave64 launch".into());
    }
    let [lo, hi, ..] = request.user_data;
    let root = readonly(srt, address(lo, hi), SRT_BYTES, 8)?;
    let [lo, hi, output_lo, output_hi, capacity, flags] = words(srt.bytes);
    let frame = address(lo, hi);
    range(frame, SCALAR_OFFSET + SCALAR_BYTES as u64, 4)?;
    let counter = readonly(scalar, frame + SCALAR_OFFSET, SCALAR_BYTES, 4)?;
    let [count] = words(scalar.bytes);
    if output_hi & !0xffff != STRIDE
        || capacity != CAPACITY
        || flags != FORMAT
        || !(1..=capacity).contains(&count)
    {
        return Err(
            "DF91 requires its captured stride-eight descriptor and an in-bounds count".into(),
        );
    }
    let base = address(output_lo, output_hi & 0xffff);
    let allocation = range(base, RECORD_BYTES * u64::from(capacity), RECORD_BYTES)?;
    if [root, counter]
        .iter()
        .any(|input| input.start < allocation.end && allocation.start < input.end)
    {
        return Err("DF91 destination overlaps a shader input".into());
    }
    Ok((base..base + RECORD_BYTES * u64::from(count), count))
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar: GuestSpan<'_>,
) -> Result<Plan, String> {
    if shader.len() != SHADER_DWORDS * size_of::<u32>()
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("DF91 shader differs from the audited archive".into());
    }
    let (destination, count) = output_range(request, srt, scalar)?;
    Ok(Plan {
        code: guest_buffer_dispatch::lower_exact(shader, 3)?,
        destination,
        count,
    })
}

/// Checks the two read-only snapshots and returns the exact written prefix.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar: GuestSpan<'_>,
) -> Result<Range<u64>, String> {
    Ok(plan(request, shader, srt, scalar)?.destination)
}

/// Returns only the initialized prefix after fencing and checking all native records and guards.
/// The caller owns the ordered snapshots and guest writeback.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar: GuestSpan<'_>,
) -> Result<Output, String> {
    let plan = plan(request, shader, srt, scalar)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let bytes = (plan.destination.end - plan.destination.start) as usize;
    let output_span = GUARD_BYTES..GUARD_BYTES + bytes;
    let allocation_bytes = RECORD_BYTES * u64::from(CAPACITY);
    let mut output = device.alloc(2 * GUARD_BYTES as u64 + allocation_bytes, DOMAIN_GTT)?;
    output.try_dwords()?.fill(GUARD);
    range(output.va, output.size, GUARD_BYTES as u64)?;
    let output_va = output.va + GUARD_BYTES as u64;

    let mut constants = device.alloc(4096, DOMAIN_GTT)?;
    constants.try_dwords()?[SCALAR_OFFSET as usize / 4] = plan.count;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(constants.va, constants.size, 8)?;
    range(root.va, root.size, 8)?;
    let bindings = [
        constants.va as u32,
        (constants.va >> 32) as u32,
        output_va as u32,
        (output_va >> 32) as u32 | STRIDE,
        CAPACITY,
        FORMAT,
    ];
    root.try_dwords()?[..bindings.len()].copy_from_slice(&bindings);

    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..plan.code.code.len()].copy_from_slice(&plan.code.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0] & !0x3ff | (pm4::rsrc1(plan.code.vgprs, false) & 0x3f),
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &constants, &output],
        Duration::from_secs(2),
    );
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("DF91 native compute did not complete cleanly".into());
    }
    let checked = output.try_dwords()?;
    let start = output_span.start / 4;
    let end = output_span.end / 4;
    if checked[..start]
        .iter()
        .chain(&checked[end..])
        .any(|&word| word != GUARD)
        || checked[start..end]
            .chunks_exact(2)
            .any(|record| record != RECORD)
    {
        return Err("DF91 native records or guards differ from the exact write footprint".into());
    }
    if root.try_dwords()?[..bindings.len()] != bindings
        || constants.try_dwords()?[SCALAR_OFFSET as usize / 4] != plan.count
    {
        return Err("DF91 native compute modified a read-only operand".into());
    }
    Ok(Output {
        guest_va: plan.destination.start,
        guest_bytes: output.try_bytes()?[output_span].to_vec(),
    })
}
