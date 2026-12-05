//! Shared GFX1036 submission for verified compute shaders with one inline writable V#.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_dcc::Request;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(2);
const VA_LIMIT: u64 = 1 << 48;

pub(crate) fn lower_exact(bytes: &[u8], vgprs: u32) -> Result<rdna2::Lowered, String> {
    if !bytes.len().is_multiple_of(size_of::<u32>()) {
        return Err("guest buffer dispatch code is not a whole number of dwords".into());
    }
    let words: Vec<_> = bytes
        .chunks_exact(size_of::<u32>())
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    if !lowered.code.starts_with(&words) || lowered.vgprs != vgprs {
        return Err("guest buffer dispatch lowering differs from the audited program".into());
    }
    Ok(lowered)
}

/// Submits a validated program that uses one writable inline V#.
///
/// # Safety
/// The caller must prove that the dispatch accesses only its relocated output V#
/// and that every record accessed fits in the output BO.
pub(crate) unsafe fn submit(
    device: &Device,
    request: &Request,
    groups_x: u32,
    lowered: &rdna2::Lowered,
    output: &Buffer<'_>,
    output_offset: usize,
) -> Result<(), String> {
    if output.va >= VA_LIMIT
        || output.size > VA_LIMIT - output.va
        || output_offset as u64 >= output.size
    {
        return Err("guest buffer dispatch exceeds its 48-bit destination descriptor".into());
    }
    let native_destination = output.va + output_offset as u64;
    let mut bound = *request;
    bound.user_data[0] = native_destination as u32;
    bound.user_data[1] = (bound.user_data[1] & !0xffff) | (native_destination >> 32) as u32;
    unsafe { submit_inline(device, &bound, groups_x, lowered, &[output]) }
}

/// Submits a checked shader with already relocated inline descriptors.
///
/// # Safety
/// All shader accesses must fit their relocated descriptors and backing buffers.
/// `buffers` must include every allocation referenced by the shader.
pub(crate) unsafe fn submit_inline(
    device: &Device,
    request: &Request,
    groups_x: u32,
    lowered: &rdna2::Lowered,
    buffers: &[&Buffer<'_>],
) -> Result<(), String> {
    let count = (request.rsrc2 >> 1 & 31) as usize;
    let user_data = request
        .user_data
        .get(..count)
        .ok_or("guest buffer dispatch has an unsupported user SGPR count")?;
    unsafe {
        submit_inline_words(
            device,
            groups_x,
            request.threads,
            [request.rsrc1, request.rsrc2, request.rsrc3],
            user_data,
            lowered,
            buffers,
        )
    }
}

/// Submits a validated inline-buffer shader with its whole user SGPR sequence.
///
/// # Safety
/// All shader accesses must fit the relocated descriptors and the backing
/// allocations in `buffers`.
pub(crate) unsafe fn submit_inline_words(
    device: &Device,
    groups_x: u32,
    threads: [u32; 3],
    [rsrc1, rsrc2, rsrc3]: [u32; 3],
    user_data: &[u32],
    lowered: &rdna2::Lowered,
    buffers: &[&Buffer<'_>],
) -> Result<(), String> {
    if user_data.len() != (rsrc2 >> 1 & 31) as usize {
        return Err("guest buffer dispatch user SGPR count differs from RSRC2".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?
        .get_mut(..lowered.code.len())
        .ok_or("guest buffer dispatch code exceeds the native BO")?
        .copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2,
        rsrc3,
        threads,
        groups: [groups_x, 1, 1],
        user_data: user_data.to_vec(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut resources = vec![&ib, &code];
    resources.extend_from_slice(buffers);
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "guest buffer dispatch did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok(())
}
