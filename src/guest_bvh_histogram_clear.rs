//! Original CS4E11 zero fill for the BVH sort histogram.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::Output;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_BYTES: usize = 192;
const SOURCE_SHA256: [u8; 32] = [
    0x47, 0x42, 0x84, 0x1c, 0x7f, 0xa2, 0x90, 0x4d, 0xe7, 0xa1, 0xb1, 0x34, 0x5f, 0xe1, 0x81, 0x81,
    0x8b, 0xf0, 0xa6, 0x4e, 0x64, 0x35, 0x4a, 0xad, 0x6e, 0x86, 0xce, 0x80, 0x9d, 0x2b, 0xd7, 0x1c,
];
const NATIVE_SHA256: [u8; 32] = [
    0x45, 0x03, 0x7d, 0x6d, 0xc5, 0x7c, 0xcc, 0x33, 0x8f, 0xb9, 0x27, 0xe1, 0xc7, 0xc3, 0xc2, 0x70,
    0xa7, 0xab, 0x34, 0xa1, 0x9b, 0xe4, 0x80, 0xee, 0x20, 0xbb, 0x04, 0xaa, 0xf5, 0xb6, 0xb7, 0x7a,
];
const RECORDS: u32 = 2048;
const THREADS: [u32; 3] = [64, 1, 1];
const RSRC: [u32; 3] = [0x402c_0041, 0x92, 0];
const OUTPUT_BYTES: usize = RECORDS as usize * size_of::<u32>();
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u32 = 0x7983_b51a;

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Raw PM4 invocation dimensions because the guest initiator is 0x61.
    pub dimensions: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 9],
}

fn validate_state(request: &Request) -> Result<Range<u64>, String> {
    if request.dimensions != [RECORDS, 1, 1]
        || request.threads != THREADS
        || request.initiator != 0x61
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("unsupported BVH histogram clear launch".into());
    }
    let [low, high, count, flags, ..] = request.user_data;
    if [high >> 16, count, flags] != [4, RECORDS, 0x5204]
        || request.user_data[4..] != [0, 0, 0, 0, 1]
    {
        return Err("BVH histogram clear V# or fill controls differ from capture".into());
    }
    let base = u64::from(low) | u64::from(high & 0xffff) << 32;
    let end = base + OUTPUT_BYTES as u64;
    if base == 0 || !base.is_multiple_of(size_of::<u32>() as u64) || end > VA_LIMIT {
        return Err("invalid BVH histogram clear destination".into());
    }
    Ok(base..end)
}

/// Checks the original shader and inline descriptor before returning the written range.
pub fn validate(request: &Request, shader: &[u8]) -> Result<Range<u64>, String> {
    let range = validate_state(request)?;
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SOURCE_SHA256 {
        return Err("BVH histogram clear shader differs from capture".into());
    }
    Ok(range)
}

/// Runs the authenticated shader with its inline V# relocated into a private output BO.
/// The caller publishes the returned bytes to the validated guest range.
pub fn execute(device: &Device, request: &Request, shader: &[u8]) -> Result<Output, String> {
    let range = validate(request, shader)?;
    let lowered = guest_buffer_dispatch::lower_exact(shader, 7)?;
    let mut hash = Sha256::new();
    for word in &lowered.code {
        hash.update(word.to_le_bytes());
    }
    if lowered.code.len() != 64 || hash.finalize().as_slice() != NATIVE_SHA256 {
        return Err("BVH histogram clear native shader differs from verified code".into());
    }

    let mut output = device.alloc((OUTPUT_BYTES + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    if output.va >= VA_LIMIT || output.size > VA_LIMIT - output.va {
        return Err("BVH histogram clear native destination exceeds its V# address range".into());
    }
    output.try_dwords()?.fill(GUARD);
    let native_base = output.va + GUARD_BYTES as u64;
    let mut user_data = request.user_data;
    user_data[0] = native_base as u32;
    user_data[1] = (user_data[1] & !0xffff) | (native_base >> 32) as u32;

    // Each of the 2048 lanes selects s4 from the one-word zero pattern and
    // writes one DWORD to its own index. The shader has no input memory access.
    unsafe {
        guest_buffer_dispatch::submit_inline_words(
            device,
            RECORDS / THREADS[0],
            THREADS,
            RSRC,
            &user_data,
            &lowered,
            &[&output],
        )?;
    }
    let start = GUARD_BYTES / size_of::<u32>();
    let end = start + RECORDS as usize;
    let actual = output.try_dwords()?;
    if actual[..start]
        .iter()
        .chain(&actual[end..])
        .any(|&word| word != GUARD)
        || actual[start..end].iter().any(|&word| word != 0)
    {
        return Err("BVH histogram clear changed a guard or left a nonzero record".into());
    }
    Ok(Output {
        guest_va: range.start,
        guest_bytes: output.try_bytes()?[GUARD_BYTES..GUARD_BYTES + OUTPUT_BYTES].to_vec(),
    })
}
