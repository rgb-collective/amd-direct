//! Native scalar-sourced R32_UINT fill for the captured 6561 dispatch.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::{Output, Request};
use crate::guest_resources::{Access, GuestSpan};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_BYTES: usize = 12 * size_of::<u32>();
pub const SOURCE_BYTES: usize = size_of::<u32>();

const SHA256: [u8; 32] = [
    0xe1, 0xdb, 0x2f, 0x9e, 0xd1, 0xa8, 0x0c, 0x78, 0x44, 0x35, 0x1d, 0x1a, 0x5d, 0x3e, 0x5e, 0x18,
    0x53, 0x0d, 0xe2, 0x1f, 0x15, 0x37, 0x46, 0x28, 0x33, 0x83, 0xe3, 0xb8, 0x06, 0xb8, 0xa4, 0x07,
];
const GROUPS: [u32; 3] = [16, 1, 1];
const THREADS: [u32; 3] = [64, 1, 1];
const RECORDS: u32 = GROUPS[0] * THREADS[0];
const OUTPUT_BYTES: usize = RECORDS as usize * size_of::<u32>();
const GUARD_BYTES: usize = 4096;
const SOURCE_STRIDE: u64 = 16;
const VA_LIMIT: u64 = 1 << 48;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub source: Range<u64>,
    pub destination: Range<u64>,
}

fn checked_range(base: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    if base == 0 || !base.is_multiple_of(alignment) || base >= VA_LIMIT || size > VA_LIMIT - base {
        return Err("buffer fill exceeds the aligned 48-bit address range".into());
    }
    Ok(base..base + size)
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi & 0xffff) << 32
}

pub fn validate(request: &Request, shader: &[u8]) -> Result<Views, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("buffer fill shader differs from the audited capture".into());
    }
    if request.dimensions != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0040, 0x90, 0]
    {
        return Err("buffer fill launch differs from the audited capture".into());
    }
    let [
        dst_lo,
        dst_hi,
        dst_count,
        dst_flags,
        src_lo,
        src_hi,
        src_count,
        src_flags,
    ] = request.user_data;
    if [dst_hi >> 16, dst_count, dst_flags] != [4, RECORDS, 0x0001_4204]
        || [src_hi >> 16, src_count, src_flags] != [SOURCE_STRIDE as u32, 1, 0x0004_dfac]
    {
        return Err("buffer fill V# stride, capacity or format differs from the capture".into());
    }
    let destination = checked_range(address(dst_lo, dst_hi), OUTPUT_BYTES as u64, 4)?;
    let source = checked_range(address(src_lo, src_hi), SOURCE_STRIDE, SOURCE_STRIDE)?;
    if source.start < destination.end && destination.start < source.end {
        return Err("buffer fill destination aliases the source V#".into());
    }
    // The scalar buffer load addresses only the first DWORD of the checked record.
    Ok(Views {
        source: source.start..source.start + SOURCE_BYTES as u64,
        destination,
    })
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    source: GuestSpan<'_>,
) -> Result<Output, String> {
    let views = validate(request, shader)?;
    if source.access != Access::ReadOnly
        || source.guest_va != views.source.start
        || source.bytes.len() != SOURCE_BYTES
    {
        return Err("buffer fill needs the exact ordered source DWORD".into());
    }
    let lowered = guest_buffer_dispatch::lower_exact(shader, 2)?;
    let value = u32::from_le_bytes(source.bytes.try_into().unwrap());
    let guard = !value;
    let mut source_record = [guard; SOURCE_STRIDE as usize / size_of::<u32>()];
    source_record[0] = value;
    let mut input = device.alloc(SOURCE_STRIDE, DOMAIN_GTT)?;
    input.try_dwords()?[..source_record.len()].copy_from_slice(&source_record);
    let mut output = device.alloc((2 * GUARD_BYTES + OUTPUT_BYTES) as u64, DOMAIN_GTT)?;
    output.try_dwords()?.fill(guard);

    checked_range(input.va, input.size, SOURCE_STRIDE)?;
    checked_range(output.va, output.size, 4)?;
    let output_va = output.va + GUARD_BYTES as u64;
    let mut bound = *request;
    bound.user_data[0] = output_va as u32;
    bound.user_data[1] = (bound.user_data[1] & !0xffff) | (output_va >> 32) as u32;
    bound.user_data[4] = input.va as u32;
    bound.user_data[5] = (bound.user_data[5] & !0xffff) | (input.va >> 32) as u32;
    // 64 * group_x + lane_x enumerates each destination record once.
    // The scalar load is restricted to the first DWORD of its input record.
    unsafe {
        guest_buffer_dispatch::submit_inline(
            device,
            &bound,
            GROUPS[0],
            &lowered,
            &[&input, &output],
        )?;
    }
    let start = GUARD_BYTES / size_of::<u32>();
    let end = start + RECORDS as usize;
    let words = output.try_dwords()?;
    if words[..start]
        .iter()
        .chain(&words[end..])
        .any(|&word| word != guard)
        || words[start..end].iter().any(|&word| word != value)
        || input.try_dwords()?[..source_record.len()] != source_record
    {
        return Err("native buffer fill changed a guard, source or unexpected output word".into());
    }
    Ok(Output {
        guest_va: views.destination.start,
        guest_bytes: output.try_bytes()?[GUARD_BYTES..GUARD_BYTES + OUTPUT_BYTES].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: Request = Request {
        dimensions: GROUPS,
        threads: THREADS,
        initiator: 0x41,
        rsrc1: 0x402c_0040,
        rsrc2: 0x90,
        rsrc3: 0,
        user_data: [
            0x73cb_0000,
            0x0004_0030,
            0x400,
            0x0001_4204,
            0x6fb4_fff0,
            0x0010_0030,
            1,
            0x0004_dfac,
        ],
    };

    fn shader() -> Vec<u8> {
        [
            0xd746_0000,
            0x0401_0c08,
            0xf420_1a82,
            0xfa00_0000,
            0xbf8c_c07f,
            0x7e02_026a,
            0xe010_2000,
            0x8000_0100,
            0xbf81_0000,
            0,
            0,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    #[test]
    fn validates_original_inline_windows_and_native_code() {
        let shader = shader();
        let views = validate(&REQUEST, &shader).unwrap();
        assert_eq!(views.source, 0x306fb4fff0..0x306fb4fff4);
        assert_eq!(views.destination, 0x3073cb0000..0x3073cb1000);
        assert_eq!(
            guest_buffer_dispatch::lower_exact(&shader, 2)
                .unwrap()
                .code
                .len(),
            28
        );
    }

    #[test]
    fn rejects_invalid_layout_launch_and_shader_bytes() {
        let mut shader = shader();
        for (slot, value) in [
            (2, 0x3ff),
            (3, 0x14004),
            (4, 0x73cb_0000),
            (6, 0),
            (7, 0x4bfac),
        ] {
            let mut request = REQUEST;
            request.user_data[slot] = value;
            assert!(validate(&request, &shader).is_err());
        }
        let mut request = REQUEST;
        request.dimensions[0] += 1;
        assert!(validate(&request, &shader).is_err());
        shader[28] ^= 1;
        assert!(validate(&REQUEST, &shader).is_err());
    }
}
