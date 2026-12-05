//! Native execution for the captured stride-256 buffer clear.
//!
//! The shader uses BUFFER_STORE_FORMAT_XYZW. The captured V# selects 32_UINT
//! with X as its only component, so each indexed record receives one dword.
//! Return the sparse effect after testing every native write and untouched gap.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
use crate::guest_dcc::SHADER_SHA256;
pub use crate::guest_dcc::{Request, SHADER_BYTES};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const DIMENSIONS: [u32; 3] = [1024, 1, 1];
pub const THREADS: [u32; 3] = [64, 1, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC1: u32 = 0x402c_0041;
pub const RSRC2: u32 = 0x90;
pub const RSRC3: u32 = 0;
pub const STRIDE_BYTES: u32 = 256;
pub const RECORD_COUNT: u32 = DIMENSIONS[0] * THREADS[0];
pub const OUTPUT_SPAN_BYTES: usize =
    (RECORD_COUNT as usize - 1) * STRIDE_BYTES as usize + size_of::<u32>();

const ADDRESS_HI_MASK: u32 = 0xffff;
const VA_LIMIT: u64 = 1 << 48;
const VSHARP_WORD3: u32 = 0x0001_4004; // FMT_32_UINT, X selects X, structured bounds.
const STRIDE_FIELD: u32 = STRIDE_BYTES << 16;
const STRIDE_DWORDS: usize = STRIDE_BYTES as usize / size_of::<u32>();
const GUARD_DWORDS: usize = STRIDE_DWORDS;

pub struct Output {
    pub guest_va: u64,
    pub stride_bytes: u32,
    pub count: u32,
    pub value: u32,
}

fn validate_state(request: &Request) -> Result<Range<u64>, String> {
    let [groups, height, depth] = request.dimensions;
    if !(1..=DIMENSIONS[0]).contains(&groups)
        || [height, depth] != [1, 1]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported sparse buffer clear dimensions, initiator, or registers".into());
    }
    let [lo, hi, count, descriptor, ..] = request.user_data;
    if hi & !ADDRESS_HI_MASK != STRIDE_FIELD
        || count != groups * THREADS[0]
        || descriptor != VSHARP_WORD3
    {
        return Err("unsupported sparse buffer clear stride, record count, or format".into());
    }
    let va = u64::from(lo) | u64::from(hi & ADDRESS_HI_MASK) << 32;
    let end = va + u64::from(count - 1) * u64::from(STRIDE_BYTES) + size_of::<u32>() as u64;
    if va == 0 || !va.is_multiple_of(u64::from(STRIDE_BYTES)) || end > VA_LIMIT {
        return Err("invalid sparse buffer clear destination range".into());
    }
    Ok(va..end)
}

/// Returns the enclosing guest address range, ending immediately after the final dword.
/// Callers must verify ownership and write the indexed records while preserving their gaps.
pub fn validate(request: &Request, shader_code: &[u8]) -> Result<Range<u64>, String> {
    let destination = validate_state(request)?;
    if shader_code.len() != SHADER_BYTES || Sha256::digest(shader_code).as_slice() != SHADER_SHA256
    {
        return Err("sparse buffer clear shader differs from the audited capture".into());
    }
    Ok(destination)
}

fn verify_output(words: &[u32], count: usize, value: u32) -> Result<(), String> {
    let last_write = GUARD_DWORDS + (count - 1) * STRIDE_DWORDS;
    for (index, &actual) in words.iter().enumerate() {
        let is_record =
            (GUARD_DWORDS..=last_write).contains(&index) && index.is_multiple_of(STRIDE_DWORDS);
        let expected = if is_record { value } else { !value };
        if actual != expected {
            return Err(format!(
                "sparse buffer clear dword {index} is {actual:#x}, expected {expected:#x}"
            ));
        }
    }
    Ok(())
}

/// Runs the original, verified typed store on the native compute ring. The private
/// destination keeps its original stride so verification can detect unintended writes
/// to other components as well as writes outside the first and last records.
pub fn execute(device: &Device, request: &Request, shader_code: &[u8]) -> Result<Output, String> {
    let destination = validate(request, shader_code)?;
    let lowered = guest_buffer_dispatch::lower_exact(shader_code, 5)?;
    let guard_bytes = GUARD_DWORDS * size_of::<u32>();
    let output_span = destination.end - destination.start;
    let mut output = device.alloc(output_span + (2 * guard_bytes) as u64, DOMAIN_GTT)?;
    let count = request.user_data[2];
    let value = request.user_data[4];
    output.try_dwords()?.fill(!value);
    // The exact program has one store per lane. Even a full four-dword store
    // at the last record would remain inside the allocation and fail verification.
    unsafe {
        guest_buffer_dispatch::submit(
            device,
            request,
            request.dimensions[0],
            &lowered,
            &output,
            guard_bytes,
        )?;
    }
    verify_output(output.try_dwords()?, count as usize, value)?;
    Ok(Output {
        guest_va: destination.start,
        stride_bytes: STRIDE_BYTES,
        count,
        value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: Request = Request {
        dimensions: DIMENSIONS,
        threads: THREADS,
        initiator: INITIATOR,
        rsrc1: RSRC1,
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        user_data: [
            0xcf34_0000,
            0x0100_00fb,
            0x10000,
            VSHARP_WORD3,
            0xffff_8080,
            0x0001_8000,
            9,
            9,
        ],
    };

    #[test]
    fn exact_shape_resolves_sparse_footprint() {
        assert_eq!(
            validate_state(&REQUEST).unwrap(),
            0xfbcf_3400_00..0xfbd0_33ff_04
        );
        assert_eq!(RSRC2, crate::pm4::rsrc2(8, [true, false, false], 0));
        for (index, bit) in [
            (0, 4),
            (1, 1 << 20),
            (1, 1 << 31),
            (2, 1),
            (3, 1 << 12),
            (3, 1),
        ] {
            let mut bad = REQUEST;
            bad.user_data[index] ^= bit;
            assert!(validate_state(&bad).is_err());
        }
        let mut wrong_launch = REQUEST;
        wrong_launch.dimensions[0] *= THREADS[0];
        wrong_launch.initiator |= 0x20;
        assert!(validate_state(&wrong_launch).is_err());
    }

    #[test]
    fn captured_mip_clear_uses_the_smaller_sparse_footprint() {
        for (groups, base, range) in [
            (256, 0xcef4_0000, 0xfbce_f400_00..0xfbcf_33ff_04),
            (16, 0xd561_0000, 0xfbd5_6100_00..0xfbd5_64ff_04),
            (4, 0xcedf_0000, 0xfbce_df00_00..0xfbce_dfff_04),
        ] {
            let mut request = Request {
                dimensions: [groups, 1, 1],
                ..REQUEST
            };
            request.user_data[..3].copy_from_slice(&[base, 0x0100_00fb, groups * THREADS[0]]);
            assert_eq!(validate_state(&request).unwrap(), range);
            request.dimensions = DIMENSIONS;
            assert!(validate_state(&request).is_err());
        }
    }

    #[test]
    fn verifier_detects_missing_extra_or_non_x_channel_writes() {
        let value = REQUEST.user_data[4];
        let mut output = vec![!value; 4 * STRIDE_DWORDS];
        output[STRIDE_DWORDS] = value;
        output[2 * STRIDE_DWORDS] = value;
        verify_output(&output, 2, value).unwrap();
        for offset in [0, STRIDE_DWORDS, STRIDE_DWORDS + 1, 3 * STRIDE_DWORDS] {
            output[offset] = !output[offset];
            assert!(verify_output(&output, 2, value).is_err());
            output[offset] = !output[offset];
        }
    }

    #[test]
    #[ignore = "requires an existing private 444dcb1ad39517da shader capture"]
    fn audited_capture_lowers_without_changes() {
        let path = std::env::var_os("AMD_DIRECT_SPARSE_CLEAR_SHADER")
            .expect("AMD_DIRECT_SPARSE_CLEAR_SHADER");
        let mut bytes = std::fs::read(path).unwrap();
        validate(&REQUEST, &bytes).unwrap();
        assert_eq!(
            guest_buffer_dispatch::lower_exact(&bytes, 5).unwrap().vgprs,
            5
        );
        bytes[0] ^= 1;
        assert!(validate(&REQUEST, &bytes).is_err());
    }
}
