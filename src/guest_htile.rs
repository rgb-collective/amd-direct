//! Native execution for the captured wave64 HTILE read/modify/write dispatch.
//!
//! The inline buffer descriptor describes all of the shader's memory accesses. The
//! shader replaces each dword with a zero low nibble with zero and preserves the
//! other dwords. Initial metadata is supplied by the caller after prior producers
//! have completed. Writeback to the guest range belongs to the caller.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
pub use crate::guest_dcc::{Output, Request};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const DIMENSIONS: [u32; 3] = [0x4000, 1, 1];
const DEPTH_RECTANGLE_DIMENSIONS: [u32; 3] = [0x4800, 1, 1];
const MIP1_DIMENSIONS: [u32; 3] = [0x1000, 1, 1];
const SMALL_DIMENSIONS: [u32; 3] = [0x800, 1, 1];
pub const THREADS: [u32; 3] = [32, 1, 1];
pub const INITIATOR: u32 = 0x61;
pub const RSRC1: u32 = 0x402c_0042;
pub const RSRC2: u32 = 0x8a;
pub const RSRC3: u32 = 0;
pub const SHADER_BYTES: usize = 192;
pub const OUTPUT_BYTES: usize = DIMENSIONS[0] as usize * RECORD_BYTES as usize;

const SHADER_SHA256: [u8; 32] = [
    0x95, 0x3a, 0xe2, 0x38, 0xe7, 0xf7, 0x88, 0x61, 0x4b, 0xa8, 0x23, 0x0e, 0xd6, 0xab, 0x82, 0x76,
    0x25, 0xde, 0xc3, 0x93, 0xac, 0xb4, 0xa0, 0x74, 0x14, 0x65, 0x26, 0x57, 0xe5, 0x7c, 0xf4, 0x27,
];
const RECORD_BYTES: u32 = 16;
const VSHARP_WORD3: u32 = 0x5204;
const STRIDE_FIELD: u32 = RECORD_BYTES << 16;
const ADDRESS_HI_MASK: u32 = 0xffff;
const VA_LIMIT: u64 = 1 << 48;
const GUARD: u32 = 0x7983_b51a;
const GUARD_BYTES: usize = RECORD_BYTES as usize;
const GUARD_DWORDS: usize = GUARD_BYTES / size_of::<u32>();

fn validate_state(request: &Request) -> Result<Range<u64>, String> {
    if ![
        DIMENSIONS,
        DEPTH_RECTANGLE_DIMENSIONS,
        MIP1_DIMENSIONS,
        SMALL_DIMENSIONS,
    ]
    .contains(&request.dimensions)
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported HTILE update dimensions, initiator, or resource registers".into());
    }
    let [lo, hi, count, descriptor, replacement, ..] = request.user_data;
    if hi & !ADDRESS_HI_MASK != STRIDE_FIELD
        || count != request.dimensions[0]
        || descriptor != VSHARP_WORD3
        || replacement != 0
    {
        return Err("unsupported HTILE update buffer descriptor or replacement word".into());
    }
    let va = u64::from(lo) | u64::from(hi & ADDRESS_HI_MASK) << 32;
    let end = va + u64::from(count) * u64::from(RECORD_BYTES);
    if va == 0 || !va.is_multiple_of(u64::from(RECORD_BYTES)) || end > VA_LIMIT {
        return Err("invalid HTILE update destination range".into());
    }
    Ok(va..end)
}

/// Checks the exact shader and its decoded guest launch. The caller must validate both
/// read and write access for the returned guest range and snapshot it in queue order.
pub fn validate(request: &Request, shader_code: &[u8]) -> Result<Range<u64>, String> {
    let destination = validate_state(request)?;
    if shader_code.len() != SHADER_BYTES || Sha256::digest(shader_code).as_slice() != SHADER_SHA256
    {
        return Err("HTILE update shader differs from the audited capture".into());
    }
    Ok(destination)
}

fn verify_output(words: &[u32], initial: &[u8]) -> Result<(), String> {
    let (prefix, remaining) = words.split_at(GUARD_DWORDS);
    let (body, tail) = remaining.split_at(initial.len() / size_of::<u32>());
    if prefix.iter().chain(tail).any(|&word| word != GUARD) {
        return Err("HTILE update modified bytes outside its destination".into());
    }
    for (index, (&actual, old)) in body.iter().zip(initial.chunks_exact(4)).enumerate() {
        let old = u32::from_le_bytes(old.try_into().unwrap());
        let expected = if old & 0xf == 0 { 0 } else { old };
        if actual != expected {
            return Err(format!(
                "HTILE update word {index} is {actual:#x}, expected {expected:#x}"
            ));
        }
    }
    Ok(())
}

/// Runs the verified read/modify/write shader on Raphael and checks the entire result and
/// both guard regions before returning the bytes to commit. The initial bytes must describe
/// this dispatch's current guest metadata after earlier queue effects.
pub fn execute(
    device: &Device,
    request: &Request,
    shader_code: &[u8],
    initial: &[u8],
) -> Result<Output, String> {
    let destination = validate(request, shader_code)?;
    let output_bytes = (destination.end - destination.start) as usize;
    if initial.len() != output_bytes {
        return Err(format!(
            "HTILE update requires {output_bytes} initial bytes"
        ));
    }
    let lowered = guest_buffer_dispatch::lower_exact(shader_code, 9)?;
    let mut output = device.alloc((output_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let output_range = GUARD_BYTES..GUARD_BYTES + output_bytes;
    output.try_dwords()?.fill(GUARD);
    output.try_bytes()?[output_range.clone()].copy_from_slice(initial);
    // The exact program indexes one 16-byte record per lane. The validated
    // invocation count is exactly the record count covered by the private BO.
    unsafe {
        guest_buffer_dispatch::submit(
            device,
            request,
            request.dimensions[0] / THREADS[0],
            &lowered,
            &output,
            GUARD_BYTES,
        )?;
    }
    verify_output(output.try_dwords()?, initial)?;
    Ok(Output {
        guest_va: destination.start,
        guest_bytes: output.try_bytes()?[output_range].to_vec(),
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
        user_data: [0xc41a_0000, 0x0010_00fb, 0x4000, 0x5204, 0, 0, 0, 0],
    };
    const MIP1_REQUEST: Request = Request {
        dimensions: MIP1_DIMENSIONS,
        user_data: [0xc254_0000, 0x0010_00fb, 0x1000, 0x5204, 0, 0, 0, 0],
        ..REQUEST
    };
    const DEPTH_RECTANGLE_REQUEST: Request = Request {
        dimensions: DEPTH_RECTANGLE_DIMENSIONS,
        user_data: [
            0x6022_0000,
            0x0010_0010,
            0x4800,
            0x5204,
            0,
            0x3b00_0000,
            0x39cc_cccd,
            0x3a36_0b61,
        ],
        ..REQUEST
    };

    #[test]
    fn exact_descriptor_resolves_bounded_update() {
        assert_eq!(
            validate_state(&REQUEST).unwrap(),
            0xfbc4_1a00_00..0xfbc4_1e00_00
        );
        assert_eq!(RSRC2, crate::pm4::rsrc2(5, [true, false, false], 0));
        assert_eq!(DIMENSIONS[0] / THREADS[0], 512);
        for (index, value) in [
            (0, 4),
            (1, 1 << 20),
            (1, 1 << 31),
            (2, 1),
            (3, 1 << 12),
            (4, 1),
        ] {
            let mut bad = REQUEST;
            bad.user_data[index] ^= value;
            assert!(validate_state(&bad).is_err());
        }
        let mut wrong_launch = REQUEST;
        wrong_launch.initiator ^= 0x20;
        assert!(validate_state(&wrong_launch).is_err());
    }

    #[test]
    fn captured_small_stencil_uses_a_32_kib_update() {
        let mut request = Request {
            dimensions: SMALL_DIMENSIONS,
            user_data: [0xc83d_0000, 0x0010_00fb, 0x800, 0x5204, 0, 0, 0, 0],
            ..REQUEST
        };
        assert_eq!(
            validate_state(&request).unwrap(),
            0xfbc8_3d00_00..0xfbc8_3d80_00
        );
        request.user_data[2] = DIMENSIONS[0];
        assert!(validate_state(&request).is_err());
    }

    #[test]
    fn captured_mip_one_stencil_uses_a_64_kib_update() {
        assert_eq!(
            validate_state(&MIP1_REQUEST).unwrap(),
            0xfbc2_5400_00..0xfbc2_5500_00
        );
        assert_eq!(MIP1_REQUEST.dimensions[0] / THREADS[0], 128);
        let mut bad = MIP1_REQUEST;
        bad.user_data[2] ^= 1;
        assert!(validate_state(&bad).is_err());
    }

    #[test]
    fn depth_rectangle_htile_uses_the_complete_288_kib_update() {
        assert_eq!(
            validate_state(&DEPTH_RECTANGLE_REQUEST).unwrap(),
            0x10_6022_0000..0x10_6026_8000
        );
        assert_eq!(DEPTH_RECTANGLE_REQUEST.dimensions[0] / THREADS[0], 576);
        let mut bad = DEPTH_RECTANGLE_REQUEST;
        bad.user_data[4] = 1;
        assert!(validate_state(&bad).is_err());
        bad = DEPTH_RECTANGLE_REQUEST;
        bad.user_data[2] -= 1;
        assert!(validate_state(&bad).is_err());
        bad.dimensions[0] -= 1;
        assert!(validate_state(&bad).is_err());
    }

    #[test]
    fn output_validation_checks_replacements_preservation_and_guards() {
        let mut emitted = vec![GUARD; OUTPUT_BYTES / 4 + 2 * GUARD_DWORDS];
        let mut initial = vec![0; OUTPUT_BYTES];
        initial[..4].copy_from_slice(&0x1230u32.to_le_bytes());
        initial[4..8].copy_from_slice(&0x1231u32.to_le_bytes());
        emitted[GUARD_DWORDS..GUARD_DWORDS + OUTPUT_BYTES / 4].fill(0);
        emitted[GUARD_DWORDS + 1] = 0x1231;
        verify_output(&emitted, &initial).unwrap();
        emitted[GUARD_DWORDS + 1] = 0;
        assert!(verify_output(&emitted, &initial).is_err());
        emitted[GUARD_DWORDS + 1] = 0x1231;
        emitted[0] = 0;
        assert!(verify_output(&emitted, &initial).is_err());
        emitted[0] = GUARD;
        *emitted.last_mut().unwrap() = 0;
        assert!(verify_output(&emitted, &initial).is_err());
    }

    #[test]
    #[ignore = "requires an existing private 9ccc0a7ae8209510 shader capture"]
    fn audited_capture_lowers_without_changes() {
        let path = std::env::var_os("AMD_DIRECT_HTILE_SHADER").expect("AMD_DIRECT_HTILE_SHADER");
        let mut bytes = std::fs::read(path).unwrap();
        validate(&REQUEST, &bytes).unwrap();
        validate(&MIP1_REQUEST, &bytes).unwrap();
        validate(&DEPTH_RECTANGLE_REQUEST, &bytes).unwrap();
        assert_eq!(
            guest_buffer_dispatch::lower_exact(&bytes, 9).unwrap().vgprs,
            9
        );
        bytes[0] ^= 1;
        assert!(validate(&REQUEST, &bytes).is_err());
    }
}
