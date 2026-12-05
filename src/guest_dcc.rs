//! Native execution for the captured wave64 DCC metadata clears.
//!
//! The audited program writes an inline four-dword pattern through one typed buffer
//! descriptor. Its destination is rebound to a private BO. The caller owns ordered
//! writeback to the validated guest range.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const DIMENSIONS: [u32; 3] = [0x2800, 1, 1];
pub const THREADS: [u32; 3] = [64, 1, 1];
pub const INITIATOR: u32 = 0x61;
pub const RSRC1: u32 = 0x402c_0041;
pub const RSRC2: u32 = 0x90;
pub const RSRC3: u32 = 0;
pub const SHADER_BYTES: usize = 48;
pub const OUTPUT_BYTES: usize = DIMENSIONS[0] as usize * STRIDE_BYTES as usize;

const MAX_INVOCATIONS: u32 = 0x40000;
const LARGE_FILL_INVOCATIONS: u32 = 0x80000;
pub(crate) const SHADER_SHA256: [u8; 32] = [
    0x0c, 0x6d, 0x20, 0xa9, 0x6c, 0x7b, 0xb1, 0x32, 0x60, 0x84, 0x15, 0xda, 0x0b, 0x02, 0x6b, 0x2d,
    0x97, 0x97, 0x95, 0x39, 0x38, 0x81, 0x16, 0xc2, 0xb2, 0x89, 0xf6, 0x2d, 0x78, 0x1c, 0xc6, 0x9d,
];
const STRIDE_BYTES: u32 = 16;
const VSHARP_FORMAT: u32 = 0x0004_bfac; // UINT 32_32_32_32, identity swizzle
const ADDRESS_HI_MASK: u32 = 0xffff;
const VA_LIMIT: u64 = 1 << 48;
const STRIDE_FIELD: u32 = STRIDE_BYTES << 16;
const GUARD: u32 = 0x7983_b51a;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Guest invocation dimensions, selected by the captured initiator.
    pub dimensions: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// The inline destination V# and the four raw fill values.
    pub user_data: [u32; 8],
}

pub struct Output {
    pub guest_va: u64,
    pub guest_bytes: Vec<u8>,
}

struct Dispatch {
    destination: Range<u64>,
    groups: [u32; 3],
}

fn validate_state(request: &Request) -> Result<Dispatch, String> {
    let [invocations, height, depth] = request.dimensions;
    let large_fill = invocations == LARGE_FILL_INVOCATIONS;
    if (!large_fill && !(THREADS[0]..=MAX_INVOCATIONS).contains(&invocations))
        || !invocations.is_multiple_of(THREADS[0])
        || [height, depth] != [1, 1]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("unsupported DCC clear dimensions, initiator, or resource registers".into());
    }
    let [lo, hi, count, format, ..] = request.user_data;
    if hi & !ADDRESS_HI_MASK != STRIDE_FIELD || count != invocations || format != VSHARP_FORMAT {
        return Err("unsupported DCC clear V# stride, record count, format, or flags".into());
    }
    let va = u64::from(lo) | u64::from(hi & ADDRESS_HI_MASK) << 32;
    let end = va + u64::from(count) * u64::from(STRIDE_BYTES);
    if va == 0
        || !va.is_multiple_of(u64::from(STRIDE_BYTES))
        || end > VA_LIMIT
        || (large_fill && (!va.is_multiple_of(0x10000) || request.user_data[4..] != [u32::MAX; 4]))
    {
        return Err("invalid DCC clear destination range".into());
    }
    Ok(Dispatch {
        destination: va..end,
        groups: [invocations / THREADS[0], 1, 1],
    })
}

fn validate_dispatch(request: &Request, shader_code: &[u8]) -> Result<Dispatch, String> {
    let dispatch = validate_state(request)?;
    if shader_code.len() != SHADER_BYTES || Sha256::digest(shader_code).as_slice() != SHADER_SHA256
    {
        return Err("DCC clear shader differs from the audited capture".into());
    }
    Ok(dispatch)
}

/// Checks the captured program, dispatch and inline buffer descriptor. Returns the entire
/// destination range so the caller can validate its guest mapping before queue execution.
pub fn validate(request: &Request, shader_code: &[u8]) -> Result<Range<u64>, String> {
    Ok(validate_dispatch(request, shader_code)?.destination)
}

fn lower(shader_code: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader_code
        .chunks_exact(size_of::<u32>())
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    // The lowerer appends s_code_end words for instruction prefetch.
    if !lowered.code.starts_with(&words) || lowered.vgprs != 5 {
        return Err("DCC clear lowering differs from the audited program".into());
    }
    Ok(lowered)
}

/// Runs the verified program on the Raphael compute ring and returns exactly its written bytes.
/// The output and command BOs remain pinned until completion even when the wait fails.
pub fn execute(device: &Device, request: &Request, shader_code: &[u8]) -> Result<Output, String> {
    let Dispatch {
        destination,
        groups,
    } = validate_dispatch(request, shader_code)?;
    let output_bytes = (destination.end - destination.start) as usize;
    let output_dwords = output_bytes / size_of::<u32>();
    let lowered = lower(shader_code)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;

    let mut output = device.alloc(output_bytes as u64 + u64::from(STRIDE_BYTES), DOMAIN_GTT)?;
    if output.va >= VA_LIMIT || output.size > VA_LIMIT - output.va {
        return Err("DCC clear native destination exceeds its 48-bit descriptor".into());
    }
    let pattern = &request.user_data[4..];
    let (body, tail) = output.try_dwords()?.split_at_mut(output_dwords);
    for (slot, value) in body.iter_mut().zip(pattern.iter().cycle()) {
        *slot = !value;
    }
    tail.fill(GUARD);

    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut user_data = request.user_data;
    user_data[0] = output.va as u32;
    user_data[1] = (output.va >> 32) as u32 & ADDRESS_HI_MASK | STRIDE_FIELD;

    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        threads: THREADS,
        groups,
        user_data: user_data.to_vec(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &[&ib, &code, &output], TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "DCC clear did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }

    let (body, tail) = output.try_dwords()?.split_at(output_dwords);
    for (index, (&actual, &expected)) in body.iter().zip(pattern.iter().cycle()).enumerate() {
        if actual != expected {
            return Err(format!(
                "DCC clear word {index} is {actual:#x}, expected {expected:#x}"
            ));
        }
    }
    if tail.iter().any(|&word| word != GUARD) {
        return Err("DCC clear modified bytes beyond the destination".into());
    }
    Ok(Output {
        guest_va: destination.start,
        guest_bytes: output.try_bytes()?[..output_bytes].to_vec(),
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
        user_data: [0x1c00_0000, 0x0010_00fb, 0x2800, 0x0004_bfac, 1, 2, 3, 4],
    };
    const SMALL_REQUEST: Request = Request {
        dimensions: [0xf00, 1, 1],
        user_data: [0xa7d8_0000, 0x0010_00fb, 0xf00, 0x0004_bfac, 0, 0, 0, 0],
        ..REQUEST
    };
    const INLINE_FILL_REQUEST: Request = Request {
        dimensions: [0x800, 1, 1],
        user_data: [
            0xccc7_0000,
            0x0010_0010,
            0x800,
            VSHARP_FORMAT,
            0xffff_fff0,
            0xffff_fff0,
            0xffff_fff0,
            0xffff_fff0,
        ],
        ..REQUEST
    };

    #[test]
    fn launch_and_descriptor_are_exact() {
        let dispatch = validate_state(&REQUEST).unwrap();
        assert_eq!(dispatch.destination, 0xfb1c_0000_00..0xfb1c_0280_00);
        assert_eq!(dispatch.groups, [160, 1, 1]);
        assert_eq!(RSRC2, pm4::rsrc2(8, [true, false, false], 0));
        for bad in [
            Request {
                dimensions: [160, 1, 1],
                ..REQUEST
            },
            Request {
                threads: [32, 1, 1],
                ..REQUEST
            },
            Request {
                initiator: 0x41,
                ..REQUEST
            },
            Request {
                rsrc1: RSRC1 ^ 1,
                ..REQUEST
            },
            Request {
                rsrc2: RSRC2 ^ 1,
                ..REQUEST
            },
            Request {
                rsrc3: 1,
                ..REQUEST
            },
        ] {
            assert!(validate_state(&bad).is_err());
        }
        for (index, word) in [
            (0, REQUEST.user_data[0] + 4),
            (1, REQUEST.user_data[1] | 1 << 31),
            (2, DIMENSIONS[0] + 1),
            (3, VSHARP_FORMAT | 1 << 24),
        ] {
            let mut bad = REQUEST;
            bad.user_data[index] = word;
            assert!(validate_state(&bad).is_err());
        }
        let mut high = REQUEST;
        high.user_data[0] = 0xffff_fff0;
        high.user_data[1] = 0x0010_ffff;
        assert!(validate_state(&high).is_err());
        assert!(validate(&REQUEST, &[0; SHADER_BYTES]).is_err());
    }

    #[test]
    fn smaller_capture_derives_exact_range_and_groups() {
        let dispatch = validate_state(&SMALL_REQUEST).unwrap();
        assert_eq!(dispatch.destination, 0xfba7_d800_00..0xfba7_d8f0_00);
        assert_eq!(dispatch.groups, [60, 1, 1]);

        let mut mismatched = SMALL_REQUEST;
        mismatched.user_data[2] = DIMENSIONS[0];
        assert!(validate_state(&mismatched).is_err());
        mismatched.user_data[2] = SMALL_REQUEST.dimensions[0] + 1;
        mismatched.dimensions[0] += 1;
        assert!(validate_state(&mismatched).is_err());
    }

    #[test]
    fn inline_fill_derives_32_groups_and_32_kib() {
        let dispatch = validate_state(&INLINE_FILL_REQUEST).unwrap();
        assert_eq!(dispatch.groups, [32, 1, 1]);
        assert_eq!(dispatch.destination, 0x0010_ccc7_0000..0x0010_ccc7_8000);
    }

    #[test]
    fn metadata_clear_bounds_record_count_and_group_size() {
        for (base, count, groups) in [(0xd18c_8000, 0x1000, 64), (0xc3da_0000, 0x40000, 4096)] {
            let request = Request {
                dimensions: [count, 1, 1],
                user_data: [base, 0x0010_00fb, count, VSHARP_FORMAT, 0, 0, 0, 0],
                ..REQUEST
            };
            let dispatch = validate_state(&request).unwrap();
            assert_eq!(dispatch.groups, [groups, 1, 1]);
            assert_eq!(
                dispatch.destination.end - dispatch.destination.start,
                u64::from(count) * 16
            );
        }
        let mut too_large = REQUEST;
        too_large.dimensions[0] = MAX_INVOCATIONS + THREADS[0];
        too_large.user_data[2] = too_large.dimensions[0];
        assert!(validate_state(&too_large).is_err());
    }

    #[test]
    fn large_inline_fill_matches_captured_extent() {
        let mut request = Request {
            dimensions: [LARGE_FILL_INVOCATIONS, 1, 1],
            user_data: [
                0xc5e8_0000,
                0x0010_0010,
                LARGE_FILL_INVOCATIONS,
                VSHARP_FORMAT,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
            ],
            ..REQUEST
        };
        let dispatch = validate_state(&request).unwrap();
        assert_eq!(dispatch.groups, [8192, 1, 1]);
        assert_eq!(dispatch.destination, 0x0010_c5e8_0000..0x0010_c668_0000);
        request.user_data[7] = 0;
        assert!(validate_state(&request).is_err());
        request.user_data[7] = u32::MAX;
        request.user_data[0] += 16;
        assert!(validate_state(&request).is_err());
    }

    #[test]
    #[ignore = "requires an existing private 444dcb1ad39517da shader capture"]
    fn audited_capture_lowers_without_changes() {
        let path = std::env::var_os("AMD_DIRECT_DCC_SHADER").expect("AMD_DIRECT_DCC_SHADER");
        let mut bytes = std::fs::read(path).unwrap();
        validate(&REQUEST, &bytes).unwrap();
        validate(&SMALL_REQUEST, &bytes).unwrap();
        validate(&INLINE_FILL_REQUEST, &bytes).unwrap();
        let lowered = lower(&bytes).unwrap();
        assert_eq!(lowered.vgprs, 5);
        bytes[0] ^= 1;
        assert!(validate(&REQUEST, &bytes).is_err());
    }
}
