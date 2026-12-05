//! Native replay of the captured singleton 46c3 scalar reciprocal dispatch.
//!
//! The exact binary reads two scalar words and stores one raw dwordx4. Both pointers
//! and the destination are rebound to private BOs before submitting the original code.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
pub use crate::guest_lut::Request;
use crate::guest_resources::{Access, GuestSpan};
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 20;
pub const SRT_BYTES: usize = 24;
pub const SCALAR_BYTES: usize = size_of::<u32>();
pub const OUTPUT_BYTES: usize = 4 * size_of::<u32>();

const SHA256: [u8; 32] = [
    0xa1, 0x9f, 0x2a, 0x2f, 0xd8, 0x42, 0xa1, 0xe3, 0x6d, 0x45, 0xee, 0x4e, 0xd3, 0xe7, 0xba, 0x95,
    0xfa, 0x5b, 0xa1, 0x8e, 0x86, 0xca, 0x78, 0x99, 0x17, 0xc1, 0x74, 0xda, 0xc6, 0xb6, 0xe4, 0x8e,
];
const DIMENSIONS: [u32; 3] = [1; 3];
const INITIATOR: u32 = 0x41;
const RSRC: [u32; 3] = [0x402c_0040, 8, 0];
const SCALAR_OFFSETS: [usize; 2] = [0x48, 0x50];
const GUEST_LIMIT: u64 = 1 << 48;
const SCALAR_BASE_OFFSET: usize = 0x100;
const GUARD_BYTES: usize = 4096;
const GUARD: u32 = 0x7983_b51a;
const TIMEOUT: Duration = Duration::from_secs(2);

struct Plan {
    output: Range<u64>,
    descriptor: [u32; 4],
    scalars: [u32; 2],
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(bytes as u64)
        .filter(|&end| end <= GUEST_LIMIT)
        .ok_or("scalar reciprocal range exceeds 48-bit GPU addresses")?;
    if base == 0 || !base.is_multiple_of(alignment) {
        return Err("scalar reciprocal range has an invalid address or alignment".into());
    }
    Ok(base..end)
}

fn input(
    span: GuestSpan<'_>,
    base: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    if span.guest_va != base || span.bytes.len() != bytes || span.access != Access::ReadOnly {
        return Err("scalar reciprocal snapshot differs from its read-only source".into());
    }
    range(base, bytes, alignment)
}

fn output_range([lo, hi, count, control]: [u32; 4]) -> Result<Range<u64>, String> {
    // Exact captured V#: one unswizzled 16-byte record.
    if hi & !0xffff != 16 << 16 || count != 1 || control != 0x0000_5204 {
        return Err("scalar reciprocal destination differs from its captured V#".into());
    }
    range(address(lo, hi & 0xffff), OUTPUT_BYTES, 16)
}

fn plan(
    request: &Request,
    srt: GuestSpan<'_>,
    scalar_0: GuestSpan<'_>,
    scalar_1: GuestSpan<'_>,
) -> Result<Plan, String> {
    if request.groups != DIMENSIONS
        || request.threads != DIMENSIONS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("scalar reciprocal launch differs from the captured singleton dispatch".into());
    }
    let root = address(request.user_data[2], request.user_data[3]);
    let root_range = input(srt, root, SRT_BYTES, 8)?;
    let [lo, hi, count, control, frame_lo, frame_hi] = words(srt.bytes);
    let frame = address(frame_lo, frame_hi);
    range(frame, SCALAR_OFFSETS[1] + SCALAR_BYTES, 4)?;
    let scalar_ranges = [
        input(scalar_0, frame + SCALAR_OFFSETS[0] as u64, SCALAR_BYTES, 4)?,
        input(scalar_1, frame + SCALAR_OFFSETS[1] as u64, SCALAR_BYTES, 4)?,
    ];
    let descriptor = [lo, hi, count, control];
    let output = output_range(descriptor)?;
    if std::iter::once(&root_range)
        .chain(&scalar_ranges)
        .any(|source| output.start < source.end && source.start < output.end)
    {
        return Err("scalar reciprocal destination overlaps a shader input".into());
    }
    Ok(Plan {
        output,
        descriptor,
        scalars: [words::<1>(scalar_0.bytes)[0], words::<1>(scalar_1.bytes)[0]],
    })
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    if shader.len() != SHADER_DWORDS * size_of::<u32>()
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("scalar reciprocal shader differs from the audited capture".into());
    }
    guest_buffer_dispatch::lower_exact(shader, 4)
}

/// Validates the exact dispatch and resource shape and returns its sole guest write.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar_0: GuestSpan<'_>,
    scalar_1: GuestSpan<'_>,
) -> Result<Range<u64>, String> {
    let plan = plan(request, srt, scalar_0, scalar_1)?;
    lower(shader)?;
    Ok(plan.output)
}

fn flush_subnormal(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

fn matches_reciprocal(input: u32, actual: u32) -> bool {
    let input = flush_subnormal(f32::from_bits(input));
    let expected = flush_subnormal((1.0f64 / f64::from(input)) as f32);
    let actual_float = f32::from_bits(actual);
    if expected.is_nan() {
        // NaN payloads may differ. Returning the native word preserves hardware behavior.
        actual_float.is_nan()
    } else if expected.is_normal() {
        // AMD RDNA 2 ISA V_RCP_F32 has one ULP accuracy for normal results.
        actual_float.is_normal() && actual.abs_diff(expected.to_bits()) <= 1
    } else {
        actual == expected.to_bits()
    }
}

fn output_words(memory: &[u32], inputs: [u32; 2]) -> Result<[u8; OUTPUT_BYTES], String> {
    let first = GUARD_BYTES / size_of::<u32>();
    let last = first + OUTPUT_BYTES / size_of::<u32>();
    if memory[..first]
        .iter()
        .chain(&memory[last..])
        .any(|&word| word != GUARD)
    {
        return Err("native scalar reciprocal changed its destination guard".into());
    }
    let [raw_0, rcp_0, raw_1, rcp_1] = memory[first..last].try_into().unwrap();
    if [raw_0, raw_1] != inputs
        || !matches_reciprocal(raw_0, rcp_0)
        || !matches_reciprocal(raw_1, rcp_1)
    {
        return Err("native scalar reciprocal produced different input or reciprocal words".into());
    }
    let mut output = [0; OUTPUT_BYTES];
    for (slot, word) in output.chunks_exact_mut(4).zip([raw_0, rcp_0, raw_1, rcp_1]) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    Ok(output)
}

/// Runs the exact shader on Raphael and returns only its verified 16-byte store.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar_0: GuestSpan<'_>,
    scalar_1: GuestSpan<'_>,
) -> Result<[u8; OUTPUT_BYTES], String> {
    let plan = plan(request, srt, scalar_0, scalar_1)?;
    let shader = lower(shader)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;

    let mut output = device.alloc((2 * GUARD_BYTES + OUTPUT_BYTES) as u64, DOMAIN_GTT)?;
    range(output.va, output.size as usize, 4)?;
    output.try_dwords()?.fill(GUARD);
    let destination = output.va + GUARD_BYTES as u64;
    let mut descriptor = plan.descriptor;
    descriptor[0] = destination as u32;
    descriptor[1] = (descriptor[1] & !0xffff) | (destination >> 32) as u32;

    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, root.size as usize, 8)?;
    let frame = root.va + SCALAR_BASE_OFFSET as u64;
    let root_words = root.try_dwords()?;
    root_words[..4].copy_from_slice(&descriptor);
    root_words[4..6].copy_from_slice(&[frame as u32, (frame >> 32) as u32]);
    for (offset, word) in SCALAR_OFFSETS.into_iter().zip(plan.scalars) {
        root_words[(SCALAR_BASE_OFFSET + offset) / size_of::<u32>()] = word;
    }

    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..shader.code.len()].copy_from_slice(&shader.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(shader.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![0, 0, root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &output],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native scalar reciprocal did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    output_words(output.try_dwords()?, plan.scalars)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn exact_request_checks_vsharp_and_scalar_provenance() {
        let root = 0x10_4bf4_ff00;
        let frame = 0x10_4bf5_ff10;
        let destination = 0x10_74b3_f3c0;
        let a = 16.0_f32.to_le_bytes();
        let b = 8.0_f32.to_le_bytes();
        let srt = |words: [u32; 6]| {
            words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let root_words = [
            destination as u32,
            0x0010_0010,
            1,
            0x5204,
            frame as u32,
            0x10,
        ];
        let data = srt(root_words);
        let mut request = Request {
            groups: DIMENSIONS,
            threads: DIMENSIONS,
            initiator: INITIATOR,
            rsrc1: RSRC[0],
            rsrc2: RSRC[1],
            rsrc3: RSRC[2],
            user_data: [0, 0, root as u32, 0x10],
        };
        let scalar_0 = span(frame + 0x48, &a);
        let scalar_1 = span(frame + 0x50, &b);
        let run =
            |request: &Request, data: &[u8]| plan(request, span(root, data), scalar_0, scalar_1);
        let view = run(&request, &data).unwrap();
        assert_eq!(view.output, destination..destination + OUTPUT_BYTES as u64);
        assert_eq!(view.scalars, [16.0_f32.to_bits(), 8.0_f32.to_bits()]);

        for (slot, difference) in [(1, 1 << 31), (2, 3), (3, 1 << 23), (5, 1 << 16)] {
            let mut invalid = root_words;
            invalid[slot] ^= difference;
            assert!(run(&request, &srt(invalid)).is_err());
        }
        let mut alias = root_words;
        alias[0] = root as u32;
        assert!(run(&request, &srt(alias)).is_err());
        assert!(plan(&request, span(root, &data), scalar_1, scalar_0).is_err());
        request.groups[0] = 2;
        assert!(run(&request, &data).is_err());
    }

    #[test]
    fn reciprocal_oracle_accepts_one_ulp_and_handles_flushed_values() {
        let three = 3.0_f32.to_bits();
        let third = (1.0_f32 / 3.0).to_bits();
        assert!(matches_reciprocal(three, third));
        assert!(matches_reciprocal(three, third - 1));
        assert!(!matches_reciprocal(three, third + 2));
        assert!(matches_reciprocal(0, f32::INFINITY.to_bits()));
        assert!(matches_reciprocal(0x8000_0001, f32::NEG_INFINITY.to_bits()));
        assert!(matches_reciprocal(f32::INFINITY.to_bits(), 0));
        assert!(matches_reciprocal(f32::MAX.to_bits(), 0));
        assert!(matches_reciprocal(f32::NAN.to_bits(), f32::NAN.to_bits()));
        assert!(!matches_reciprocal(0, f32::NEG_INFINITY.to_bits()));
    }

    #[test]
    fn verified_output_requires_all_four_words_and_both_guards() {
        let first = GUARD_BYTES / size_of::<u32>();
        let mut memory = vec![GUARD; 3 * first];
        let raw = [2.0_f32.to_bits(), (-4.0_f32).to_bits()];
        let stores = [raw[0], 0.5_f32.to_bits(), raw[1], (-0.25_f32).to_bits()];
        assert!(output_words(&memory, raw).is_err());
        memory[first..first + stores.len()].copy_from_slice(&stores);
        let verified = output_words(&memory, raw).unwrap();
        assert_eq!(words::<4>(&verified), stores);
        for index in [first - 1, first + 4] {
            memory[index] ^= 1;
            assert!(output_words(&memory, raw).is_err());
            memory[index] ^= 1;
        }
        for index in [first, first + 1, first + 2, first + 3] {
            memory[index] ^= 0x80;
            assert!(output_words(&memory, raw).is_err());
            memory[index] ^= 0x80;
        }
    }
}
