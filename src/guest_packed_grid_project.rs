//! Native packed-half matrix projection over the captured, bounded A, B, and O windows.

pub mod scalar;
pub mod small;

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
pub use crate::guest_worklist::Request;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 496 * 4;
pub const SRT_BYTES: usize = 56;
pub const SCALAR_BYTES: usize = 32;

const SHA256: [u8; 32] = [
    0x87, 0xc8, 0xa4, 0x57, 0x29, 0xe5, 0x70, 0x35, 0x99, 0xf1, 0x09, 0x30, 0xc3, 0xd0, 0x67, 0x3c,
    0x6d, 0xcd, 0x50, 0x1b, 0x0e, 0x53, 0x7f, 0xa9, 0x5d, 0xe1, 0xd7, 0xc9, 0xfa, 0xaa, 0x57, 0x99,
];
const ROWS: u32 = 50;
const INNER: u32 = 128;
const COLS: u32 = 128;
const NARROW_COLS: u32 = 32;
const RECORD_BYTES: u64 = 8;
const BIAS_BYTES: u64 = 16;
// Each V# record carries four half bit patterns as unsigned integers. The
// shader, rather than the buffer format, interprets them as packed halves.
const DESCRIPTOR_CONTROL: u32 = 0x0004_5fac;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
enum BufferFormat {
    PackedU16,
    ScalarU16,
}

impl BufferFormat {
    fn stride(self) -> u64 {
        match self {
            Self::PackedU16 => RECORD_BYTES,
            Self::ScalarU16 => 2,
        }
    }

    fn control(self) -> u32 {
        match self {
            Self::PackedU16 => DESCRIPTOR_CONTROL,
            Self::ScalarU16 => 0x0000_b204,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// A, B, and the exact O preimage used by the in-place packed-half add.
    pub inputs: Vec<Range<u64>>,
    pub output: Range<u64>,
}

fn words<const N: usize>(data: &[u8]) -> [u32; N] {
    std::array::from_fn(|index| {
        u32::from_le_bytes(data[4 * index..4 * index + 4].try_into().unwrap())
    })
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn window(base: u64, bytes: u64) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(RECORD_BYTES) || bytes == 0 {
        return Err("packed grid projection has an invalid address or alignment".into());
    }
    let end = base
        .checked_add(bytes)
        .filter(|&end| end <= 1 << 48)
        .ok_or("packed grid projection range exceeds 48-bit GPU addresses")?;
    Ok(base..end)
}

fn snapshot(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err("packed grid projection snapshot differs from its checked read range".into());
    }
    Ok(())
}

fn records(descriptor: [u32; 4], bias: u32, count: u32) -> Result<Range<u64>, String> {
    records_with_format(descriptor, bias, count, BufferFormat::PackedU16)
}

fn records_with_format(
    [lo, hi, capacity, control]: [u32; 4],
    bias: u32,
    count: u32,
    format: BufferFormat,
) -> Result<Range<u64>, String> {
    let stride = format.stride();
    if hi >> 16 != stride as u32 || control != format.control() {
        return Err("packed grid projection V# differs from the checked UINT16 view".into());
    }
    let allocation = window(address(lo, hi & 0xffff), u64::from(capacity) * stride)?;
    // All shader indices derive from a u32 half-element index. The packed
    // variant converts it to a four-half record after the byte bias is added.
    let first = u64::from(bias) * (BIAS_BYTES / stride);
    let end = first + u64::from(count);
    if end > u64::from(capacity) || end * (stride / 2) > 1_u64 << 32 {
        return Err("packed grid projection indexes outside its V#".into());
    }
    Ok(allocation.start + first * stride..allocation.start + end * stride)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn plan(request: &Request, srt: GuestSpan<'_>, scalars: GuestSpan<'_>) -> Result<Views, String> {
    let columns = match request.groups {
        [1, 2, 1] => COLS,
        [1, 1, 1] => NARROW_COLS,
        _ => return Err("packed grid projection has an unverified group grid".into()),
    };
    if request.threads != [16, 16, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0109, 0x0010_0984, 0]
    {
        return Err(
            "packed grid projection launch differs from the captured wave64 profile".into(),
        );
    }
    let root = window(
        address(request.user_data[0], request.user_data[1]),
        SRT_BYTES as u64,
    )?;
    snapshot(srt, &root)?;
    let a_descriptor = words::<4>(srt.bytes);
    let b_descriptor = words::<4>(&srt.bytes[0x10..]);
    let o_descriptor = words::<4>(&srt.bytes[0x20..]);
    let [scalar_lo, scalar_hi] = words(&srt.bytes[0x30..]);
    let scalar_range = window(address(scalar_lo, scalar_hi), SCALAR_BYTES as u64)?;
    snapshot(scalars, &scalar_range)?;
    let [o_bias, a_bias, b_bias, unused, m, k, n, tile] = words(scalars.bytes);
    if a_descriptor != o_descriptor || [unused, m, k, n, tile] != [0, ROWS, INNER, columns, 0] {
        return Err(
            "packed grid projection requires the captured shared A/O descriptor and shape".into(),
        );
    }

    // Each workgroup owns a 64-column tile. The N mask confines the narrow
    // tile to its first 32 columns, and each active lane updates its own record.
    let a = records(a_descriptor, a_bias, m * (k / 4))?;
    let b = records(b_descriptor, b_bias, k * (n / 4))?;
    let o = records(o_descriptor, o_bias, m * (n / 4))?;
    let measured_spacing = if n == NARROW_COLS {
        // The captured 32-column output occupies the start of a 128-column slot.
        a.start.checked_sub(o.start) == Some(a.end - a.start)
    } else {
        a.end == o.start || o.end == a.start
    };
    if !measured_spacing || overlaps(&a, &o) || overlaps(&a, &b) || overlaps(&o, &b) {
        return Err("packed grid projection requires measured disjoint A, B and O windows".into());
    }
    if overlaps(&root, &scalar_range)
        || [&a, &b, &o]
            .into_iter()
            .any(|payload| overlaps(payload, &root) || overlaps(payload, &scalar_range))
    {
        return Err("packed grid projection buffers alias scalar bindings".into());
    }
    Ok(Views {
        inputs: vec![a, b, o.clone()],
        output: o,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("packed grid projection shader differs from the audited capture".into());
    }
    plan(request, srt, scalars)
}

fn native_descriptor(base: u64, bytes: usize, format: BufferFormat) -> [u32; 4] {
    let stride = format.stride();
    [
        base as u32,
        (base >> 32) as u32 | (stride as u32) << 16,
        (bytes as u64 / stride) as u32,
        format.control(),
    ]
}

fn stage(storage: &mut [u8], first: &[u8], second: &[u8]) {
    storage.fill(GUARD);
    let second_start = GUARD_BYTES + first.len();
    storage[GUARD_BYTES..second_start].copy_from_slice(first);
    storage[second_start..second_start + second.len()].copy_from_slice(second);
}

fn check_storage<'a>(storage: &'a [u8], first: &[u8], writable: usize) -> Result<&'a [u8], String> {
    let first_end = GUARD_BYTES + first.len();
    let end = first_end + writable;
    if storage[GUARD_BYTES..first_end] != *first
        || storage[..GUARD_BYTES]
            .iter()
            .chain(&storage[end..])
            .any(|&byte| byte != GUARD)
    {
        return Err("native packed grid projection modified a source window or guard".into());
    }
    Ok(&storage[first_end..end])
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let views = validate(request, shader, srt, scalars)?;
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| words::<1>(word)[0])
        .collect();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    if lowered.code.len() != 512
        || lowered.vgprs > 40
        || lowered.mads != 0
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err(
            "packed grid projection lowering differs from the audited RDNA2 program".into(),
        );
    }
    execute_checked(
        device,
        request,
        &lowered,
        scalars,
        &views,
        inputs,
        BufferFormat::PackedU16,
    )
}

fn execute_checked(
    device: &Device,
    request: &Request,
    lowered: &rdna2::Lowered,
    scalars: GuestSpan<'_>,
    views: &Views,
    inputs: &[GuestSpan<'_>],
    format: BufferFormat,
) -> Result<Vec<u8>, String> {
    let [a, b, o] = inputs else {
        return Err("packed grid projection requires exact A, B and O snapshots".into());
    };
    for (&input, range) in inputs.iter().zip(&views.inputs) {
        snapshot(input, range)?;
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let a_o_len = a.bytes.len() + o.bytes.len();
    let mut a_o = device.alloc((2 * GUARD_BYTES + a_o_len) as u64, DOMAIN_GTT)?;
    let mut weights = device.alloc((2 * GUARD_BYTES + b.bytes.len()) as u64, DOMAIN_GTT)?;
    stage(a_o.try_bytes()?, a.bytes, o.bytes);
    stage(weights.try_bytes()?, b.bytes, &[]);
    let a_o_range = window(a_o.va + GUARD_BYTES as u64, a_o_len as u64)?;
    let b_range = window(weights.va + GUARD_BYTES as u64, b.bytes.len() as u64)?;

    // The shader uses the A and O biases only for their respective addresses.
    // Retain one A/O allocation and place A first for the source guard check,
    // independent of the two windows' order in guest memory.
    let mut native_scalars = scalars.bytes.to_vec();
    native_scalars[..12].fill(0);
    let native_o_bias = (a.bytes.len() as u64 / BIAS_BYTES) as u32;
    native_scalars[..4].copy_from_slice(&native_o_bias.to_le_bytes());
    let scalar = device.alloc_initialized(&native_scalars, DOMAIN_GTT)?;
    window(scalar.va, SCALAR_BYTES as u64)?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    window(root.va, SRT_BYTES as u64)?;
    let table = root.try_dwords()?;
    let a_o_descriptor = native_descriptor(a_o_range.start, a_o_len, format);
    table[0..4].copy_from_slice(&a_o_descriptor);
    table[4..8].copy_from_slice(&native_descriptor(b_range.start, b.bytes.len(), format));
    table[8..12].copy_from_slice(&a_o_descriptor);
    table[12..14].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);

    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    window(code.va, code.size)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let resources = [&ib, &code, &root, &scalar, &a_o, &weights];
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native packed grid projection did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    check_storage(weights.try_bytes()?, b.bytes, 0)?;
    Ok(check_storage(a_o.try_bytes()?, a.bytes, o.bytes.len())?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn read(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn measured_matrix_windows_and_alias_rejections() {
        let mut request = Request {
            groups: [1, 2, 1],
            threads: [16, 16, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0109,
            rsrc2: 0x0010_0984,
            rsrc3: 0,
            user_data: [0x4b2b_d648, 0x10, 0, 0, 0, 0],
        };
        let a_o = [0x98d5_0000, 0x0008_00fb, 0x30_0000, DESCRIPTOR_CONTROL];
        let b = [0x67f8_0000, 0x0008_0804, 0xe360, DESCRIPTOR_CONTROL];
        let root_words = [a_o.as_slice(), &b, &a_o, &[0x4b2b_d680, 0x10]].concat();
        let root = bytes(&root_words);
        let a_base = 0xfb_98d5_0000;
        let b_base = 0x804_67f8_0000;
        for (a_bias, o_bias, b_bias) in [
            (0x4c, 0x36c, 0xd00),
            (0x7b4, 0xad4, 0xd00),
            (0x36c, 0x4c, 0x1500),
            (0xad4, 0x7b4, 0x1500),
        ] {
            let scalars = bytes(&[o_bias, a_bias, b_bias, 0, ROWS, INNER, COLS, 0]);
            let srt = read(0x10_4b2b_d648, &root);
            let scalar_span = read(0x10_4b2b_d680, &scalars);
            let a = a_base + u64::from(a_bias) * BIAS_BYTES;
            let o = a_base + u64::from(o_bias) * BIAS_BYTES;
            let b = b_base + u64::from(b_bias) * BIAS_BYTES;
            assert_eq!(
                plan(&request, srt, scalar_span).unwrap(),
                Views {
                    inputs: vec![a..a + 12_800, b..b + 32_768, o..o + 12_800],
                    output: o..o + 12_800,
                }
            );
            let mut bad = scalars.clone();
            bad[0] ^= 1;
            assert!(plan(&request, srt, read(scalar_span.guest_va, &bad)).is_err());
            let mut alias = root_words.clone();
            alias[4..8].copy_from_slice(&a_o);
            let alias = bytes(&alias);
            let mut bad = scalars.clone();
            bad[8..12].copy_from_slice(&a_bias.to_le_bytes());
            assert!(
                plan(
                    &request,
                    read(srt.guest_va, &alias),
                    read(scalar_span.guest_va, &bad)
                )
                .is_err()
            );
            assert!(validate(&request, &[0; SHADER_BYTES], srt, scalar_span).is_err());
        }
        request.groups[1] = 1;
        assert!(
            plan(
                &request,
                read(0x10_4b2b_d648, &root),
                read(0x10_4b2b_d680, &[0; 32])
            )
            .is_err()
        );
        assert!(
            records(
                [0x98d5_0000, 0x8_00fb, u32::MAX, DESCRIPTOR_CONTROL],
                u32::MAX,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn captured_narrow_column_windows() {
        let a_o = [0x98d5_0000, 0x0008_00fb, 0x0030_0000, DESCRIPTOR_CONTROL];
        let a_o_base = 0xfb_98d5_0000;
        for (root_va, o_bias, a_bias, b_low, b_count) in [
            (0x10_4ba9_c6d8, 0x4c, 0x36c, 0x56a8_0000, 0xe358),
            (0x10_4ba9_c678, 0x7b3, 0xad3, 0x56a0_0000, 0xe360),
            (0x10_4ba9_c618, 0xf1b, 0x123b, 0x56a0_0000, 0xe360),
        ] {
            let scalar_va = root_va + SRT_BYTES as u64;
            let b = [b_low, 0x0008_0800, b_count, DESCRIPTOR_CONTROL];
            let pointer = [scalar_va as u32, (scalar_va >> 32) as u32];
            let root = bytes(&[a_o.as_slice(), &b, &a_o, &pointer].concat());
            let b_bias = 0x36e0;
            let scalar_words = [o_bias, a_bias, b_bias, 0, ROWS, INNER, NARROW_COLS, 0];
            let scalars = bytes(&scalar_words);
            let mut request = Request {
                groups: [1, 1, 1],
                threads: [16, 16, 1],
                initiator: 0x41,
                rsrc1: 0x402c_0109,
                rsrc2: 0x0010_0984,
                rsrc3: 0,
                user_data: [root_va as u32, 0x10, 0, 0, 0, 0],
            };
            let srt = read(root_va, &root);
            let a = a_o_base + u64::from(a_bias) * BIAS_BYTES;
            let o = a_o_base + u64::from(o_bias) * BIAS_BYTES;
            let b = address(b_low, 0x800) + u64::from(b_bias) * BIAS_BYTES;
            assert_eq!(
                plan(&request, srt, read(scalar_va, &scalars)).unwrap(),
                Views {
                    inputs: vec![a..a + 12_800, b..b + 8_192, o..o + 3_200],
                    output: o..o + 3_200,
                }
            );
            let mut wrong_slot = scalar_words;
            wrong_slot[0] += 1;
            assert!(plan(&request, srt, read(scalar_va, &bytes(&wrong_slot))).is_err());
            request.groups[1] = 2;
            assert!(plan(&request, srt, read(scalar_va, &scalars)).is_err());
        }
    }

    #[test]
    fn only_staged_output_may_change() {
        let a = [0x10; 16];
        let o = [0x20; 16];
        let mut storage = [0; 2 * GUARD_BYTES + 32];
        stage(&mut storage, &a, &o);
        storage[GUARD_BYTES + a.len()] = 0x30;
        assert_eq!(check_storage(&storage, &a, o.len()).unwrap()[0], 0x30);
        for offset in [0, GUARD_BYTES, storage.len() - 1] {
            storage[offset] ^= 1;
            assert!(check_storage(&storage, &a, o.len()).is_err());
            storage[offset] ^= 1;
        }
    }
}
