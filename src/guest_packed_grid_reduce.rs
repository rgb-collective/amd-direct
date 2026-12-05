//! Native packed half grid reduction with checked, compact buffer windows.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_worklist::Request;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 368 * 4;
pub const SRT_BYTES: usize = 56;
pub const SCALAR_BYTES: usize = 32;

const PACKED_MATRIX_SHA256: [u8; 32] = [
    0x1c, 0xdd, 0xe6, 0xbf, 0xf3, 0xc8, 0xd5, 0xe5, 0xab, 0xb8, 0xd4, 0xcb, 0x24, 0x62, 0xbb, 0xab,
    0x99, 0x6a, 0x14, 0x3a, 0x63, 0xe5, 0x87, 0xee, 0xf9, 0xf5, 0xcb, 0xaa, 0xa8, 0x4e, 0xbb, 0x84,
];
const SCALAR_MATRIX_SHA256: [u8; 32] = [
    0x18, 0x79, 0xdc, 0x66, 0xff, 0xa9, 0x7c, 0x2a, 0x03, 0x4f, 0x7c, 0xff, 0xbd, 0xcb, 0xf4, 0x35,
    0xb0, 0xeb, 0xa0, 0xad, 0x96, 0xd5, 0x4c, 0x6c, 0x2d, 0x83, 0x8e, 0x2e, 0xf4, 0xa1, 0x09, 0x89,
];
const RECORD_BYTES: u64 = 8;
const MAX_WIDTH: u32 = 1932;
const ROWS_PER_GROUP: u32 = 64 * 4;
// The shader interprets native formatted UINT16 loads as packed halves. Preserve
// the captured integer view for both loads and stores, including NaN payload bits.
const DESCRIPTOR_CONTROL: u32 = 0x0004_5fac;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
struct BufferFormat {
    stride: u64,
    control: u32,
    index_shift: u32,
}

const PACKED: BufferFormat = BufferFormat {
    stride: RECORD_BYTES,
    control: DESCRIPTOR_CONTROL,
    index_shift: 2,
};
const SCALAR: BufferFormat = BufferFormat {
    stride: 2,
    control: 0x0000_b204,
    index_shift: 0,
};

#[derive(Clone, Copy)]
enum Program {
    PackedMatrix,
    ScalarMatrix,
}

impl Program {
    // Offsets follow the shader's SRT. Public input order stays coefficient, matrix.
    fn inputs(self) -> [(usize, BufferFormat); 2] {
        match self {
            Self::PackedMatrix => [(0, PACKED), (0x10, PACKED)],
            Self::ScalarMatrix => [(0x10, PACKED), (0, SCALAR)],
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// The coefficient window, then the input matrix window.
    pub inputs: Vec<Range<u64>>,
    /// All records written by this dispatch, excluding the rest of the allocation.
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

fn checked_range(base: u64, size: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(size)
        .filter(|&end| end <= 1 << 48)
        .ok_or("packed grid range exceeds 48-bit GPU addresses")?;
    if base < 4096 || !base.is_multiple_of(4) || size == 0 {
        return Err("packed grid range has an invalid address or alignment".into());
    }
    Ok(base..end)
}

fn snapshot(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err("packed grid snapshot differs from its checked read range".into());
    }
    Ok(())
}

fn window(
    [lo, hi, capacity, control]: [u32; 4],
    start: u32,
    count: u32,
    format: BufferFormat,
) -> Result<Range<u64>, String> {
    if hi >> 16 != format.stride as u32 || control != format.control {
        return Err("packed grid V# differs from the captured unswizzled UINT16 format".into());
    }
    let base = address(lo, hi & 0xffff);
    if !base.is_multiple_of(format.stride) {
        return Err("packed grid V# base is not record-aligned".into());
    }
    let allocation = checked_range(base, u64::from(capacity) * format.stride)?;
    // The ISA adds an 8-half bias in u32, then shifts for the packed V#.
    // It is always a whole-record bias, so rebasing preserves the shader index.
    let first = (8 * u64::from(start)) >> format.index_shift;
    let end = first + u64::from(count);
    if end > u64::from(capacity) || (end << format.index_shift) > 1_u64 << 32 {
        return Err("packed grid shader would index outside the validated V#".into());
    }
    Ok(allocation.start + first * format.stride..allocation.start + end * format.stride)
}

fn plan(
    program: Program,
    request: &Request,
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if request.threads != [4, 64, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0083, 0x20884, 0]
    {
        return Err("packed grid launch differs from the captured wave64 reduction".into());
    }
    let root = checked_range(
        address(request.user_data[0], request.user_data[1]),
        SRT_BYTES as u64,
    )?;
    snapshot(srt, &root)?;
    let [scalar_lo, scalar_hi] = words(&srt.bytes[0x30..]);
    let scalar_range = checked_range(address(scalar_lo, scalar_hi), SCALAR_BYTES as u64)?;
    if !root.start.is_multiple_of(8) || !scalar_range.start.is_multiple_of(4) {
        return Err("packed grid scalar pointers do not meet the load alignment".into());
    }
    snapshot(scalars, &scalar_range)?;
    let [
        output_bias,
        coefficient_bias,
        matrix_bias,
        unused,
        weighted,
        height,
        width,
        y_tile,
    ] = words(scalars.bytes);
    let shape_matches = match program {
        Program::PackedMatrix => {
            width != 0
                && width <= MAX_WIDTH
                && width.is_multiple_of(4)
                && (1..=ROWS_PER_GROUP).contains(&height)
        }
        Program::ScalarMatrix => [width, height] == [1938, 57],
    };
    if !shape_matches
        || [unused, weighted, y_tile] != [0, 1, 0]
        || request.groups != [width.div_ceil(16), 1, 1]
    {
        return Err("packed grid shape differs from the captured full write profiles".into());
    }
    // The X mask tests the first column of each quartet. The scalar matrix
    // loads all four halves at that column, including two backed halves past
    // the last row. Both shaders load a full coefficient record for a Y tail.
    let columns = width.div_ceil(4);
    let [
        (coefficient_offset, coefficient_format),
        (matrix_offset, matrix_format),
    ] = program.inputs();
    let matrix_halves = (height - 1) * width + columns * 4;
    let inputs = vec![
        window(
            words(&srt.bytes[coefficient_offset..]),
            coefficient_bias,
            height.div_ceil(4),
            coefficient_format,
        )?,
        window(
            words(&srt.bytes[matrix_offset..]),
            matrix_bias,
            matrix_halves >> matrix_format.index_shift,
            matrix_format,
        )?,
    ];
    let output = window(words(&srt.bytes[0x20..]), output_bias, columns, PACKED)?;
    if [&root, &scalar_range]
        .into_iter()
        .chain(&inputs)
        .any(|source| output.start < source.end && source.start < output.end)
    {
        return Err("packed grid output aliases a shader input".into());
    }
    Ok(Views { inputs, output })
}

fn check_shader(shader: &[u8]) -> Result<Program, String> {
    if shader.len() != SHADER_BYTES {
        return Err("packed grid shader differs from the audited capture".into());
    }
    let digest: [u8; 32] = Sha256::digest(shader).into();
    match digest {
        PACKED_MATRIX_SHA256 => Ok(Program::PackedMatrix),
        SCALAR_MATRIX_SHA256 => Ok(Program::ScalarMatrix),
        _ => Err("packed grid shader differs from the audited capture".into()),
    }
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    plan(check_shader(shader)?, request, srt, scalars)
}

fn native_descriptor(base: u64, bytes: usize, format: BufferFormat) -> [u32; 4] {
    [
        base as u32,
        (base >> 32) as u32 | (format.stride as u32) << 16,
        (bytes as u64 / format.stride) as u32,
        format.control,
    ]
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let program = check_shader(shader)?;
    let views = plan(program, request, srt, scalars)?;
    if inputs.len() != views.inputs.len() {
        return Err("packed grid requires both exact ordered input snapshots".into());
    }
    for (&input, range) in inputs.iter().zip(&views.inputs) {
        snapshot(input, range)?;
    }
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| words::<1>(word)[0])
        .collect();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    if lowered.code.len() != 384
        || lowered.vgprs > 16
        || lowered.mads != 0
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("packed grid lowering differs from the audited native program".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let coefficient = device.alloc_initialized(inputs[0].bytes, DOMAIN_GTT)?;
    let matrix = device.alloc_initialized(inputs[1].bytes, DOMAIN_GTT)?;
    let output_bytes = (views.output.end - views.output.start) as usize;
    let mut output = device.alloc((2 * GUARD_BYTES + output_bytes) as u64, DOMAIN_GTT)?;
    output.try_bytes()?.fill(GUARD);
    let native_output = output.va + GUARD_BYTES as u64;
    for (base, len) in [
        (coefficient.va, inputs[0].bytes.len()),
        (matrix.va, inputs[1].bytes.len()),
        (native_output, output_bytes),
    ] {
        checked_range(base, len as u64)?;
        if !base.is_multiple_of(RECORD_BYTES) {
            return Err("native packed grid range is not record-aligned".into());
        }
    }
    let mut native_scalars = scalars.bytes.to_vec();
    native_scalars[..12].fill(0);
    let scalar = device.alloc_initialized(&native_scalars, DOMAIN_GTT)?;
    checked_range(scalar.va, SCALAR_BYTES as u64)?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    checked_range(root.va, SRT_BYTES as u64)?;
    let table = root.try_dwords()?;
    for ((offset, format), (base, bytes)) in program.inputs().into_iter().zip([
        (coefficient.va, inputs[0].bytes.len()),
        (matrix.va, inputs[1].bytes.len()),
    ]) {
        let word = offset / 4;
        table[word..word + 4].copy_from_slice(&native_descriptor(base, bytes, format));
    }
    table[8..12].copy_from_slice(&native_descriptor(native_output, output_bytes, PACKED));
    table[12..14].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);

    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size)?;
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
    let resources = [&ib, &code, &root, &scalar, &coefficient, &matrix, &output];
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native packed grid did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    let native = output.try_bytes()?;
    let end = GUARD_BYTES + output_bytes;
    if native[..GUARD_BYTES]
        .iter()
        .chain(&native[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("native packed grid wrote outside its checked output window".into());
    }
    Ok(native[GUARD_BYTES..end].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn fixture(width: u32) -> (Request, Vec<u8>, Vec<u8>) {
        let request = Request {
            groups: [width.div_ceil(16), 1, 1],
            threads: [4, 64, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0083,
            rsrc2: 0x20884,
            rsrc3: 0,
            user_data: [0x1000, 0, 0, 0, 0, 0],
        };
        let srt = bytes(&[
            0x2000,
            0x0008_0000,
            0xd66,
            DESCRIPTOR_CONTROL,
            0x10000,
            0x0008_0000,
            0xe360,
            DESCRIPTOR_CONTROL,
            0x100000,
            0x0008_0000,
            0x300000,
            DESCRIPTOR_CONTROL,
            0x1040,
            0,
        ]);
        let scalar = bytes(&[1912, 20, 9472, 0, 1, 158, width, 0]);
        (request, srt, scalar)
    }

    fn inspect(request: &Request, srt: &[u8], scalar: &[u8]) -> Result<Views, String> {
        plan(
            Program::PackedMatrix,
            request,
            GuestSpan {
                guest_va: 0x1000,
                bytes: srt,
                access: Access::ReadOnly,
            },
            GuestSpan {
                guest_va: 0x1040,
                bytes: scalar,
                access: Access::ReadOnly,
            },
        )
    }

    #[test]
    fn derives_exact_wide_and_narrow_record_windows() {
        for width in [32, 128] {
            let (request, srt, scalar) = fixture(width);
            let views = inspect(&request, &srt, &scalar).unwrap();
            assert_eq!(
                views.inputs,
                [
                    0x2140..0x2280,
                    0x35000..0x35000 + u64::from(158 * width * 2)
                ]
            );
            assert_eq!(views.output, 0x107780..0x107780 + u64::from(width * 2));
        }
    }

    #[test]
    fn excludes_padded_columns_and_rows_from_the_windows() {
        for (width, height) in [(40, 52_u32), (48, 57), (1932, 56)] {
            let (mut request, srt, mut scalar) = fixture(width);
            scalar[20..24].copy_from_slice(&height.to_le_bytes());
            let views = inspect(&request, &srt, &scalar).unwrap();
            assert_eq!(
                views.inputs,
                [
                    0x2140..0x2140 + u64::from(height.div_ceil(4)) * RECORD_BYTES,
                    0x35000..0x35000 + u64::from(height * width * 2),
                ]
            );
            assert_eq!(views.output, 0x107780..0x107780 + u64::from(width * 2));
            request.groups[0] -= 1;
            assert!(inspect(&request, &srt, &scalar).is_err());
        }
    }

    #[test]
    fn scalar_matrix_retains_both_loaded_and_written_tail_halves() {
        let (request, _, _) = fixture(1938);
        let mut srt = bytes(&[
            0x07800000,
            0x00020804,
            0x2433a8,
            SCALAR.control,
            0x98d50000,
            0x000800fb,
            0x300000,
            DESCRIPTOR_CONTROL,
            0x98d50000,
            0x000800fb,
            0x300000,
            DESCRIPTOR_CONTROL,
            0x1040,
            0,
        ]);
        let scalars = bytes(&[0xeda, 0x834, 0x45084, 0, 1, 57, 1938, 0]);
        let inspect = |srt: &[u8]| {
            plan(
                Program::ScalarMatrix,
                &request,
                GuestSpan {
                    guest_va: 0x1000,
                    bytes: srt,
                    access: Access::ReadOnly,
                },
                GuestSpan {
                    guest_va: 0x1040,
                    bytes: &scalars,
                    access: Access::ReadOnly,
                },
            )
        };
        let views = inspect(&srt).unwrap();
        assert_eq!(
            views.inputs,
            [0xfb98d58340..0xfb98d583b8, 0x80407c50840..0x80407c86748]
        );
        assert_eq!(views.output, 0xfb98d5eda0..0xfb98d5fcc8);

        // A matrix V# large enough for the logical rectangle alone is short.
        let logical_matrix_records = 0x45084_u32 * 8 + 1938 * 57;
        srt[8..12].copy_from_slice(&logical_matrix_records.to_le_bytes());
        assert!(inspect(&srt).is_err());
        srt[8..12].copy_from_slice(&(logical_matrix_records + 2).to_le_bytes());
        assert_eq!(inspect(&srt).unwrap(), views);
    }

    #[test]
    fn rejects_output_readback_and_out_of_bounds_records() {
        let (request, srt, mut scalar) = fixture(128);
        scalar[28] = 1;
        assert!(inspect(&request, &srt, &scalar).is_err());
        scalar[28] = 0;
        scalar[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(inspect(&request, &srt, &scalar).is_err());
    }

    #[test]
    fn rejects_output_alias_and_swizzled_buffer() {
        let (request, mut srt, scalar) = fixture(32);
        srt[32..36].copy_from_slice(&0x2d880_u32.to_le_bytes());
        assert!(inspect(&request, &srt, &scalar).is_err());
        srt[32..36].copy_from_slice(&0x100000_u32.to_le_bytes());
        srt[7] |= 0x80;
        assert!(inspect(&request, &srt, &scalar).is_err());
    }
}
