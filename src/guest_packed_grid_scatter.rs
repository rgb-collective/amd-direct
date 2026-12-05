//! Authenticated packed copy, FP16 clamp and three-column scatter.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::{gfx, guest_buffer_dispatch, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub use crate::guest_worklist::Request;

pub const COPY_SHADER_DWORDS: usize = 44;
pub const ROW_COPY_SHADER_DWORDS: usize = 164;
pub const SCALAR_COPY_SHADER_DWORDS: usize = 132;
pub const SCALAR_COPY_SCALAR_BYTES: usize = 12;
pub const COPY_SRT_BYTES: usize = 40;
pub const COPY_SCALAR_BYTES: usize = 32;
pub const SCATTER_SHADER_DWORDS: usize = 80;
pub const SCATTER_SRT_BYTES: usize = 56;
pub const SCATTER_SCALAR_BYTES: usize = 24;

const COPY_SHA: [u8; 32] = [
    0xb5, 0x8b, 0x88, 0xce, 0xf1, 0x77, 0xcf, 0x47, 0xe6, 0x75, 0x75, 0xbd, 0xaa, 0xc3, 0x38, 0x63,
    0x47, 0xdf, 0x14, 0x37, 0x7f, 0x13, 0x9c, 0xfc, 0xae, 0xda, 0x0c, 0x08, 0xc8, 0xdf, 0x84, 0x5a,
];
const CLAMP_SHA: [u8; 32] = [
    0xa8, 0x2e, 0xc5, 0xbb, 0x03, 0x83, 0x01, 0xf9, 0x94, 0x1e, 0x46, 0x22, 0x1a, 0x57, 0xf2, 0xd6,
    0x75, 0x96, 0x3d, 0xd8, 0xaf, 0xbe, 0x8b, 0x95, 0x2b, 0xac, 0x11, 0x8d, 0x58, 0x52, 0x63, 0x4a,
];
const ROW_COPY_SHA: [u8; 32] = [
    0x76, 0x8b, 0x89, 0xfb, 0xc0, 0x6f, 0xac, 0xf1, 0x9d, 0x5d, 0x96, 0xc6, 0x3e, 0x7d, 0x93, 0x71,
    0xe8, 0xf3, 0x15, 0xdb, 0x2f, 0x18, 0xd3, 0x3b, 0x63, 0x44, 0xda, 0x66, 0xf8, 0x6a, 0x20, 0xe6,
];
const SCALAR_COPY_SHA: [u8; 32] = [
    0xe8, 0x42, 0x5a, 0x47, 0x6a, 0x41, 0x53, 0xe8, 0x26, 0xe5, 0x6c, 0xde, 0xa3, 0x65, 0x97, 0xd6,
    0x0b, 0xd5, 0x94, 0xf5, 0xd4, 0xb0, 0x3b, 0xc5, 0xf4, 0xc2, 0x6d, 0x4f, 0xd8, 0xd0, 0x0a, 0x81,
];
const SCATTER_SHA: [u8; 32] = [
    0x6f, 0x9e, 0xa6, 0x1a, 0x44, 0x87, 0xc6, 0xe4, 0x33, 0x6c, 0x5e, 0xa9, 0x84, 0x83, 0x1d, 0x47,
    0x3c, 0xdf, 0x8a, 0xa8, 0xf7, 0x9a, 0x4f, 0xbd, 0xca, 0x83, 0x55, 0xbe, 0x41, 0x8a, 0x5f, 0xa6,
];
const R16_UINT: u32 = 0x0000_b204;
const RGBA16_UINT: u32 = 0x0004_5fac;
const ARENA_PACKED_RECORDS: u32 = 0x30_0000;
const ASSET_PACKED_RECORDS: [u32; 2] = [0xe358, 0xe360];
const SCATTER_GROUPS_Y: [u32; 13] = [9, 10, 13, 15, 17, 18, 19, 20, 21, 24, 27, 28, 30];
const COLS: usize = 3;
const TARGET_ROWS: usize = 200;
const OUTPUT_BYTES: usize = TARGET_ROWS * COLS * 2;
const PAGE: usize = 4096;
const POISON: u8 = 0xa7;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// Copy and clamp take the source. Scatter also takes LE32 selectors and its ordered preimage.
    pub inputs: Vec<Range<u64>>,
    /// The publication window, including any untouched scatter cells.
    pub output: Range<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    Copy,
    Clamp,
    RowCopy,
    ScalarCopy,
    Scatter,
}

impl Program {
    fn authenticate(request: &Request, shader: &[u8]) -> Result<Self, String> {
        let (program, words, digest) = match (request.rsrc1, request.groups) {
            (0x402c_00c0, [3, 1, 1]) => (Self::Copy, COPY_SHADER_DWORDS, COPY_SHA),
            (0x402c_0040, [2, 1, 1]) => (Self::Clamp, COPY_SHADER_DWORDS, CLAMP_SHA),
            (0x402c_00c1, [1, 1, 1]) => (Self::RowCopy, ROW_COPY_SHADER_DWORDS, ROW_COPY_SHA),
            (0x402c_0081, [8, 1, 1]) => {
                (Self::ScalarCopy, SCALAR_COPY_SHADER_DWORDS, SCALAR_COPY_SHA)
            }
            (0x402c_0080, [1, rows, 1]) if SCATTER_GROUPS_Y.contains(&rows) => {
                (Self::Scatter, SCATTER_SHADER_DWORDS, SCATTER_SHA)
            }
            _ => {
                return Err(
                    "packed-grid copy/scatter launch is outside the captured profiles".into(),
                );
            }
        };
        if request.threads != [64, 1, 1]
            || request.initiator != 0x41
            || request.rsrc2
                != if matches!(program, Self::Clamp | Self::ScalarCopy) {
                    0x84
                } else {
                    0x184
                }
            || request.rsrc3 != 0
            || shader.len() != words * 4
            || Sha256::digest(shader).as_slice() != digest
        {
            return Err("packed-grid copy/scatter shader or resources differ from capture".into());
        }
        Ok(program)
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if base >= PAGE as u64 && bytes != 0 && base.is_multiple_of(alignment) => {
            Ok(base..end)
        }
        _ => Err("packed-grid copy/scatter address, alignment or extent is invalid".into()),
    }
}

fn exact(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access == Access::ReadOnly
        && span.guest_va == range.start
        && span.bytes.len() as u64 == range.end - range.start
    {
        return Ok(());
    }
    Err("packed-grid copy/scatter needs the exact ordered snapshot".into())
}

fn descriptor(
    [lo, hi, records, flags]: [u32; 4],
    stride: u32,
    permitted_records: Option<&[u32]>,
) -> Result<Range<u64>, String> {
    let expected_flags = if stride == 8 { RGBA16_UINT } else { R16_UINT };
    if hi >> 16 != stride
        || permitted_records.is_some_and(|values| !values.contains(&records))
        || flags != expected_flags
    {
        return Err("packed-grid copy/scatter V# differs from the measured UINT view".into());
    }
    checked_range(
        address([lo, hi & 0xffff]),
        u64::from(records) * u64::from(stride),
        u64::from(stride),
    )
}

fn window(allocation: &Range<u64>, bias: u32, bytes: usize) -> Result<Range<u64>, String> {
    let start = allocation.start + u64::from(bias) * 16;
    let end = start + bytes as u64;
    if end > allocation.end {
        return Err("packed-grid copy/scatter shader window exceeds its UINT descriptor".into());
    }
    Ok(start..end)
}

fn disjoint(ranges: &[&Range<u64>]) -> Result<(), String> {
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i]
            .iter()
            .any(|other| range.start < other.end && other.start < range.end)
        {
            return Err("packed-grid copy/scatter has an unverified resource overlap".into());
        }
    }
    Ok(())
}

fn plan(
    program: Program,
    request: &Request,
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    let (root_bytes, scalar_bytes) = match program {
        Program::Copy | Program::Clamp | Program::RowCopy => (COPY_SRT_BYTES, COPY_SCALAR_BYTES),
        Program::ScalarCopy => (COPY_SRT_BYTES, SCALAR_COPY_SCALAR_BYTES),
        Program::Scatter => (SCATTER_SRT_BYTES, SCATTER_SCALAR_BYTES),
    };
    let [lo, hi, ..] = request.user_data;
    let root = checked_range(address([lo, hi]), root_bytes as u64, 8)?;
    exact(srt, &root)?;
    let scalar_va = address(words(&srt.bytes[scalar_pointer(program, root_bytes)..]));
    let scalar = checked_range(scalar_va, scalar_bytes as u64, 4)?;
    exact(scalars, &scalar)?;

    if program == Program::Copy {
        let [dst, src, one, width, unused, pitch, slice, extra] = words(scalars.bytes);
        if [one, width, unused, pitch, slice, extra] != [1, 600, 1, 600, 0, 0] {
            return Err("packed-grid copy needs the measured 600-half source row".into());
        }
        let asset = descriptor(words(srt.bytes), 8, Some(&ASSET_PACKED_RECORDS))?;
        let arena = descriptor(words(&srt.bytes[0x10..]), 8, Some(&[ARENA_PACKED_RECORDS]))?;
        disjoint(&[&root, &scalar, &asset, &arena])?;
        return Ok(Views {
            inputs: vec![window(&asset, src, OUTPUT_BYTES)?],
            output: window(&arena, dst, OUTPUT_BYTES)?,
        });
    }
    if program == Program::Clamp {
        let [dst, pairs, src, _, _, _, low, high] = words(scalars.bytes);
        if [pairs, src, low, high] != [55, 0, 0, 0x3c00] {
            return Err(
                "packed-grid clamp differs from the measured source extent or FP16 interval".into(),
            );
        }
        let source = descriptor(words(&srt.bytes[8..]), 8, Some(&[0x2_0000]))?;
        let arena = descriptor(words(&srt.bytes[0x18..]), 8, Some(&[ARENA_PACKED_RECORDS]))?;
        disjoint(&[&root, &scalar, &source, &arena])?;
        // Each pair covers two eight-byte records. Prove the shader's shifted
        // lane indices fit before using the bounded byte windows.
        let records = pairs * 2;
        if dst
            .checked_mul(8)
            .and_then(|base| base.checked_add(4 * (records - 1)))
            .is_none()
        {
            return Err("packed-grid clamp destination index overflows".into());
        }
        let bytes = records as usize * 8;
        return Ok(Views {
            inputs: vec![window(&source, src, bytes)?],
            output: window(&arena, dst, bytes)?,
        });
    }
    if program == Program::ScalarCopy {
        let [dst_half, src_half, count] = words(scalars.bytes);
        let source_descriptor = words(srt.bytes);
        let destination_descriptor = words(&srt.bytes[0x10..]);
        if count != 1938 || source_descriptor != destination_descriptor {
            return Err("packed-grid scalar copy requires the captured 1938-half arena row".into());
        }
        let arena = descriptor(source_descriptor, 2, Some(&[0xc0_0000]))?;
        disjoint(&[&root, &scalar, &arena])?;
        // The shader reaches exactly count scalar halves, including two halves
        // of the final group of four. No destination padding is read or written.
        let bytes = u64::from(count) * 2;
        let resource = |offset| -> Result<Range<u64>, String> {
            let window = checked_range(arena.start + u64::from(offset) * 2, bytes, 2)?;
            if window.end > arena.end {
                return Err("packed-grid scalar copy exceeds its arena view".into());
            }
            Ok(window)
        };
        let input = resource(src_half)?;
        let output = resource(dst_half)?;
        disjoint(&[&input, &output])?;
        return Ok(Views {
            inputs: vec![input],
            output,
        });
    }
    if program == Program::RowCopy {
        let [dst, src, _, width, _, pitch, row, column] = words(scalars.bytes);
        if !(1..=256).contains(&width) {
            return Err("packed-grid row copy width exceeds the single wave".into());
        }
        // With one group, TGID_Y is zero and each lane copies up to four consecutive halves.
        let first_source = src
            .checked_mul(8)
            .and_then(|bias| bias.checked_add(pitch.checked_mul(row)?))
            .and_then(|bias| bias.checked_add(column));
        let row_window = |descriptor_words, first: Option<u32>| {
            let allocation = descriptor(descriptor_words, 2, None)?;
            let first = first.ok_or("packed-grid row copy shader index overflows")?;
            let start = allocation.start + u64::from(first) * 2;
            let end = start + u64::from(width) * 2;
            if end > allocation.end {
                return Err("packed-grid row copy exceeds its R16 descriptor".into());
            }
            Ok::<_, String>(start..end)
        };
        let source = row_window(words(srt.bytes), first_source)?;
        let output = row_window(words(&srt.bytes[0x10..]), dst.checked_mul(8))?;
        disjoint(&[&root, &scalar, &source, &output])?;
        return Ok(Views {
            inputs: vec![source],
            output,
        });
    }

    let [dst, src, lookup, pitch, width, mode] = words(scalars.bytes);
    if [pitch, width, mode] != [COLS as u32, COLS as u32, 0] {
        return Err("packed-grid scatter needs the captured three-column row mode".into());
    }
    let arena_words = words(srt.bytes);
    if arena_words != words(&srt.bytes[0x20..]) {
        return Err("packed-grid scatter requires matching arena descriptors".into());
    }
    let arena = descriptor(arena_words, 2, Some(&[ARENA_PACKED_RECORDS * 4]))?;
    let asset = descriptor(words(&srt.bytes[0x10..]), 2, Some(&[0x38d60, 0x38d80]))?;
    disjoint(&[&root, &scalar, &asset, &arena])?;
    let cells = request.groups[1] as usize * COLS;
    let source = window(&arena, src, cells * 2)?;
    let lookup = window(&asset, lookup, cells * 4)?;
    let output = window(&arena, dst, OUTPUT_BYTES)?;
    disjoint(&[&source, &output])?;
    Ok(Views {
        inputs: vec![source, lookup, output.clone()],
        output,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    plan(
        Program::authenticate(request, shader)?,
        request,
        srt,
        scalars,
    )
}

fn scatter_expected(source: &[u8], selectors: &[u8], preimage: &[u8]) -> Result<Vec<u8>, String> {
    let mut written = [false; TARGET_ROWS * COLS];
    let mut output = preimage.to_vec();
    for (i, (value, selector)) in source
        .chunks_exact(2)
        .zip(selectors.chunks_exact(4))
        .enumerate()
    {
        let [row] = words(selector);
        if row as usize >= TARGET_ROWS {
            return Err("packed-grid scatter selector exceeds the 200-row target".into());
        }
        let cell = row as usize * COLS + i % COLS;
        if written[cell] {
            return Err("packed-grid scatter has multiple writers for one target cell".into());
        }
        written[cell] = true;
        output[cell * 2..cell * 2 + 2].copy_from_slice(value);
    }
    Ok(output)
}

fn native_descriptor(va: u64, stride: u32, bytes: usize) -> [u32; 4] {
    [
        va as u32,
        (va >> 32) as u32 | stride << 16,
        bytes as u32 / stride,
        if stride == 8 { RGBA16_UINT } else { R16_UINT },
    ]
}

fn scalar_pointer(program: Program, root_bytes: usize) -> usize {
    if program == Program::Clamp {
        0
    } else {
        root_bytes - 8
    }
}

fn clamp_matches(source: &[u8], output: &[u8]) -> bool {
    source
        .chunks_exact(2)
        .zip(output.chunks_exact(2))
        .all(|(src, dst)| {
            let from = u16::from_le_bytes(src.try_into().unwrap());
            let to = u16::from_le_bytes(dst.try_into().unwrap());
            let magnitude = from & 0x7fff;
            if magnitude > 0x7c00 {
                // The captured packed min selects the upper bound for a NaN.
                to == 0x3c00
            } else if from == 0 || from & 0x8000 != 0 {
                to == 0
            } else {
                to == from.min(0x3c00)
            }
        })
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let program = Program::authenticate(request, shader)?;
    let views = plan(program, request, srt, scalars)?;
    if inputs.len() != views.inputs.len() {
        return Err("packed-grid copy/scatter needs all ordered snapshots".into());
    }
    for (&input, range) in inputs.iter().zip(&views.inputs) {
        exact(input, range)?;
    }

    let out_offset = PAGE * 3;
    let output_bytes = (views.output.end - views.output.start) as usize;
    let out_end = out_offset + output_bytes;
    let mut staged = vec![POISON; out_end + PAGE];
    staged[PAGE..PAGE + inputs[0].bytes.len()].copy_from_slice(inputs[0].bytes);
    let mut native_scalars = scalars.bytes.to_vec();
    let (expected, native_views, vgprs) = match program {
        Program::Copy => {
            native_scalars[..8].fill(0);
            (
                Some(inputs[0].bytes.to_vec()),
                vec![(PAGE, 8, OUTPUT_BYTES), (out_offset, 8, OUTPUT_BYTES)],
                3,
            )
        }
        Program::Clamp => {
            native_scalars[..4].fill(0);
            (
                None,
                vec![(PAGE, 8, output_bytes), (out_offset, 8, output_bytes)],
                3,
            )
        }
        Program::RowCopy | Program::ScalarCopy => {
            // Relocate the two exact windows and preserve the original active width.
            native_scalars[..8].fill(0);
            if program == Program::RowCopy {
                native_scalars[0x14..].fill(0);
            }
            (
                Some(inputs[0].bytes.to_vec()),
                vec![(PAGE, 2, output_bytes), (out_offset, 2, output_bytes)],
                8,
            )
        }
        Program::Scatter => {
            let [source, selectors, preimage] = inputs else {
                return Err("packed-grid scatter needs three exact snapshots".into());
            };
            let expected = scatter_expected(source.bytes, selectors.bytes, preimage.bytes)?;
            staged[2 * PAGE..2 * PAGE + selectors.bytes.len()].copy_from_slice(selectors.bytes);
            staged[out_offset..out_end].copy_from_slice(preimage.bytes);
            native_scalars[..12].fill(0);
            (
                Some(expected),
                vec![
                    (PAGE, 2, source.bytes.len()),
                    (2 * PAGE, 2, selectors.bytes.len()),
                    (out_offset, 2, OUTPUT_BYTES),
                ],
                4,
            )
        }
    };
    let lowered = guest_buffer_dispatch::lower_exact(shader, vgprs)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut memory = device.alloc(staged.len() as u64, DOMAIN_GTT)?;
    checked_range(memory.va, memory.size, 8)?;
    let mapped = memory.try_bytes()?;
    mapped.fill(POISON);
    mapped[..staged.len()].copy_from_slice(&staged);
    let mut scalar = device.alloc_initialized(&native_scalars, DOMAIN_GTT)?;
    checked_range(scalar.va, native_scalars.len() as u64, 4)?;
    let mut root = device.alloc(srt.bytes.len() as u64, DOMAIN_GTT)?;
    checked_range(root.va, srt.bytes.len() as u64, 8)?;
    let table = root.try_dwords()?;
    let first_view = if program == Program::Clamp { 2 } else { 0 };
    for (i, (offset, stride, bytes)) in native_views.into_iter().enumerate() {
        let descriptor = native_descriptor(memory.va + offset as u64, stride, bytes);
        let slot = first_view + i * 4;
        table[slot..slot + 4].copy_from_slice(&descriptor);
    }
    let slot = scalar_pointer(program, srt.bytes.len()) / 4;
    table[slot..slot + 2].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);
    let root_before = table[..srt.bytes.len() / 4].to_vec();
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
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
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &scalar, &memory],
        Duration::from_secs(2),
    );
    if context.query_reset_flags()? != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("native packed-grid copy/scatter did not complete cleanly".into());
    }
    let result = memory.try_bytes()?;
    if result[..out_offset] != staged[..out_offset]
        || result[out_end..].iter().any(|&byte| byte != POISON)
        || root.try_dwords()?[..root_before.len()] != root_before
        || scalar.try_bytes()?[..native_scalars.len()] != native_scalars
    {
        return Err("native packed-grid copy/scatter changed an input or guard".into());
    }
    let output = &result[out_offset..out_end];
    if !expected.as_deref().map_or_else(
        || clamp_matches(inputs[0].bytes, output),
        |expected| output == expected,
    ) {
        return Err("native packed-grid copy/scatter differs from the checked byte result".into());
    }
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes<const N: usize>(words: [u32; N]) -> Vec<u8> {
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn scatter_preserves_holes_and_rejects_out_of_bounds_or_duplicate_cells() {
        let preimage = [0xa5; OUTPUT_BYTES];
        let source = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let valid = bytes([199, 199, 199, 0, 0, 0]);
        let result = scatter_expected(&source, &valid, &preimage).unwrap();
        assert_eq!(&result[..6], &source[6..]);
        assert_eq!(&result[6..1194], &preimage[6..1194]);
        assert_eq!(&result[1194..], &source[..6]);
        assert!(scatter_expected(&source, &bytes([0, 0, 0, 0, 0, 0]), &preimage).is_err());
        assert!(scatter_expected(&source, &bytes([0x10000, 0, 0, 1, 1, 1]), &preimage).is_err());
    }
}
