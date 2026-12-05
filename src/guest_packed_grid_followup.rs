//! The captured packed-grid add, tail add and pointwise activation passes. The guest
//! UINT descriptors transport half floats as raw bits.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
use crate::guest_resources::{Access, GuestSpan};
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub use crate::guest_worklist::Request;

pub const ADD_SHADER_DWORDS: usize = 112;
pub const ADD_SRT_BYTES: usize = 0x48;
pub const ADD_SCALAR_BYTES: usize = 0x20;
pub const ACTIVATION_SHADER_DWORDS: usize = 84;
pub const ACTIVATION_SRT_BYTES: usize = 0x28;
pub const ACTIVATION_SCALAR_BYTES: usize = 0xc;
pub const TAIL_ADD_SHADER_DWORDS: usize = 36;
pub const TAIL_ADD_SRT_BYTES: usize = 0x28;
pub const TAIL_ADD_SCALAR_BYTES: usize = 0xc;

const TAIL_ADD_HALVES_PER_GROUP: u32 = 4 * 64;
const TAIL_ADD_LARGE_HALVES: u32 = 1932;

const ADD_SHA: [u8; 32] = [
    0xd3, 0x04, 0x74, 0xf6, 0xa5, 0x6c, 0xb6, 0x22, 0xde, 0x5a, 0x7a, 0x4a, 0x63, 0x82, 0xde, 0x52,
    0xa4, 0xc4, 0xd2, 0x82, 0x5a, 0xf4, 0xb1, 0xd7, 0xb6, 0xec, 0xc7, 0x05, 0x29, 0xe2, 0x59, 0xd5,
];
const ACTIVATION_SHA: [u8; 32] = [
    0xc3, 0x30, 0x17, 0x88, 0x86, 0xcb, 0xf4, 0xdc, 0x13, 0xb0, 0x33, 0x8a, 0xaf, 0x42, 0xdc, 0x8a,
    0x27, 0xa7, 0x1a, 0x82, 0x3d, 0x6c, 0x53, 0x5f, 0xdd, 0xe7, 0x58, 0xfb, 0x6b, 0xd3, 0xce, 0xa3,
];
const TAIL_ADD_SHA: [u8; 32] = [
    0x2f, 0x06, 0x79, 0x72, 0x01, 0x90, 0xa8, 0xd0, 0xe7, 0xc1, 0x3d, 0xe1, 0x9b, 0x8a, 0xe4, 0xc6,
    0x37, 0x42, 0x59, 0x79, 0x2f, 0x80, 0x59, 0x31, 0xca, 0x90, 0xcd, 0x82, 0xcc, 0x4e, 0x4d, 0xc8,
];
const VA_LIMIT: u64 = 1 << 48;
const RGBA16_UINT: u32 = 0x0004_5fac;
const R16_UINT: u32 = 0x0000_b204;
const ARENA_RECORDS: u32 = 0x30_0000;
const ASSET_RECORDS: u32 = 0xe360;
const SMALL_ASSET_RECORDS: u32 = 0xe358;
const ELEMENT_BYTES: u64 = 8;
const GRID_HEIGHT: u32 = 50;
const SMALL_GRID_WIDTH: u32 = 32;
const SMALL_GRID_HEIGHTS: [u32; 13] = [9, 10, 13, 15, 17, 18, 19, 20, 21, 24, 27, 28, 30];
const GUARD_BYTES: usize = 4096;
const POISON: u8 = 0xa5;
const SCALAR_OFFSET: usize = 0x100;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// Add takes the matrix followed by the ordered broadcast row.
    /// Activation takes the ordered preimage, exactly the same range as its output.
    /// Tail add takes the source followed by the ordered destination preimage.
    pub inputs: Vec<Range<u64>>,
    pub output: Range<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    Add,
    Activation,
    TailAdd,
}

impl Program {
    fn for_launch(request: &Request, shader: &[u8]) -> Result<Self, String> {
        let shape = (request.groups, request.threads, request.rsrc2);
        let (program, sha) = match shape {
            ([1, 1 | 2, 1], [32, 32, 1], 0x984) if shader.len() == ADD_SHADER_DWORDS * 4 => {
                (Self::Add, ADD_SHA)
            }
            ([2..=4 | 25, 1, 1], [64, 1, 1], 0x84)
                if shader.len() == ACTIVATION_SHADER_DWORDS * 4 =>
            {
                (Self::Activation, ACTIVATION_SHA)
            }
            ([1 | 8, 1, 1], [64, 1, 1], 0x84) if shader.len() == TAIL_ADD_SHADER_DWORDS * 4 => {
                (Self::TailAdd, TAIL_ADD_SHA)
            }
            _ => {
                return Err("packed-grid follow-up launch is outside the captured profiles".into());
            }
        };
        if request.initiator != 0x41
            || request.rsrc1 != 0x402c_0041
            || request.rsrc3 != 0
            || Sha256::digest(shader).as_slice() != sha
        {
            return Err("packed-grid follow-up shader or resources differ from capture".into());
        }
        Ok(program)
    }

    fn scalar_pointer(self) -> usize {
        match self {
            Self::Add => 0x40,
            Self::Activation => 0,
            Self::TailAdd => 0x20,
        }
    }

    fn vgprs(self) -> u32 {
        match self {
            Self::Add | Self::Activation => 6,
            Self::TailAdd => 5,
        }
    }
}

fn dwords<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|index| {
        let at = offset + index * 4;
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    })
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address.checked_add(bytes).filter(|&end| end <= VA_LIMIT);
    if let Some(end) = end
        && address != 0
        && address.is_multiple_of(alignment)
    {
        return Ok(address..end);
    }
    Err("packed-grid follow-up address or extent is invalid".into())
}

pub(crate) fn exact(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err("packed-grid follow-up requires the exact checked snapshot".into());
    }
    Ok(())
}

fn buffer(
    [lo, hi, count, flags]: [u32; 4],
    records: Option<u32>,
    stride: u32,
    format: u32,
) -> Result<Range<u64>, String> {
    if hi >> 16 != stride || count == 0 || records.is_some_and(|n| count != n) || flags != format {
        return Err("packed-grid follow-up V# differs from the measured UINT view".into());
    }
    checked_range(
        address([lo, hi & 0xffff]),
        u64::from(count) * u64::from(stride),
        u64::from(stride),
    )
}

fn element_range(view: &Range<u64>, first: u64, count: u64) -> Result<Range<u64>, String> {
    let begin = view.start + first * ELEMENT_BYTES;
    let end = begin + count * ELEMENT_BYTES;
    if end > view.end {
        return Err("packed-grid follow-up index exceeds its original V# range".into());
    }
    Ok(begin..end)
}

fn disjoint(ranges: &[&Range<u64>]) -> Result<(), String> {
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|other| range.start < other.end && other.start < range.end)
        {
            return Err("packed-grid follow-up has an unverified allocation alias".into());
        }
    }
    Ok(())
}

fn add_views(
    srt: &[u8],
    scalars: &[u8],
    root: &Range<u64>,
    scalar: &Range<u64>,
) -> Result<Views, String> {
    let [
        dst,
        asset_start,
        broadcast,
        width,
        height,
        asset_pitch,
        broadcast_pitch,
        scalar_branch,
    ] = dwords::<8>(scalars, 0);
    let small_grid = width == SMALL_GRID_WIDTH && SMALL_GRID_HEIGHTS.contains(&height);
    if !((width == 128 && height == GRID_HEIGHT) || small_grid)
        || [asset_pitch, broadcast_pitch, scalar_branch] != [2, 0, 0]
        || [dst, asset_start, broadcast]
            .iter()
            .any(|index| index % 4 != 0)
    {
        return Err("packed-grid addition needs the captured matrix and row broadcast".into());
    }
    let packed_asset = dwords::<4>(srt, 0x10);
    let records = packed_asset[2];
    if !matches!(records, ASSET_RECORDS | SMALL_ASSET_RECORDS | ARENA_RECORDS)
        || (small_grid && records != ARENA_RECORDS)
    {
        return Err(
            "packed-grid addition asset capacity differs from the measured UINT views".into(),
        );
    }
    let scalar_asset = buffer(dwords(srt, 0), Some(records * 4), 2, R16_UINT)?;
    let asset = buffer(packed_asset, Some(records), 8, RGBA16_UINT)?;
    let arena_input = dwords(srt, 0x20);
    let arena_output = dwords(srt, 0x30);
    let arena = buffer(arena_input, Some(ARENA_RECORDS), 8, RGBA16_UINT)?;
    if scalar_asset != asset || arena_input != arena_output {
        return Err("packed-grid addition has incompatible aliased UINT views".into());
    }
    if records == ARENA_RECORDS {
        if packed_asset != arena_input {
            return Err(
                "packed-grid addition requires matching descriptors for the shared arena".into(),
            );
        }
        disjoint(&[root, scalar, &arena])?;
    } else {
        disjoint(&[root, scalar, &asset, &arena])?;
    }

    // One thread owns one packed record of four halves. The measured mode
    // broadcasts a single row and writes a separate contiguous matrix.
    let row_records = u64::from(width / 4);
    let matrix_records = row_records * u64::from(height);
    let matrix = element_range(&asset, u64::from(asset_start / 4), matrix_records)?;
    let row = element_range(&arena, u64::from(broadcast / 4), row_records)?;
    let output = element_range(&arena, u64::from(dst / 4), matrix_records)?;
    disjoint(&[&matrix, &row, &output])?;
    Ok(Views {
        inputs: vec![matrix, row],
        output,
    })
}

fn activation_views(
    srt: &[u8],
    scalars: &[u8],
    root: &Range<u64>,
    scalar: &Range<u64>,
) -> Result<Views, String> {
    let [dst, count, src] = dwords::<3>(scalars, 0);
    let input = dwords(srt, 8);
    let output = dwords(srt, 0x18);
    let arena = buffer(input, Some(ARENA_RECORDS), 8, RGBA16_UINT)?;
    let small_grid = count.is_multiple_of(4) && SMALL_GRID_HEIGHTS.contains(&(count / 4));
    if dst != src || input != output || (count != 800 && !small_grid) {
        return Err("packed-grid activation needs the measured pointwise in-place update".into());
    }
    disjoint(&[root, scalar, &arena])?;
    // The shader derives both addresses from the same affine lane index, has no other reads,
    // and waits for its own load before writing that record. No two lanes share a record.
    let output = element_range(&arena, u64::from(dst) * 2, u64::from(count) * 2)?;
    Ok(Views {
        inputs: vec![output.clone()],
        output,
    })
}

fn tail_add_views(
    srt: &[u8],
    scalars: &[u8],
    root: &Range<u64>,
    scalar: &Range<u64>,
) -> Result<Views, String> {
    let [dst_half, src_half, limit] = dwords::<3>(scalars, 0);
    let large = limit == TAIL_ADD_LARGE_HALVES;
    if !large && !(1..=TAIL_ADD_HALVES_PER_GROUP).contains(&limit) {
        return Err("packed-grid tail addition requires a measured packed extent".into());
    }
    let records = limit.div_ceil(4);
    let last_half = (records - 1) * 4;
    if dst_half.checked_add(last_half).is_none() || src_half.checked_add(last_half).is_none() {
        return Err("packed-grid tail addition index wraps before its record shift".into());
    }
    let source_descriptor = dwords(srt, 0);
    let destination_descriptor = dwords(srt, 0x10);
    if large && (source_descriptor != destination_descriptor || (dst_half | src_half) & 3 != 0) {
        return Err("large packed-grid tail add needs aligned windows in the same arena".into());
    }
    let arena_records = large.then_some(ARENA_RECORDS);
    let source_view = buffer(source_descriptor, arena_records, 8, RGBA16_UINT)?;
    let destination_view = buffer(destination_descriptor, arena_records, 8, RGBA16_UINT)?;
    disjoint(&[root, scalar, &source_view])?;
    disjoint(&[root, scalar, &destination_view])?;

    // Each active lane performs a full 4-half load and store. The shader shifts
    // after adding the bias, so any low two bits in the bias round down.
    let source = element_range(&source_view, u64::from(src_half / 4), u64::from(records))?;
    let output = element_range(
        &destination_view,
        u64::from(dst_half / 4),
        u64::from(records),
    )?;
    disjoint(&[&source, &output])?;
    Ok(Views {
        inputs: vec![source, output.clone()],
        output,
    })
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<(Program, Views), String> {
    let program = Program::for_launch(request, shader)?;
    let (srt_bytes, scalar_bytes) = match program {
        Program::Add => (ADD_SRT_BYTES, ADD_SCALAR_BYTES),
        Program::Activation => (ACTIVATION_SRT_BYTES, ACTIVATION_SCALAR_BYTES),
        Program::TailAdd => (TAIL_ADD_SRT_BYTES, TAIL_ADD_SCALAR_BYTES),
    };
    let root = checked_range(
        address([request.user_data[0], request.user_data[1]]),
        srt_bytes as u64,
        8,
    )?;
    exact(srt, &root)?;
    let scalar = checked_range(
        address(dwords(srt.bytes, program.scalar_pointer())),
        scalar_bytes as u64,
        4,
    )?;
    exact(scalars, &scalar)?;
    let views = match program {
        Program::Add => add_views(srt.bytes, scalars.bytes, &root, &scalar)?,
        Program::Activation => activation_views(srt.bytes, scalars.bytes, &root, &scalar)?,
        Program::TailAdd => tail_add_views(srt.bytes, scalars.bytes, &root, &scalar)?,
    };
    let groups = match program {
        Program::Add => {
            let [width, height] = dwords::<2>(scalars.bytes, 12);
            [width.div_ceil(128), height.div_ceil(32), 1]
        }
        Program::Activation => [dwords::<1>(scalars.bytes, 4)[0].div_ceil(32), 1, 1],
        Program::TailAdd => [
            dwords::<1>(scalars.bytes, 8)[0].div_ceil(TAIL_ADD_HALVES_PER_GROUP),
            1,
            1,
        ],
    };
    if request.groups != groups {
        return Err("packed-grid follow-up launch does not cover the checked scalar extent".into());
    }
    Ok((program, views))
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, scalars)?.1)
}

fn put_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        let at = offset + 4 * index;
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
}

pub(crate) fn bind_buffer(root: &mut [u8], offset: usize, buffer: &Buffer<'_>, count: u64) {
    let va = buffer.va + GUARD_BYTES as u64;
    put_words(
        root,
        offset,
        &[
            va as u32,
            (8 << 16) | (va >> 32) as u32,
            count as u32,
            RGBA16_UINT,
        ],
    );
}

pub(crate) fn stage<'d>(
    device: &'d Device,
    bytes: usize,
    initial: Option<&[u8]>,
) -> Result<Buffer<'d>, String> {
    let mut buffer = device.alloc((2 * GUARD_BYTES + bytes) as u64, DOMAIN_GTT)?;
    checked_range(buffer.va, buffer.size, ELEMENT_BYTES)?;
    let data = buffer.try_bytes()?;
    data.fill(POISON);
    if let Some(initial) = initial {
        data[GUARD_BYTES..GUARD_BYTES + bytes].copy_from_slice(initial);
    }
    Ok(buffer)
}

pub(crate) fn readback<'a>(buffer: &'a mut Buffer<'_>, bytes: usize) -> Result<&'a [u8], String> {
    let data = buffer.try_bytes()?;
    let end = GUARD_BYTES + bytes;
    if data[..GUARD_BYTES]
        .iter()
        .chain(&data[end..])
        .any(|&byte| byte != POISON)
    {
        return Err("native packed-grid follow-up changed an allocation guard".into());
    }
    Ok(&data[GUARD_BYTES..end])
}

/// Submit the verified instruction stream and return the exact fenced writeback span.
/// Input slices are coherent snapshots of the requested ordered guest generations.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let (program, views) = plan(request, shader, srt, scalars)?;
    if inputs.len() != views.inputs.len() {
        return Err("packed-grid follow-up input count does not match its checked views".into());
    }
    for (span, range) in inputs.iter().zip(&views.inputs) {
        exact(*span, range)?;
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let lowered = guest_buffer_dispatch::lower_exact(shader, program.vgprs())?;
    let context = device.context()?;
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size, 256)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let output_bytes = (views.output.end - views.output.start) as usize;
    let output_records = output_bytes as u64 / ELEMENT_BYTES;
    let initial = match program {
        Program::Add => None,
        Program::Activation => Some(inputs[0].bytes),
        Program::TailAdd => Some(inputs[1].bytes),
    };
    let mut output = stage(device, output_bytes, initial)?;
    let mut reads = Vec::new();
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    checked_range(root.va, root.size, 8)?;
    let root_va = root.va;
    let scalar_va = root_va + SCALAR_OFFSET as u64;
    let memory = root.try_bytes()?;
    memory.fill(0);
    put_words(
        memory,
        program.scalar_pointer(),
        &[scalar_va as u32, (scalar_va >> 32) as u32],
    );
    match program {
        Program::Add => {
            for (slot, span) in [0x10, 0x20].into_iter().zip(inputs) {
                let input = stage(device, span.bytes.len(), Some(span.bytes))?;
                bind_buffer(
                    memory,
                    slot,
                    &input,
                    span.bytes.len() as u64 / ELEMENT_BYTES,
                );
                reads.push(input);
            }
            bind_buffer(memory, 0x30, &output, output_records);
            put_words(memory, SCALAR_OFFSET + 12, &dwords::<5>(scalars.bytes, 12));
        }
        Program::Activation => {
            bind_buffer(memory, 8, &output, output_records);
            bind_buffer(memory, 0x18, &output, output_records);
            put_words(memory, SCALAR_OFFSET + 4, &dwords::<1>(scalars.bytes, 4));
        }
        Program::TailAdd => {
            let source = stage(device, output_bytes, Some(inputs[0].bytes))?;
            bind_buffer(memory, 0, &source, output_records);
            bind_buffer(memory, 0x10, &output, output_records);
            // Both staged views start at their first reached record.
            put_words(memory, SCALAR_OFFSET + 8, &dwords::<1>(scalars.bytes, 8));
            reads.push(source);
        }
    }
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | pm4::rsrc1(lowered.vgprs, false) & 0x3f,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root_va as u32, (root_va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut retained = vec![&ib, &code, &root, &output];
    retained.extend(reads.iter());
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &retained, TIMEOUT);
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(completion?, Wait::TimedOut) {
        return Err("packed-grid follow-up submission did not complete cleanly".into());
    }
    for (buffer, span) in reads.iter_mut().zip(inputs) {
        if readback(buffer, span.bytes.len())? != span.bytes {
            return Err("native packed-grid follow-up changed a read-only input".into());
        }
    }
    Ok(readback(&mut output, output_bytes)?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: u64 = 0x10_4b2b_d7c8;
    const SCALAR: u64 = 0x10_4b2b_d810;
    const ARENA: u64 = 0xfb_98d5_0000;
    const ASSET: u64 = 0x804_67f8_0000;
    const ARENA_DESCRIPTOR: [u32; 4] = [0x98d50000, 0x0008_00fb, ARENA_RECORDS, RGBA16_UINT];

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn addition_bounds_broadcast_and_matrix_as_separate_runs() {
        let mut srt = [0; ADD_SRT_BYTES];
        put_words(
            &mut srt,
            0,
            &[
                0x67f80000,
                0x0002_0804,
                ASSET_RECORDS * 4,
                R16_UINT,
                0x67f80000,
                0x0008_0804,
                ASSET_RECORDS,
                RGBA16_UINT,
            ],
        );
        put_words(&mut srt, 0x20, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x30, &ARENA_DESCRIPTOR);
        let mut scalars = [0; ADD_SCALAR_BYTES];
        let root = ROOT..ROOT + ADD_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + ADD_SCALAR_BYTES as u64;
        for (dst, src) in [(0x260, 0), (0x3da0, 0x3b40)] {
            put_words(&mut scalars, 0, &[dst, 0x4f00, src, 128, 50, 2, 0, 0]);
            let views = add_views(&srt, &scalars, &root, &scalar).unwrap();
            assert_eq!(
                views.inputs,
                [
                    ASSET + 0x9e00..ASSET + 0xd000,
                    ARENA + 2 * u64::from(src)..ARENA + 2 * u64::from(src) + 256,
                ]
            );
            assert_eq!(
                views.output,
                ARENA + 2 * u64::from(dst)..ARENA + 2 * u64::from(dst) + 12800
            );
        }
        put_words(&mut scalars, 0, &[0x3b40]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
        put_words(&mut scalars, 0, &[0x3da0]);
        put_words(&mut scalars, 28, &[1]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
        put_words(&mut scalars, 28, &[0]);
        put_words(&mut srt, 0x3c, &[0x47fac]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn addition_qualifies_the_smaller_measured_alias_and_keeps_matrix_bounds() {
        let mut srt = [0; ADD_SRT_BYTES];
        let asset = 0x800_5870_0000;
        put_words(
            &mut srt,
            0,
            &[0x5870_0000, 0x0002_0800, SMALL_ASSET_RECORDS * 4, R16_UINT],
        );
        put_words(
            &mut srt,
            0x10,
            &[0x5870_0000, 0x0008_0800, SMALL_ASSET_RECORDS, RGBA16_UINT],
        );
        put_words(&mut srt, 0x20, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x30, &ARENA_DESCRIPTOR);
        let mut scalars = [0; ADD_SCALAR_BYTES];
        put_words(&mut scalars, 0, &[0x3da0, 0x4f00, 0x3b40, 128, 50, 2, 0, 0]);
        let root = ROOT..ROOT + ADD_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + ADD_SCALAR_BYTES as u64;
        let views = add_views(&srt, &scalars, &root, &scalar).unwrap();
        assert_eq!(
            views.inputs,
            [
                asset + 0x9e00..asset + 0xd000,
                ARENA + 0x7680..ARENA + 0x7780
            ]
        );
        assert_eq!(views.output, ARENA + 0x7b40..ARENA + 0xad40);

        put_words(&mut srt, 8, &[ASSET_RECORDS * 4]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
        put_words(&mut srt, 8, &[SMALL_ASSET_RECORDS * 4]);
        put_words(&mut scalars, 4, &[(SMALL_ASSET_RECORDS - 1600 + 1) * 4]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn addition_checks_all_touched_windows_when_descriptors_share_the_arena() {
        let mut srt = [0; ADD_SRT_BYTES];
        let scalar_view = [0x98d50000, 0x0002_00fb, ARENA_RECORDS * 4, R16_UINT];
        put_words(&mut srt, 0, &scalar_view);
        for slot in [0x10, 0x20, 0x30] {
            put_words(&mut srt, slot, &ARENA_DESCRIPTOR);
        }
        let mut scalars = [0; ADD_SCALAR_BYTES];
        let captured = [0x260, 0x1b60, 0x80, 128, 50, 2, 0, 0];
        put_words(&mut scalars, 0, &captured);
        let root = ROOT..ROOT + ADD_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + ADD_SCALAR_BYTES as u64;
        let views = add_views(&srt, &scalars, &root, &scalar).unwrap();
        assert_eq!(
            views.inputs,
            [ARENA + 0x36c0..ARENA + 0x68c0, ARENA + 0x100..ARENA + 0x200]
        );
        assert_eq!(views.output, ARENA + 0x4c0..ARENA + 0x36c0);
        for (word, overlapping_bias) in [(0, 0x1b60), (2, 0x1b60), (2, 0x260)] {
            let mut overlapping = captured;
            overlapping[word] = overlapping_bias;
            put_words(&mut scalars, 0, &overlapping);
            assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
        }
        put_words(&mut scalars, 0, &captured);
        put_words(&mut srt, 0, &[0x98d5_0008]);
        put_words(&mut srt, 0x10, &[0x98d5_0008]);
        assert!(add_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn activation_needs_identical_input_and_output_records() {
        let mut srt = [0; ACTIVATION_SRT_BYTES];
        put_words(&mut srt, 8, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x18, &ARENA_DESCRIPTOR);
        let root = ROOT..ROOT + ACTIVATION_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + ACTIVATION_SCALAR_BYTES as u64;
        let mut scalars = [0; ACTIVATION_SCALAR_BYTES];
        for offset in [0x4cu32, 0x7b4, 0x36c, 0xad4] {
            put_words(&mut scalars, 0, &[offset, 0x320, offset]);
            let views = activation_views(&srt, &scalars, &root, &scalar).unwrap();
            assert_eq!(views.output.start, ARENA + 16 * u64::from(offset));
            assert_eq!(views.inputs, [views.output.clone()]);
        }
        put_words(&mut scalars, 8, &[0x7b4]);
        assert!(activation_views(&srt, &scalars, &root, &scalar).is_err());
        put_words(&mut scalars, 0, &[ARENA_RECORDS, 0x320, ARENA_RECORDS]);
        assert!(activation_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn tail_add_captures_the_whole_last_record_and_ordered_destination() {
        let mut srt = [0; TAIL_ADD_SRT_BYTES];
        put_words(&mut srt, 0, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x10, &ARENA_DESCRIPTOR);
        let root = ROOT..ROOT + TAIL_ADD_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + TAIL_ADD_SCALAR_BYTES as u64;
        let mut scalars = [0; TAIL_ADD_SCALAR_BYTES];
        put_words(&mut scalars, 0, &[0x103, 0x201, 5]);
        let views = tail_add_views(&srt, &scalars, &root, &scalar).unwrap();
        assert_eq!(
            views.inputs,
            [ARENA + 0x400..ARENA + 0x410, ARENA + 0x200..ARENA + 0x210]
        );
        assert_eq!(views.output, views.inputs[1]);

        put_words(&mut scalars, 8, &[256]);
        let output = tail_add_views(&srt, &scalars, &root, &scalar)
            .unwrap()
            .output;
        assert_eq!(output.end - output.start, 512);
        put_words(&mut scalars, 8, &[257]);
        assert!(tail_add_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn tail_add_rejects_partial_or_aliased_records_and_unverified_formats() {
        let mut srt = [0; TAIL_ADD_SRT_BYTES];
        put_words(&mut srt, 0, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x10, &ARENA_DESCRIPTOR);
        let root = ROOT..ROOT + TAIL_ADD_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + TAIL_ADD_SCALAR_BYTES as u64;
        let mut scalars = [0; TAIL_ADD_SCALAR_BYTES];
        for values in [
            [0, 4, 5],                       // Adjacent lanes overlap across the two operands.
            [0, (ARENA_RECORDS - 1) * 4, 5], // The last source record exceeds the descriptor.
            [u32::MAX, 0x200, 5],            // The unshifted lane address wraps.
            [0, 0x200, 0],                   // Empty dispatch has no writable record.
        ] {
            put_words(&mut scalars, 0, &values);
            assert!(tail_add_views(&srt, &scalars, &root, &scalar).is_err());
        }
        put_words(&mut scalars, 0, &[0x100, 0x200, 5]);
        put_words(&mut srt, 0x1c, &[0x0004_7fac]);
        assert!(tail_add_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    fn width32_broadcast_and_activation_cover_only_the_checked_rows() {
        let mut add_srt = [0; ADD_SRT_BYTES];
        put_words(
            &mut add_srt,
            0,
            &[0x98d50000, 0x0002_00fb, ARENA_RECORDS * 4, R16_UINT],
        );
        for slot in [0x10, 0x20, 0x30] {
            put_words(&mut add_srt, slot, &ARENA_DESCRIPTOR);
        }
        let mut add_scalars = [0; ADD_SCALAR_BYTES];
        put_words(&mut add_scalars, 0, &[0x260, 0x8a0, 0x100, 32, 10, 2, 0, 0]);
        let views = add_views(
            &add_srt,
            &add_scalars,
            &(ROOT..ROOT + ADD_SRT_BYTES as u64),
            &(SCALAR..SCALAR + ADD_SCALAR_BYTES as u64),
        )
        .unwrap();
        assert_eq!(
            views.inputs,
            [ARENA + 0x1140..ARENA + 0x13c0, ARENA + 0x200..ARENA + 0x240]
        );
        assert_eq!(views.output, ARENA + 0x4c0..ARENA + 0x740);

        let mut srt = [0; ACTIVATION_SRT_BYTES];
        put_words(&mut srt, 8, &ARENA_DESCRIPTOR);
        put_words(&mut srt, 0x18, &ARENA_DESCRIPTOR);
        let root = ROOT..ROOT + ACTIVATION_SRT_BYTES as u64;
        let scalar = SCALAR..SCALAR + ACTIVATION_SCALAR_BYTES as u64;
        let mut scalars = [0; ACTIVATION_SCALAR_BYTES];
        put_words(&mut scalars, 0, &[0x4c, 40, 0x4c]);
        let activated = activation_views(&srt, &scalars, &root, &scalar).unwrap();
        assert_eq!(activated.output, views.output);
        assert_eq!(activated.inputs, [views.output]);
        put_words(&mut scalars, 4, &[41]);
        assert!(activation_views(&srt, &scalars, &root, &scalar).is_err());
    }

    #[test]
    #[ignore = "requires actual rejected packed-grid captures"]
    fn authentic_dispatches_validate_and_lower_without_instruction_changes() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_PACKED_FOLLOWUP_CAPTURE").unwrap(),
        );
        for (index, add) in [
            ("52", true),
            ("53", true),
            ("54", false),
            ("55", false),
            ("60", false),
            ("61", false),
        ] {
            let path = std::fs::read_dir(&root)
                .unwrap()
                .flatten()
                .find(|entry| {
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(&format!("compute-{index}-"))
                })
                .unwrap()
                .path();
            let manifest = std::fs::read_to_string(path.join("manifest.txt")).unwrap();
            let u0 = manifest
                .lines()
                .find_map(|line| line.strip_prefix("COMPUTE_USER_DATA_0 0x"))
                .unwrap();
            let root_va = (ROOT & !0xffffffff) | u64::from_str_radix(u0, 16).unwrap();
            let file_name = if add {
                "CS_98b2f905d8b3355a.bin"
            } else {
                "CS_1e4c18a0292b8c94.bin"
            };
            let shader = std::fs::read(path.join(file_name)).unwrap();
            let srt = std::fs::read(path.join("packed-grid-local-srt.bin")).unwrap();
            let scalars = std::fs::read(path.join("packed-grid-scalars.bin")).unwrap();
            let scalar_va = address(dwords(&srt, if add { 0x40 } else { 0 }));
            let request = Request {
                groups: if add { [1, 2, 1] } else { [25, 1, 1] },
                threads: if add { [32, 32, 1] } else { [64, 1, 1] },
                initiator: 0x41,
                rsrc1: 0x402c0041,
                rsrc2: if add { 0x984 } else { 0x84 },
                rsrc3: 0,
                user_data: [root_va as u32, (root_va >> 32) as u32, 0, 0, 0, 0],
            };
            let views = validate(
                &request,
                &shader,
                span(root_va, &srt),
                span(scalar_va, &scalars),
            )
            .unwrap();
            let begin = match index {
                "52" | "54" => 152,
                "53" | "55" => 3944,
                "60" => 1752,
                "61" => 5544,
                _ => unreachable!(),
            };
            assert_eq!(views.output, ARENA + 8 * begin..ARENA + 8 * (begin + 1600));
            let native = guest_buffer_dispatch::lower_exact(&shader, 6).unwrap();
            assert_eq!(native.code.len(), shader.len() / 4 + 16);
        }
    }
}
