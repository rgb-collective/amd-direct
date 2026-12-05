//! Native row gather for the captured 32-column packed-half grid.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch::lower_exact;
use crate::guest_resources::{Access, GuestSpan};
pub use crate::guest_worklist::Request;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 52;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;
pub const SRT_BYTES: usize = 0x38;
pub const SCALAR_BYTES: usize = 0x14;

const SHA256: [u8; 32] = [
    0x71, 0x9a, 0x18, 0x80, 0x63, 0x64, 0x6e, 0xa6, 0x8d, 0xfe, 0xaf, 0xf5, 0xe7, 0x6a, 0xd2, 0xb9,
    0x10, 0x63, 0x2e, 0xf9, 0x67, 0xbd, 0x54, 0x79, 0xa5, 0x88, 0xa5, 0x64, 0x40, 0xa0, 0x05, 0x5d,
];
const ROW_BYTES: usize = 64;
const MAP_RECORDS: u32 = 0x38d60;
const LIVE_MAP_RECORDS: u32 = 0x38d80;
const ARENA_RECORDS: u32 = 0x30_0000;
const R16_UINT: u32 = 0x0000_b204;
const RGBA16_UINT: u32 = 0x0004_5fac;
const POISON: u8 = 0xa7;
const GUARD_BYTES: usize = 4096;
const MAP_OFFSET: usize = GUARD_BYTES;
const SOURCE_OFFSET: usize = 2 * GUARD_BYTES;
const NARROW_MAPS: [(u32, u32); 11] = [
    (9, 0x42a4),
    (10, 0x42a8),
    (13, 0x42ac),
    (15, 0x42b0),
    (18, 0x42b4),
    (18, 0x42ba),
    (20, 0x42c0),
    (18, 0x42c6),
    (24, 0x42cc),
    (27, 0x42d2),
    (28, 0x42da),
];
const SMALL_ASSET_NARROW_MAPS: [(u32, u32); 11] = [
    (10, 0x42a4),
    (10, 0x42a8),
    (15, 0x42ac),
    (15, 0x42b0),
    (19, 0x42b4),
    (15, 0x42ba),
    (18, 0x42be),
    (17, 0x42c4),
    (21, 0x42ca),
    (30, 0x42d0),
    (30, 0x42d8),
];

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// Static row selectors followed by the ordered input matrix.
    pub inputs: Vec<Range<u64>>,
    pub output: Range<u64>,
}

fn words<const N: usize>(data: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(size as u64).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if base >= 4096 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err("packed-grid gather address or size is invalid".into()),
    }
}

fn exact(snapshot: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if snapshot.access != Access::ReadOnly
        || snapshot.guest_va != range.start
        || snapshot.bytes.len() as u64 != range.end - range.start
    {
        return Err("packed-grid gather needs the exact ordered snapshot".into());
    }
    Ok(())
}

fn descriptor(
    [lo, hi, count, control]: [u32; 4],
    records: u32,
    stride: u32,
    flags: u32,
) -> Result<Range<u64>, String> {
    if (hi >> 16, count, control) != (stride, records, flags) {
        return Err("packed-grid gather UINT descriptor differs from the captures".into());
    }
    checked_range(
        address(lo, hi & 0xffff),
        (count * stride) as usize,
        u64::from(stride),
    )
}

fn payload(allocation: &Range<u64>, bias: u32, bytes: usize) -> Result<Range<u64>, String> {
    // Each bias denotes eight half elements. The checked descriptor capacity
    // is small enough to rule out wrapping of the corresponding ISA addresses.
    let start = allocation.start + 16 * u64::from(bias);
    let range = checked_range(start, bytes, 2)?;
    if range.end > allocation.end {
        return Err("packed-grid gather window exceeds its UINT descriptor".into());
    }
    Ok(range)
}

fn plan(request: &Request, srt: GuestSpan<'_>, scalars: GuestSpan<'_>) -> Result<Views, String> {
    let [groups_x, output_rows, groups_z] = request.groups;
    if [groups_x, groups_z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0080, 0x184, 0]
    {
        return Err("packed-grid gather launch differs from the captured wave64 dispatch".into());
    }
    let [lo, hi, ..] = request.user_data;
    let root = checked_range(address(lo, hi), SRT_BYTES, 8)?;
    exact(srt, &root)?;
    let [lo, hi] = words(&srt.bytes[0x30..]);
    let scalar = checked_range(address(lo, hi), SCALAR_BYTES, 4)?;
    exact(scalars, &scalar)?;
    let [output_bias, source_bias, map_bias, source_rows, width] = words(scalars.bytes);
    let map_descriptor = words::<4>(srt.bytes);
    let map_records = map_descriptor[2];
    let expanded = output_rows == 200
        && source_rows == 50
        && matches!(map_records, MAP_RECORDS | LIVE_MAP_RECORDS)
        && matches!(map_bias, 0x38e0 | 0x3c32);
    let narrow = source_rows == 200
        && match map_records {
            MAP_RECORDS => SMALL_ASSET_NARROW_MAPS.contains(&(output_rows, map_bias)),
            LIVE_MAP_RECORDS => NARROW_MAPS.contains(&(output_rows, map_bias)),
            _ => false,
        };
    if width != 32 || !(expanded || narrow) {
        return Err("packed-grid gather scalars differ from the captured row shape".into());
    }
    let map = descriptor(map_descriptor, map_records, 2, R16_UINT)?;
    let source_descriptor = words::<4>(&srt.bytes[0x10..]);
    if source_descriptor != words::<4>(&srt.bytes[0x20..]) {
        return Err("packed-grid gather source and output must share their measured arena".into());
    }
    let arena = descriptor(source_descriptor, ARENA_RECORDS, 8, RGBA16_UINT)?;
    let regions = [&root, &scalar, &map, &arena];
    for (i, &region) in regions.iter().enumerate() {
        if regions[..i]
            .iter()
            .any(|other| other.start < region.end && region.start < other.end)
        {
            return Err("packed-grid gather allocations alias".into());
        }
    }
    let source = payload(&arena, source_bias, source_rows as usize * ROW_BYTES)?;
    let output = payload(&arena, output_bias, output_rows as usize * ROW_BYTES)?;
    if source.start < output.end && output.start < source.end {
        return Err("packed-grid gather requires disjoint source and output spans".into());
    }
    Ok(Views {
        inputs: vec![payload(&map, map_bias, output_rows as usize * 4)?, source],
        output,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("packed-grid gather shader differs from the audited capture".into());
    }
    plan(request, srt, scalars)
}

fn row_indices(map: &[u8], source_rows: usize) -> Result<Vec<usize>, String> {
    map.chunks_exact(4)
        .map(|word| {
            let index = u32::from_le_bytes(word.try_into().unwrap()) as usize;
            if index >= source_rows {
                return Err("packed-grid gather selector exceeds the checked source rows".into());
            }
            Ok(index)
        })
        .collect()
}

fn native_descriptor(va: u64, stride: u32, bytes: usize, flags: u32) -> [u32; 4] {
    [
        va as u32,
        (va >> 32) as u32 | stride << 16,
        bytes as u32 / stride,
        flags,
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
    let views = validate(request, shader, srt, scalars)?;
    let [map, source] = inputs else {
        return Err("packed-grid gather needs its row map and ordered source matrix".into());
    };
    for (&span, range) in inputs.iter().zip(&views.inputs) {
        exact(span, range)?;
    }
    let indices = row_indices(map.bytes, source.bytes.len() / ROW_BYTES)?;
    let lowered = lower_exact(shader, 4)?;
    if lowered.code.len() != 68 || lowered.branches != 1 {
        return Err("packed-grid gather lowering differs from the audited GFX1036 program".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let output_bytes = (views.output.end - views.output.start) as usize;
    let source_end = SOURCE_OFFSET + source.bytes.len();
    let output_offset = source_end.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
    let output_end = output_offset + output_bytes;
    let mut initial = vec![POISON; output_end + GUARD_BYTES];
    initial[MAP_OFFSET..MAP_OFFSET + map.bytes.len()].copy_from_slice(map.bytes);
    initial[SOURCE_OFFSET..source_end].copy_from_slice(source.bytes);
    let mut storage = device.alloc(initial.len() as u64, DOMAIN_GTT)?;
    checked_range(storage.va, storage.size as usize, 8)?;
    storage.try_bytes()?.fill(POISON);
    storage.try_bytes()?[..initial.len()].copy_from_slice(&initial);
    // Zero the three address biases, retaining the captured dimensions.
    let mut native_scalars = [0; SCALAR_BYTES];
    native_scalars[12..].copy_from_slice(&scalars.bytes[12..]);
    let scalar = device.alloc_initialized(&native_scalars, DOMAIN_GTT)?;
    checked_range(scalar.va, SCALAR_BYTES, 4)?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    checked_range(root.va, SRT_BYTES, 8)?;
    let table = root.try_dwords()?;
    table[0..4].copy_from_slice(&native_descriptor(
        storage.va + MAP_OFFSET as u64,
        2,
        map.bytes.len(),
        R16_UINT,
    ));
    for (slot, offset, bytes) in [
        (4, SOURCE_OFFSET, source.bytes.len()),
        (8, output_offset, output_bytes),
    ] {
        table[slot..slot + 4].copy_from_slice(&native_descriptor(
            storage.va + offset as u64,
            8,
            bytes,
            RGBA16_UINT,
        ));
    }
    table[12..14].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size as usize, 256)?;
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
        &[&ib, &code, &root, &scalar, &storage],
        Duration::from_secs(2),
    );
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("native packed-grid gather did not complete cleanly".into());
    }
    let result = storage.try_bytes()?;
    if result[..output_offset] != initial[..output_offset]
        || result[output_end..].iter().any(|&byte| byte != POISON)
    {
        return Err("native packed-grid gather changed an input or allocation guard".into());
    }
    let output = &result[output_offset..output_end];
    if output
        .chunks_exact(ROW_BYTES)
        .zip(indices)
        .any(|(row, index)| row != &source.bytes[index * ROW_BYTES..(index + 1) * ROW_BYTES])
    {
        return Err("native packed-grid gather differs from the checked source rows".into());
    }
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_indices_are_full_little_endian_dwords() {
        let mut bytes = [0; 800];
        bytes[796] = 49;
        assert_eq!(row_indices(&bytes, 50).unwrap()[199], 49);
        bytes[798] = 1;
        assert!(row_indices(&bytes, 50).is_err());
        assert_eq!(row_indices(&199u32.to_le_bytes(), 200).unwrap(), [199]);
        assert!(row_indices(&200u32.to_le_bytes(), 200).is_err());
    }
}
