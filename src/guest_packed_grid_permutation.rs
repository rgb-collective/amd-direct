//! Native 139A permutation and three-column gather of captured R16 grids.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch::lower_exact;
use crate::guest_resources::{Access, GuestSpan};
pub use crate::guest_worklist::Request;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 336;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;
pub const SRT_BYTES: usize = 0x38;
pub const SCALAR_BYTES: usize = 0x1c;

const SHA256: [u8; 32] = [
    0x03, 0xac, 0xfe, 0x9c, 0xa5, 0x89, 0xa2, 0xdc, 0x56, 0x1c, 0xa0, 0xe8, 0xdb, 0x6a, 0x83, 0xcb,
    0x7f, 0x4b, 0xeb, 0x14, 0xc0, 0x6a, 0x27, 0xb4, 0x02, 0xb4, 0x7e, 0xb4, 0x17, 0xd0, 0xd6, 0x22,
];
const SCALAR_ELEMENTS: usize = 437;
const EXTERNAL_SCALAR_ELEMENTS: usize = 0x3c66;
const ARENA_RECORDS: u32 = 0xc0_0000;
const R16_UINT: u32 = 0xb204;
const GUARD_BYTES: usize = 4096;
const POISON: u8 = 0xa7;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// The checked little-endian selector table and ordered input values.
    pub inputs: Vec<Range<u64>>,
    pub output: Range<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    ScalarPermutation,
    ExternalScalarPermutation,
    Gather200,
    Gather1161,
}

impl Profile {
    fn from_scalars(groups: [u32; 3], scalars: [u32; 7]) -> Result<Self, String> {
        match (groups, scalars) {
            ([7, 1, 1], [_, _, 0, 1, 437, 437, 1]) => Ok(Self::ScalarPermutation),
            ([242, 1, 1], [0, 0, 0x6e, 1, 0x3c66, 0x3c66, 1]) => {
                Ok(Self::ExternalScalarPermutation)
            }
            ([19, 1, 1], [_, _, _, 200, 3, 1160, 0]) => Ok(Self::Gather200),
            ([21, 1, 1], [_, _, _, 1161, 3, 1287, 0]) => Ok(Self::Gather1161),
            _ => Err("packed-grid permutation scalar shape or launch is unmeasured".into()),
        }
    }

    fn source_rows(self) -> usize {
        match self {
            Self::ScalarPermutation => SCALAR_ELEMENTS,
            Self::ExternalScalarPermutation => EXTERNAL_SCALAR_ELEMENTS,
            Self::Gather200 => 200,
            Self::Gather1161 => 1161,
        }
    }

    fn output_rows(self) -> usize {
        match self {
            Self::ScalarPermutation => SCALAR_ELEMENTS,
            Self::ExternalScalarPermutation => EXTERNAL_SCALAR_ELEMENTS,
            Self::Gather200 => 1160,
            Self::Gather1161 => 1287,
        }
    }

    fn row_bytes(self) -> usize {
        match self {
            Self::ScalarPermutation | Self::ExternalScalarPermutation => 2,
            Self::Gather200 | Self::Gather1161 => 6,
        }
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes as u64).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if base >= 4096 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err("packed-grid permutation range has an invalid address or alignment".into()),
    }
}

fn exact(span: GuestSpan<'_>, expected: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected.start
        || span.bytes.len() as u64 != expected.end - expected.start
    {
        return Err("packed-grid permutation requires the exact checked snapshot".into());
    }
    Ok(())
}

fn r16([lo, hi, records, control]: [u32; 4]) -> Result<Range<u64>, String> {
    if hi >> 16 != 2 || records == 0 || control != R16_UINT {
        return Err("packed-grid permutation requires the measured R16_UINT views".into());
    }
    range(address(lo, hi & 0xffff), records as usize * 2, 2)
}

fn payload(view: &Range<u64>, bias: u32, bytes: usize) -> Result<Range<u64>, String> {
    // The shader forms a u32 half-element bias, multiplied by eight.
    let offset = 16 * u64::from(bias);
    let start = view.start + offset;
    let end = start + bytes as u64;
    if end > view.end || (offset + bytes as u64) / 2 > 1 << 32 {
        return Err("packed-grid permutation window exceeds its UINT descriptor".into());
    }
    Ok(start..end)
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<(Profile, Views), String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("packed-grid permutation shader differs from the audited capture".into());
    }
    if request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00c1, 0x184, 0]
    {
        return Err("packed-grid permutation launch differs from the captured dispatch".into());
    }
    let [lo, hi, ..] = request.user_data;
    let root = range(address(lo, hi), SRT_BYTES, 8)?;
    exact(srt, &root)?;
    let [lo, hi] = words(&srt.bytes[0x30..]);
    let scalar = range(address(lo, hi), SCALAR_BYTES, 4)?;
    exact(scalars, &scalar)?;
    let values = words(scalars.bytes);
    let [output_bias, source_bias, map_bias, _, _, _, _] = values;
    let profile = Profile::from_scalars(request.groups, values)?;

    let source_descriptor = words::<4>(srt.bytes);
    let map_descriptor = words::<4>(&srt.bytes[0x10..]);
    let output_descriptor = words::<4>(&srt.bytes[0x20..]);
    let map_capacity = match profile {
        Profile::ScalarPermutation => matches!(map_descriptor[2], 0x22_aec0 | 0x24_33a8),
        Profile::ExternalScalarPermutation => map_descriptor[2] == 0x24_33a8,
        Profile::Gather200 | Profile::Gather1161 => {
            matches!(map_descriptor[2], 0x3_8d60 | 0x3_8d80)
        }
    };
    let output_shape = match profile {
        Profile::ScalarPermutation | Profile::Gather200 => output_descriptor == source_descriptor,
        Profile::ExternalScalarPermutation | Profile::Gather1161 => {
            output_descriptor[2] == 0x8_2000
        }
    };
    if source_descriptor[2] != ARENA_RECORDS || !map_capacity || !output_shape {
        return Err(
            "packed-grid permutation arena or selector capacity differs from the captures".into(),
        );
    }
    let source_view = r16(source_descriptor)?;
    let map = r16(map_descriptor)?;
    let output_view = r16(output_descriptor)?;
    let mut regions = vec![&root, &scalar, &map, &source_view];
    if matches!(
        profile,
        Profile::ExternalScalarPermutation | Profile::Gather1161
    ) {
        regions.push(&output_view);
    }
    for (i, region) in regions.iter().enumerate() {
        if regions[..i].iter().any(|other| overlaps(other, region)) {
            return Err("packed-grid permutation allocations alias".into());
        }
    }
    let source = payload(
        &source_view,
        source_bias,
        profile.source_rows() * profile.row_bytes(),
    )?;
    let output = payload(
        &output_view,
        output_bias,
        profile.output_rows() * profile.row_bytes(),
    )?;
    if overlaps(&source, &output) {
        return Err("packed-grid permutation source and writable rows overlap".into());
    }
    // The archived scalar branch has a six-byte gap between its 874-byte windows.
    if profile == Profile::ScalarPermutation && output.start.checked_sub(source.start) != Some(880)
    {
        return Err(
            "packed-grid permutation source and output differ from captured spacing".into(),
        );
    }
    let selectors = payload(&map, map_bias, profile.output_rows() * 4)?;
    Ok((
        profile,
        Views {
            inputs: vec![selectors, source],
            output,
        },
    ))
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, scalars)?.1)
}

fn indices(map: &[u8], profile: Profile) -> Result<Vec<usize>, String> {
    if map.len() != 4 * profile.output_rows() {
        return Err("packed-grid permutation selector snapshot has the wrong length".into());
    }
    // Both admitted branches mask map reads to tid < output_rows and
    // compose a full UINT32 index from two R16 loads. Enforce the source
    // extent before binding those indices for native execution.
    map.chunks_exact(4)
        .map(|bytes| {
            let index = u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
            if index >= profile.source_rows() {
                return Err("packed-grid permutation selector exceeds the exact input".into());
            }
            Ok(index)
        })
        .collect()
}

fn native_descriptor(va: u64, bytes: usize) -> [u32; 4] {
    [
        va as u32,
        (va >> 32) as u32 | 2 << 16,
        (bytes / 2) as u32,
        R16_UINT,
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
    let (profile, views) = plan(request, shader, srt, scalars)?;
    let [map, source] = inputs else {
        return Err("packed-grid permutation needs its selector and source payloads".into());
    };
    for (&span, expected) in inputs.iter().zip(&views.inputs) {
        exact(span, expected)?;
    }
    let indices = indices(map.bytes, profile)?;
    let lowered = lower_exact(shader, 8)?;
    if lowered.code.len() != 352 || lowered.branches != 26 {
        return Err(
            "packed-grid permutation lowering differs from its audited GFX1036 program".into(),
        );
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let output_bytes = profile.output_rows() * profile.row_bytes();
    let source_offset = GUARD_BYTES;
    let source_end = source_offset + source.bytes.len();
    let map_offset = source_end.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
    let map_end = map_offset + map.bytes.len();
    let output_offset = map_end.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
    let output_end = output_offset + output_bytes;
    let mut initial = vec![POISON; output_end + GUARD_BYTES];
    initial[source_offset..source_end].copy_from_slice(source.bytes);
    initial[map_offset..map_end].copy_from_slice(map.bytes);
    let mut storage = device.alloc(initial.len() as u64, DOMAIN_GTT)?;
    range(storage.va, storage.size as usize, 8)?;
    let mapped = storage.try_bytes()?;
    mapped.fill(POISON);
    mapped[..initial.len()].copy_from_slice(&initial);
    let mut native_scalars = [0; SCALAR_BYTES];
    native_scalars[12..].copy_from_slice(&scalars.bytes[12..]);
    let scalar = device.alloc_initialized(&native_scalars, DOMAIN_GTT)?;
    range(scalar.va, SCALAR_BYTES, 4)?;
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    range(root.va, SRT_BYTES, 8)?;
    let table = root.try_dwords()?;
    for (slot, offset, bytes) in [
        (0, source_offset, source.bytes.len()),
        (4, map_offset, map.bytes.len()),
        (8, output_offset, output_bytes),
    ] {
        table[slot..slot + 4]
            .copy_from_slice(&native_descriptor(storage.va + offset as u64, bytes));
    }
    table[12..14].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    range(code.va, code.size as usize, 256)?;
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
        return Err("native packed-grid permutation did not complete cleanly".into());
    }
    let result = storage.try_bytes()?;
    if result[..output_offset] != initial[..output_offset]
        || result[output_end..].iter().any(|&byte| byte != POISON)
    {
        return Err("native packed-grid permutation changed an input or allocation guard".into());
    }
    let row_bytes = profile.row_bytes();
    let output = &result[output_offset..output_end];
    if output
        .chunks_exact(row_bytes)
        .zip(indices)
        .any(|(value, index)| value != &source.bytes[index * row_bytes..(index + 1) * row_bytes])
    {
        return Err(
            "native packed-grid permutation differs from the selected source values".into(),
        );
    }
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_check_both_selector_halves() {
        for profile in [
            Profile::ScalarPermutation,
            Profile::ExternalScalarPermutation,
            Profile::Gather200,
            Profile::Gather1161,
        ] {
            let last = profile.source_rows() as u32 - 1;
            let mut map = last.to_le_bytes().repeat(profile.output_rows());
            assert_eq!(
                indices(&map, profile).unwrap(),
                vec![last as usize; profile.output_rows()]
            );
            map[..4].copy_from_slice(&(last + 1).to_le_bytes());
            assert!(indices(&map, profile).is_err());
            map[..4].copy_from_slice(&[1, 0, 1, 0]);
            assert!(indices(&map, profile).is_err());
            assert!(indices(&map[..map.len() - 1], profile).is_err());
        }
    }

    #[test]
    fn only_captured_modes_and_dispatch_geometry() {
        let external = [0, 0, 0x6e, 1, 0x3c66, 0x3c66, 1];
        assert_eq!(
            Profile::from_scalars([242, 1, 1], external),
            Ok(Profile::ExternalScalarPermutation)
        );
        assert!(Profile::from_scalars([241, 1, 1], external).is_err());
        assert!(Profile::from_scalars([243, 1, 1], external).is_err());
        for field in 0..external.len() {
            let mut different = external;
            different[field] ^= 1;
            assert!(Profile::from_scalars([242, 1, 1], different).is_err());
        }
        for (groups, rows, output_rows, expected) in [
            (19, 200, 1160, Profile::Gather200),
            (21, 1161, 1287, Profile::Gather1161),
        ] {
            let shape = [5, 40, 100, rows, 3, output_rows, 0];
            assert_eq!(Profile::from_scalars([groups, 1, 1], shape), Ok(expected));
            assert!(Profile::from_scalars([groups, 2, 1], shape).is_err());
            let mut different = shape;
            different[4] = 4;
            assert!(Profile::from_scalars([groups, 1, 1], different).is_err());
        }
    }
}
