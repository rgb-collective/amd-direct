//! Checked packed-grid FP16 bit copies from one arena span to another.

use crate::{
    amdgpu::{DOMAIN_GTT, Device},
    guest_buffer_dispatch, guest_dcc,
    guest_resources::{Access, GuestSpan},
    isa::rdna2::Lowered,
};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub use crate::guest_worklist::Request;

pub const SHADER_DWORDS: usize = 32;
pub const SRT_BYTES: usize = 40;
pub const SCALAR_BYTES: usize = 12;
const SHA: [u8; 32] = [
    0xf2, 0xf5, 0x90, 0x0f, 0xfa, 0x66, 0x7f, 0x8e, 0xd4, 0x81, 0x6c, 0x8b, 0xe8, 0x64, 0x92, 0x48,
    0x0c, 0x60, 0x44, 0xbc, 0xac, 0xcd, 0x0e, 0xfc, 0x1c, 0x19, 0xd8, 0x23, 0xbb, 0x12, 0x86, 0xbe,
];
const RGBA16_UINT: u32 = 0x45fac;
const ARENA_RECORDS: u32 = 0x300000;
const RECORD_BYTES: u32 = 8;
const HALVES_PER_RECORD: u32 = 4;
const THREADS_X: u32 = 64;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const SCALAR_OFFSET: usize = 64;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// Read from the original producer's ordered arena window.
    pub source: Range<u64>,
    /// Write every byte of this span without reading its previous contents.
    pub output: Range<u64>,
}

fn authenticate(request: &Request, shader: &[u8]) -> Result<(), String> {
    if request.threads != [THREADS_X, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c0040, 0x84, 0]
        || request.groups[1..] != [1, 1]
        || !(1..=8).contains(&request.groups[0])
        || shader.len() != SHADER_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA
    {
        return Err("packed-grid D16 copy differs from the authenticated launch or kernel".into());
    }
    Ok(())
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn range(start: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = start.checked_add(bytes).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if start >= 4096 && bytes != 0 && start.is_multiple_of(alignment) => {
            Ok(start..end)
        }
        _ => Err("packed-grid D16 copy has an invalid VA, alignment, or extent".into()),
    }
}

fn exact(span: GuestSpan<'_>, expected: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected.start
        || span.bytes.len() as u64 != expected.end - expected.start
    {
        return Err("packed-grid D16 copy needs the exact ordered snapshot".into());
    }
    Ok(())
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
    authenticate(request, shader)?;
    let [lo, hi, ..] = request.user_data;
    let root = range(address([lo, hi]), SRT_BYTES as u64, 8)?;
    exact(srt, &root)?;
    let scalar = range(address(words(&srt.bytes[0x20..])), SCALAR_BYTES as u64, 4)?;
    exact(scalars, &scalar)?;
    if overlaps(&root, &scalar) {
        return Err("packed-grid D16 copy control windows overlap".into());
    }

    let [lo, high_stride, count, flags] = words(srt.bytes);
    if srt.bytes[..0x10] != srt.bytes[0x10..0x20]
        || (high_stride >> 16, count, flags) != (RECORD_BYTES, ARENA_RECORDS, RGBA16_UINT)
    {
        return Err("packed-grid D16 copy requires matching packed arena V#s".into());
    }
    let arena = range(
        address([lo, high_stride & 0xffff]),
        u64::from(count) * u64::from(RECORD_BYTES),
        u64::from(RECORD_BYTES),
    )?;
    let [dst, src, active]: [u32; 3] = words(scalars.bytes);
    // Each thread advances by four halves. A partial tail would transfer the
    // entire final record, so require the complete-record profile observed here.
    if (active | src | dst) % HALVES_PER_RECORD != 0
        || active.div_ceil(THREADS_X * HALVES_PER_RECORD) != request.groups[0]
    {
        return Err(
            "packed-grid D16 copy requires complete aligned records and exact group coverage"
                .into(),
        );
    }
    let window = |offset: u32| -> Result<Range<u64>, String> {
        // The original ADD32 is checked before converting its half index to bytes.
        offset
            .checked_add(active - HALVES_PER_RECORD)
            .ok_or("packed-grid D16 copy half index overflows")?;
        let span = range(
            arena.start + 2 * u64::from(offset),
            2 * u64::from(active),
            u64::from(RECORD_BYTES),
        )?;
        if span.end > arena.end || overlaps(&span, &root) || overlaps(&span, &scalar) {
            return Err(
                "packed-grid D16 copy accessed span exceeds or aliases its checked resources"
                    .into(),
            );
        }
        Ok(span)
    };
    let source = window(src)?;
    let output = window(dst)?;
    if overlaps(&source, &output) {
        return Err("packed-grid D16 copy source and destination overlap".into());
    }
    Ok(Views { source, output })
}

fn lower_authenticated(shader: &[u8]) -> Result<Lowered, String> {
    let native = guest_buffer_dispatch::lower_exact(shader, 3)?;
    if native.code.len() != 48
        || native.mads != 0
        || native.branches != 1
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
        || !native.islands.is_empty()
    {
        return Err("packed-grid D16 copy native lowering differs from the audited kernel".into());
    }
    Ok(native)
}

pub fn lower(request: &Request, shader: &[u8]) -> Result<Lowered, String> {
    authenticate(request, shader)?;
    lower_authenticated(shader)
}

/// Runs the original copy program with a private source snapshot and output.
/// The caller provides the immutable source observed after its producer retires.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let views = validate(request, shader, srt, scalars)?;
    let [source] = inputs else {
        return Err("packed-grid D16 copy requires one ordered source".into());
    };
    exact(*source, &views.source)?;
    let lowered = lower_authenticated(shader)?;

    let bytes = source.bytes.len();
    // At most 8 * 64 records, so each window fits in one 4 KiB page.
    let source_offset = GUARD_BYTES;
    let output = 3 * GUARD_BYTES..3 * GUARD_BYTES + bytes;
    let mut storage = device.alloc((output.end + GUARD_BYTES) as u64, DOMAIN_GTT)?;
    range(storage.va, storage.size, GUARD_BYTES as u64)?;
    let mut initial = vec![GUARD; storage.size as usize];
    let descriptor = |offset: usize| {
        let va = storage.va + offset as u64;
        [
            va as u32,
            (va >> 32) as u32 | RECORD_BYTES << 16,
            bytes as u32 / RECORD_BYTES,
            RGBA16_UINT,
        ]
    };
    let scalar = storage.va + SCALAR_OFFSET as u64;
    for (dst, value) in initial[..SRT_BYTES].chunks_exact_mut(4).zip(
        descriptor(source_offset)
            .into_iter()
            .chain(descriptor(output.start))
            .chain([scalar as u32, (scalar >> 32) as u32]),
    ) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    // Rebase both record indices to zero and preserve the original active count.
    initial[SCALAR_OFFSET..SCALAR_OFFSET + 8].fill(0);
    initial[SCALAR_OFFSET + 8..SCALAR_OFFSET + SCALAR_BYTES].copy_from_slice(&scalars.bytes[8..]);
    initial[source_offset..source_offset + bytes].copy_from_slice(source.bytes);
    storage.try_bytes()?.copy_from_slice(&initial);

    let bound = guest_dcc::Request {
        dimensions: request.groups,
        threads: request.threads,
        initiator: request.initiator,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        user_data: [
            storage.va as u32,
            (storage.va >> 32) as u32,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    };
    // SAFETY: exact shader authentication and checked group coverage constrain
    // every access to the private SRT, scalars, source, and destination.
    unsafe {
        guest_buffer_dispatch::submit_inline(
            device,
            &bound,
            request.groups[0],
            &lowered,
            &[&storage],
        )?;
    }
    let result = storage.try_bytes()?;
    if result[..output.start] != initial[..output.start]
        || result[output.end..] != initial[output.end..]
    {
        return Err("native packed-grid D16 copy changed an input or allocation guard".into());
    }
    if result[output.clone()] != *source.bytes {
        return Err("native packed-grid D16 copy differs from the ordered source bits".into());
    }
    Ok(result[output].to_vec())
}
