//! Checked views for the captured wave64 packed-grid half-dot program.
//!
//! The authenticated shader uses the two uint descriptors to transport raw
//! FP16 bits. Its observed first-tile mode overwrites the output, so it never
//! consumes the old output. Guest ordering and provenance are caller checks.

use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_buffer_dispatch;
use crate::guest_dcc;
use crate::guest_packed_grid_followup::exact;
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2::Lowered;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub use crate::guest_worklist::Request;

pub const SHADER_DWORDS: usize = 320;
pub const SRT_BYTES: usize = 0x38;
pub const SCALAR_BYTES: usize = 0x20;

const SHA: [u8; 32] = [
    0x0d, 0x5f, 0xfa, 0x83, 0x88, 0xb5, 0xda, 0x1a, 0xa5, 0x15, 0x2a, 0x17, 0x59, 0x99, 0xc8, 0x3c,
    0x39, 0x93, 0x22, 0x0b, 0xac, 0x06, 0x4d, 0x87, 0x23, 0x69, 0xea, 0xa2, 0x19, 0x37, 0x3d, 0x34,
];
const VA_END: u64 = 1 << 48;
const ARENA_BYTES: u64 = 0x180_0000;
const ASSET_RECORDS: u32 = 0x9_0cea;
const R16_UINT: u32 = 0x0000_b204;
const RGBA16_UINT: u32 = 0x0004_5fac;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const NATIVE_SCALAR_OFFSET: usize = 0x40;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    /// Bounded selected vector view of the ordered guest arena.
    pub vector: Range<u64>,
    /// Dense row-major half matrix view. No unused prefix is needed.
    pub matrix: Range<u64>,
    /// Exactly one FP16 write per row. The old output is unread in this mode.
    pub output: Range<u64>,
}

fn authenticate(request: &Request, shader: &[u8]) -> Result<(), String> {
    if shader.len() != SHADER_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA
        || request.threads != [256, 1, 1]
        || request.initiator != 0x41
        || request.rsrc1 != 0x402c_00c2
        || request.rsrc2 != 0x84
        || request.rsrc3 != 0
    {
        return Err("packed-grid half dot differs from the authenticated program or launch".into());
    }
    Ok(())
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|index| {
        let at = offset + index * 4;
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    })
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes).filter(|&end| end <= VA_END);
    if let Some(end) = end
        && base != 0
        && base.is_multiple_of(alignment)
    {
        return Ok(base..end);
    }
    Err("packed-grid half-dot address or extent is invalid".into())
}

fn descriptor(
    [lo, hi, count, flags]: [u32; 4],
    stride: u32,
    records: u32,
    format: u32,
) -> Result<Range<u64>, String> {
    if hi >> 16 != stride || count != records || flags != format {
        return Err("packed-grid half dot needs the captured typed buffer layouts".into());
    }
    range(
        address([lo, hi & 0xffff]),
        u64::from(count) * u64::from(stride),
        8,
    )
}

fn window(allocation: &Range<u64>, units: u32, bytes: u64) -> Result<Range<u64>, String> {
    let offset = u64::from(units) * 16;
    if offset + bytes > allocation.end - allocation.start {
        return Err("packed-grid half-dot selected view exceeds its descriptor".into());
    }
    Ok(allocation.start + offset..allocation.start + offset + bytes)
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
    let controls = range(address(words(srt.bytes, 0x30)), SCALAR_BYTES as u64, 4)?;
    exact(scalars, &controls)?;

    let [
        dst,
        vector_base,
        matrix_base,
        reserved,
        enable,
        inner,
        rows,
        tile,
    ] = words(scalars.bytes, 0);
    // The original shader covers four waves and four rows per wave. For this
    // first-tile branch it reads ceil(inner/4) packed vectors per row. Every
    // measured inner extent is an exact number of four-half records.
    if [reserved, enable, tile] != [0, 1, 0]
        || !(4..=128).contains(&inner)
        || !inner.is_multiple_of(4)
        || !(1..=1938).contains(&rows)
        || request.groups != [rows.div_ceil(16), 1, 1]
    {
        return Err("packed-grid half-dot scalar extent or first-tile controls differ".into());
    }

    let destination = descriptor(words(srt.bytes, 0), 2, (ARENA_BYTES / 2) as u32, R16_UINT)?;
    let ordered = descriptor(
        words(srt.bytes, 0x10),
        8,
        (ARENA_BYTES / 8) as u32,
        RGBA16_UINT,
    )?;
    let asset = descriptor(words(srt.bytes, 0x20), 8, ASSET_RECORDS, RGBA16_UINT)?;
    if destination != ordered
        || overlaps(&asset, &ordered)
        || overlaps(&root, &controls)
        || [&root, &controls]
            .iter()
            .any(|control| overlaps(control, &ordered) || overlaps(control, &asset))
    {
        return Err("packed-grid half-dot control and buffer allocations conflict".into());
    }

    // With inner <= 128, rows <= 1938 and a checked typed window, all original
    // 32-bit shifts and multiply-add indices fit. The right shift by two is
    // exact for every row because inner is divisible by four.
    let vector = window(&ordered, vector_base, 2 * u64::from(inner))?;
    let matrix = window(&asset, matrix_base, 2 * u64::from(inner) * u64::from(rows))?;
    let output = window(&destination, dst, 2 * u64::from(rows))?;
    if overlaps(&vector, &output) {
        return Err("packed-grid half-dot vector overlaps the destination".into());
    }
    Ok(Views {
        vector,
        matrix,
        output,
    })
}

pub fn lower(request: &Request, shader: &[u8]) -> Result<Lowered, String> {
    authenticate(request, shader)?;
    let lowered = guest_buffer_dispatch::lower_exact(shader, 9)?;
    if lowered.code.len() != 336 || lowered.mads != 0 || lowered.branches != 14 {
        return Err(
            "packed-grid half-dot lowering differs from the audited GFX1036 program".into(),
        );
    }
    Ok(lowered)
}

struct StorageLayout {
    vector: Range<usize>,
    matrix: Range<usize>,
    output: Range<usize>,
}

impl StorageLayout {
    fn new(vector: usize, matrix: usize, output: usize) -> Self {
        // Sizes are bounded by validate: 128 halves per row, at most 1,938 rows.
        let vector = GUARD_BYTES..GUARD_BYTES + vector;
        let matrix_start = vector.end.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
        let matrix = matrix_start..matrix_start + matrix;
        let output_start = matrix.end.next_multiple_of(GUARD_BYTES) + GUARD_BYTES;
        Self {
            vector,
            matrix,
            output: output_start..output_start + output,
        }
    }

    fn bytes(&self) -> usize {
        self.output.end + GUARD_BYTES
    }

    fn stage(
        &self,
        base: u64,
        bytes: usize,
        vector: &[u8],
        matrix: &[u8],
        scalars: &[u8],
    ) -> Vec<u8> {
        let descriptor = |offset: usize, size: usize, stride: u32, flags: u32| {
            let va = base + offset as u64;
            [
                va as u32,
                (va >> 32) as u32 | stride << 16,
                size as u32 / stride,
                flags,
            ]
        };
        let scalar = base + NATIVE_SCALAR_OFFSET as u64;
        let mut initial = vec![GUARD; bytes];
        let srt = descriptor(self.output.start, self.output.len(), 2, R16_UINT)
            .into_iter()
            .chain(descriptor(
                self.vector.start,
                self.vector.len(),
                8,
                RGBA16_UINT,
            ))
            .chain(descriptor(
                self.matrix.start,
                self.matrix.len(),
                8,
                RGBA16_UINT,
            ))
            .chain([scalar as u32, (scalar >> 32) as u32]);
        for (dst, word) in initial[..SRT_BYTES].chunks_exact_mut(4).zip(srt) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        // The original V# bases are now the starts of the checked subranges.
        // Only the three half-element biases change.
        let native = &mut initial[NATIVE_SCALAR_OFFSET..NATIVE_SCALAR_OFFSET + SCALAR_BYTES];
        native[..12].fill(0);
        native[12..].copy_from_slice(&scalars[12..]);
        initial[self.vector.clone()].copy_from_slice(vector);
        initial[self.matrix.clone()].copy_from_slice(matrix);
        initial
    }
}

/// Runs the authenticated wave64 shader and returns the exact output subrange.
/// The caller must supply ordered vector and matrix snapshots in that order.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let views = validate(request, shader, srt, scalars)?;
    let [vector, matrix] = inputs else {
        return Err("packed-grid half dot needs ordered vector and matrix snapshots".into());
    };
    exact(*vector, &views.vector)?;
    exact(*matrix, &views.matrix)?;
    let lowered = lower(request, shader)?;

    let layout = StorageLayout::new(
        vector.bytes.len(),
        matrix.bytes.len(),
        (views.output.end - views.output.start) as usize,
    );
    let mut storage = device.alloc(layout.bytes() as u64, DOMAIN_GTT)?;
    range(storage.va, storage.size, GUARD_BYTES as u64)?;
    let initial = layout.stage(
        storage.va,
        storage.size as usize,
        vector.bytes,
        matrix.bytes,
        scalars.bytes,
    );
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
    // SAFETY: the verified tile-zero path addresses only the rebound SRT,
    // scalars and exact typed windows in this private allocation.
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
    if result[..layout.output.start] != initial[..layout.output.start]
        || result[layout.output.end..] != initial[layout.output.end..]
    {
        return Err("native packed-grid half dot changed an input or allocation guard".into());
    }
    Ok(result[layout.output].to_vec())
}
