//! Native replay of the 44D7 packed-grid initializer and its two ordered outputs.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_packed_grid_followup::{bind_buffer, exact, readback, stage};
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub use crate::guest_worklist::Request;

pub const SHADER_DWORDS: usize = 492;
pub const SRT_BYTES: usize = 120;
pub const SCALAR_BYTES: usize = 24;

const SHADER_SHA: [u8; 32] = [
    0x2d, 0x72, 0xaf, 0xdf, 0xcb, 0xca, 0xcd, 0x10, 0xb7, 0x4d, 0xd8, 0x8c, 0x92, 0x60, 0x18, 0x26,
    0x5e, 0x0b, 0x73, 0x38, 0xef, 0x89, 0x00, 0x9b, 0xa5, 0x10, 0x64, 0x29, 0x4b, 0x7d, 0x59, 0xb8,
];
const PROGRAM_DATA_SHA: [u8; 32] = [
    0x91, 0xf4, 0x17, 0xfd, 0xcd, 0x57, 0xbf, 0xec, 0x99, 0x50, 0xfd, 0xd9, 0x49, 0x72, 0x04, 0xb4,
    0x74, 0x32, 0x50, 0x79, 0x35, 0x64, 0x2e, 0x70, 0x99, 0x91, 0x0d, 0x4f, 0x14, 0x70, 0x26, 0x25,
];
const NATIVE_SHA: [u8; 32] = [
    0x3a, 0xd7, 0x7c, 0x7f, 0x30, 0xd9, 0x75, 0x22, 0x16, 0xd3, 0x2c, 0xbe, 0x6c, 0x94, 0x92, 0xfc,
    0xea, 0x99, 0x6a, 0x6a, 0x4e, 0x32, 0x1b, 0x11, 0x50, 0x0a, 0xaa, 0x76, 0xf6, 0xc3, 0xbd, 0xf2,
];

const VA_LIMIT: u64 = 1 << 48;
const R16_UINT: u32 = 0x0000_b204;
const RGBA16_UINT: u32 = 0x0004_5fac;
const ASSET_BYTES: usize = 7856;
const SEED_BYTES: usize = 40 * 8;
const WORK_BYTES: usize = 0x13f8;
const OUTPUT_BYTES: usize = 0x370;
const PACKED_ASSET_SEED_BYTES: usize = 9 * 8;
const WORK_SCALAR_WRITE_END: usize = 2553;
const OUTPUT_WRITTEN: usize = 437 * 2;
const SCALAR_OFFSET: usize = 0x100;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub asset: Range<u64>,
    pub seed: Range<u64>,
    pub work: Range<u64>,
    pub output: Range<u64>,
}

impl Views {
    fn ranges(&self) -> [&Range<u64>; 4] {
        [&self.asset, &self.seed, &self.work, &self.output]
    }
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|index| {
        let start = offset + 4 * index;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if let Some(end) = base.checked_add(bytes).filter(|&end| end <= VA_LIMIT)
        && base >= 4096
        && base.is_multiple_of(alignment)
        && bytes != 0
    {
        return Ok(base..end);
    }
    Err("44D7 initializer has an invalid address or buffer extent".into())
}

fn buffer([lo, hi, count, flags]: [u32; 4], stride: u32) -> Result<Range<u64>, String> {
    let format = if stride == 2 { R16_UINT } else { RGBA16_UINT };
    if hi >> 16 != stride || flags != format {
        return Err("44D7 initializer V# differs from the checked UINT view".into());
    }
    checked_range(
        address([lo, hi & 0xffff]),
        u64::from(count) * u64::from(stride),
        u64::from(stride),
    )
}

fn prefix(allocation: &Range<u64>, bytes: usize) -> Result<Range<u64>, String> {
    let end = allocation.start + bytes as u64;
    if end > allocation.end {
        return Err("44D7 initializer V# does not cover its checked prefix".into());
    }
    Ok(allocation.start..end)
}

/// Verify the original launch, scalar branch and seven typed views before requesting data.
pub fn describe(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if request.groups != [1, 1, 1]
        || request.threads != [1024, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c0184, 0x84, 0]
    {
        return Err("44D7 initializer launch differs from the checked wave64 profile".into());
    }
    if shader.len() != SHADER_DWORDS * 4 || Sha256::digest(shader)[..] != SHADER_SHA {
        return Err("44D7 initializer shader differs from the authenticated program".into());
    }

    let root = checked_range(
        address([request.user_data[0], request.user_data[1]]),
        SRT_BYTES as u64,
        8,
    )?;
    exact(srt, &root)?;
    let scalar = checked_range(address(words(srt.bytes, 0)), SCALAR_BYTES as u64, 4)?;
    exact(scalars, &scalar)?;
    if words::<6>(scalars.bytes, 0) != [0, 0, 0, 0, 5, 0] {
        return Err(
            "44D7 initializer scalar controls differ from the checked bytecode branch".into(),
        );
    }

    let asset = buffer(words(srt.bytes, 0x08), 2)?;
    let work = buffer(words(srt.bytes, 0x18), 2)?;
    let output = buffer(words(srt.bytes, 0x28), 2)?;
    let seed = buffer(words(srt.bytes, 0x38), 8)?;
    if asset != buffer(words(srt.bytes, 0x48), 8)?
        || asset != buffer(words(srt.bytes, 0x58), 8)?
        || work != buffer(words(srt.bytes, 0x68), 8)?
    {
        return Err("44D7 initializer scalar and packed aliases differ".into());
    }
    let ranges = [&root, &scalar, &asset, &seed, &work, &output];
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|prior| prior.start < range.end && range.start < prior.end)
        {
            return Err("44D7 initializer has an unverified allocation alias".into());
        }
    }
    Ok(Views {
        asset: prefix(&asset, ASSET_BYTES)?,
        seed: prefix(&seed, SEED_BYTES)?,
        work: prefix(&work, WORK_BYTES)?,
        output: prefix(&output, OUTPUT_BYTES)?,
    })
}

fn check_storage(views: &Views, storage: &[GuestSpan<'_>]) -> Result<(), String> {
    let [asset, _, _, _] = storage else {
        return Err(
            "44D7 initializer needs the asset, seed and both ordered write preimages".into(),
        );
    };
    for (snapshot, range) in storage.iter().zip(views.ranges()) {
        exact(*snapshot, range)?;
    }
    // The first ten RGBA16 records are outside the microprogram. The GPU copies
    // nine of them as seed values. The digest covers the header and all bytecode.
    if Sha256::digest(&asset.bytes[80..])[..] != PROGRAM_DATA_SHA {
        return Err(
            "44D7 initializer asset does not contain the checked packed-grid bytecode".into(),
        );
    }
    Ok(())
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let original = shader
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    let mut digest = Sha256::new();
    for word in &lowered.code {
        digest.update(word.to_le_bytes());
    }
    if lowered.vgprs > 20 || digest.finalize()[..] != NATIVE_SHA {
        return Err("44D7 initializer lowering differs from the verified native shader".into());
    }
    Ok(lowered)
}

/// Check all exact snapshots and the native lowering without opening a GPU.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    storage: &[GuestSpan<'_>],
) -> Result<Views, String> {
    let views = describe(request, shader, srt, scalars)?;
    check_storage(&views, storage)?;
    lower(shader)?;
    Ok(views)
}

fn bind_scalar_buffer(table: &mut [u8], slot: usize, buffer: &Buffer<'_>, bytes: usize) {
    bind_buffer(table, slot, buffer, (bytes / 8) as u64);
    let high = words::<1>(table, slot + 4)[0] & 0xffff;
    for (field, word) in [high | (2 << 16), (bytes / 2) as u32, R16_UINT]
        .into_iter()
        .enumerate()
    {
        let offset = slot + 4 + 4 * field;
        table[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
}

fn check_writeback(
    work_before: &[u8],
    work: &[u8],
    out_before: &[u8],
    out: &[u8],
) -> Result<(), String> {
    // The first write copies 49 RGBA16 seed elements. Each later bytecode
    // arithmetic store writes component zero of a work record. The last
    // finalization store targets U16 index 436 in the separate output view.
    let packed_copy_end = (SEED_BYTES + PACKED_ASSET_SEED_BYTES) / 2;
    if work_before
        .chunks_exact(2)
        .zip(work.chunks_exact(2))
        .enumerate()
        .any(|(index, (before, after))| {
            let written = index < packed_copy_end
                || (index < WORK_SCALAR_WRITE_END && index.is_multiple_of(4));
            !written && before != after
        })
        || out_before[OUTPUT_WRITTEN..] != out[OUTPUT_WRITTEN..]
    {
        return Err(
            "44D7 initializer wrote outside the checked work or final-output fields".into(),
        );
    }
    Ok(())
}

/// Execute the verified shader and return the full ordered work and output prefixes.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    storage: &[GuestSpan<'_>],
) -> Result<[Vec<u8>; 2], String> {
    let views = describe(request, shader, srt, scalars)?;
    check_storage(&views, storage)?;
    let lowered = lower(shader)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;

    let mut asset = stage(device, ASSET_BYTES, Some(storage[0].bytes))?;
    let mut seed = stage(device, SEED_BYTES, Some(storage[1].bytes))?;
    let mut work = stage(device, WORK_BYTES, Some(storage[2].bytes))?;
    let mut output = stage(device, OUTPUT_BYTES, Some(storage[3].bytes))?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    checked_range(root.va, root.size, 8)?;
    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size, 256)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);

    let root_va = root.va;
    let scalar_va = root_va + SCALAR_OFFSET as u64;
    let table = root.try_bytes()?;
    table.fill(0);
    table[..8].copy_from_slice(&scalar_va.to_le_bytes());
    table[SCALAR_OFFSET..SCALAR_OFFSET + SCALAR_BYTES].copy_from_slice(scalars.bytes);
    bind_scalar_buffer(table, 0x08, &asset, ASSET_BYTES);
    bind_scalar_buffer(table, 0x18, &work, WORK_BYTES);
    bind_scalar_buffer(table, 0x28, &output, OUTPUT_BYTES);
    bind_buffer(table, 0x38, &seed, (SEED_BYTES / 8) as u64);
    bind_buffer(table, 0x48, &asset, (ASSET_BYTES / 8) as u64);
    bind_buffer(table, 0x58, &asset, (ASSET_BYTES / 8) as u64);
    bind_buffer(table, 0x68, &work, (WORK_BYTES / 8) as u64);
    let initial_root = table.to_vec();

    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1,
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
    let bos = [&ib, &code, &root, &asset, &seed, &work, &output];
    let wait =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bos, Duration::from_secs(2));
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native 44D7 initializer failed ({completion:?}, reset {reset:#x})"
        ));
    }

    if root.try_bytes()? != initial_root
        || readback(&mut asset, ASSET_BYTES)? != storage[0].bytes
        || readback(&mut seed, SEED_BYTES)? != storage[1].bytes
    {
        return Err("native 44D7 initializer changed a read-only input".into());
    }
    let work = readback(&mut work, WORK_BYTES)?;
    let output = readback(&mut output, OUTPUT_BYTES)?;
    check_writeback(storage[2].bytes, work, storage[3].bytes, output)?;
    Ok([work.to_vec(), output.to_vec()])
}
