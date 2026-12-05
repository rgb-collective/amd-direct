//! Original B696 in-place exclusive scan of an ordered FC30 histogram.

use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_bvh_bounds::morton,
    isa::rdna2,
    pm4,
};
pub use crate::{guest_bvh_bounds::Request, guest_dcc::Output};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 108;
const NATIVE_DWORDS: usize = 124;
const SOURCE_SHA: &str = "d50281a84f690037b2ddf9ab395207f54dbb3d7225344ff34fefea96c9cf0045";
const NATIVE_SHA: &str = "5316abed5ad278e79c89e7d1df4529a965181197536b9a6e1c4f6aefb579071d";
const DIGITS: usize = 8;
const BINS: usize = 256;
const GROUPS: [u32; 3] = [DIGITS as u32, 1, 1];
const THREADS: [u32; 3] = [BINS as u32, 1, 1];
const RSRC: [u32; 3] = [0x402c_0042, 0x0000_8084, 0];
const FC30_RECORDS_PER_GROUP: u32 = 512;
const FC30_SCRATCH_BYTES_PER_GROUP: u64 = 1024;
const FC30_MAX_GROUPS: u32 = morton::MAX_WORK_TRIANGLES.div_ceil(FC30_RECORDS_PER_GROUP);
const ROW_BYTES: usize = BINS * size_of::<u32>();
const HISTOGRAM_BYTES: usize = DIGITS * ROW_BYTES;
const DESCRIPTOR_BYTES: usize = 40;
const VA_LIMIT: u64 = 1 << 48;
const PAGE_BYTES: u64 = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

/// The caller supplies an ordered descriptor upload and the matching retired FC30 output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadKind {
    DescriptorBlock,
    RetiredHistogram,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Views {
    pub descriptor_block: Range<u64>,
    pub histogram: Range<u64>,
}

pub struct Plan {
    request: Request,
    views: Views,
    descriptors: [u8; DESCRIPTOR_BYTES],
    histogram: Vec<u8>,
    native: Vec<u32>,
}

impl Plan {
    pub fn views(&self) -> &Views {
        &self.views
    }
}

fn digest(code: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in code {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// Authenticate the exact program and locate both ordered inputs by their launch address.
pub fn validate(request: &Request, shader: &[u32]) -> Result<Views, String> {
    let [lo, hi] = request.user_data[..2].try_into().unwrap();
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.rsrc != RSRC
        || request.initiator != 0x41
        || hi > 0xffff
        || lo & 7 != 0
    {
        return Err("B696 launch or user data differs from the checked scan profile".into());
    }

    let root = u64::from(lo) | (u64::from(hi) << 32);
    let histogram = root + DESCRIPTOR_BYTES as u64;
    let end = histogram + HISTOGRAM_BYTES as u64;
    if root < 2 * PAGE_BYTES || end > VA_LIMIT - PAGE_BYTES {
        return Err("B696 guarded mapping exceeds the native aperture".into());
    }
    if shader.len() != SHADER_DWORDS || digest(shader) != SOURCE_SHA {
        return Err("B696 original shader differs from the verified program".into());
    }
    Ok(Views {
        descriptor_block: root..histogram,
        histogram: histogram..end,
    })
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn dword_view(address: u64, count: u32) -> [u32; 4] {
    [
        address as u32,
        (address >> 32) as u32 | 4 << 16,
        count,
        0x5204,
    ]
}

fn validate_descriptors(views: &Views, groups: u32, descriptors: &[u8; DESCRIPTOR_BYTES]) -> bool {
    let fields: [u32; 10] = std::array::from_fn(|i| word(&descriptors[i * 4..]));
    let scratch = views.histogram.end;
    let counters = scratch + u64::from(groups) * FC30_SCRATCH_BYTES_PER_GROUP;
    counters + (DIGITS * size_of::<u32>()) as u64 <= VA_LIMIT
        && fields[..4] == dword_view(views.histogram.start, (DIGITS * BINS) as u32)
        && fields[4..8] == dword_view(counters, DIGITS as u32)
        && fields[8..] == [scratch as u32, (scratch >> 32) as u32]
}

/// `producer_groups` comes from the matching FC30 retirement, after its acquire.
/// The histogram is the producer's complete padded count for each digit.
pub fn prepare(
    request: &Request,
    shader: &[u32],
    producer_groups: u32,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let views = validate(request, shader)?;
    if !(1..=FC30_MAX_GROUPS).contains(&producer_groups) {
        return Err("B696 FC30 producer group count is outside the verified range".into());
    }
    let native = rdna2::lower(shader)?;
    rdna2::verify(shader, &native)?;
    if native.code.len() != NATIVE_DWORDS
        || native.vgprs != 9
        || !native.code.starts_with(shader)
        || digest(&native.code) != NATIVE_SHA
    {
        return Err("B696 native shader differs from the verified program".into());
    }

    let mut descriptors = [GUARD; DESCRIPTOR_BYTES];
    read(
        ReadKind::DescriptorBlock,
        views.descriptor_block.start,
        &mut descriptors,
    )
    .map_err(|err| format!("B696 ordered descriptor block: {err}"))?;
    if !validate_descriptors(&views, producer_groups, &descriptors) {
        return Err("B696 descriptor block differs from the matching FC30 job".into());
    }

    let mut histogram = vec![GUARD; HISTOGRAM_BYTES];
    read(
        ReadKind::RetiredHistogram,
        views.histogram.start,
        &mut histogram,
    )
    .map_err(|err| format!("B696 retired FC30 histogram: {err}"))?;
    let expected_total = u64::from(producer_groups * FC30_RECORDS_PER_GROUP);
    for (digit, row) in histogram.chunks_exact(ROW_BYTES).enumerate() {
        let total: u64 = row.chunks_exact(4).map(|bin| u64::from(word(bin))).sum();
        if total != expected_total {
            return Err(format!(
                "B696 digit {digit} differs from the FC30 padded total"
            ));
        }
    }
    Ok(Plan {
        request: *request,
        views,
        descriptors,
        histogram,
        native: native.code,
    })
}

fn verify_scan(before: &[u8], after: &[u8]) -> Result<(), String> {
    if before.len() != HISTOGRAM_BYTES || after.len() != HISTOGRAM_BYTES {
        return Err("B696 scan has an incorrect histogram extent".into());
    }
    for (digit, (counts, prefixes)) in before
        .chunks_exact(ROW_BYTES)
        .zip(after.chunks_exact(ROW_BYTES))
        .enumerate()
    {
        let mut expected = 0;
        for (bin, (count, prefix)) in counts
            .chunks_exact(4)
            .zip(prefixes.chunks_exact(4))
            .enumerate()
        {
            let actual = word(prefix);
            if actual != expected {
                return Err(format!(
                    "B696 digit {digit}, bin {bin} has prefix {actual} instead of {expected}"
                ));
            }
            expected += word(count);
        }
    }
    Ok(())
}

/// Dispatches the verified original program on a guarded private copy at its original VA.
/// Returns only the completed histogram for ordered publication.
pub fn execute(device: &Device, context: &Context<'_>, plan: &Plan) -> Result<Output, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting B696 context reset".into());
    }

    let root = plan.views.descriptor_block.start;
    let histogram = &plan.views.histogram;
    let base = (root & !(PAGE_BYTES - 1)) - PAGE_BYTES;
    let end = histogram.end.next_multiple_of(PAGE_BYTES) + PAGE_BYTES;
    let mut output = device.alloc_at(end - base, DOMAIN_GTT, Some(base))?;
    if output.va != base {
        return Err("B696 private mapping moved from the shader address".into());
    }
    let descriptor_start = (root - base) as usize;
    let hist_start = (histogram.start - base) as usize;
    let hist_end = (histogram.end - base) as usize;
    let bytes = output.try_bytes()?;
    bytes.fill(GUARD);
    bytes[descriptor_start..hist_start].copy_from_slice(&plan.descriptors);
    bytes[hist_start..hist_end].copy_from_slice(&plan.histogram);

    let code = device.alloc_shader(&plan.native)?;
    if code.va == 0 || code.va >= VA_LIMIT || !code.va.is_multiple_of(256) {
        return Err("B696 program address is outside the native aperture".into());
    }
    let [rsrc1, rsrc2, rsrc3] = plan.request.rsrc;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1,
        rsrc2,
        rsrc3,
        threads: plan.request.threads,
        groups: plan.request.groups,
        user_data: plan.request.user_data[..2].to_vec(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completed =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &[&ib, &code, &output], TIMEOUT)?;
    let reset = context.query_reset_flags()?;
    if !matches!(completed, Wait::Done(_)) || reset != 0 {
        return Err(format!(
            "B696 did not complete cleanly ({completed:?}, reset {reset:#x})"
        ));
    }

    let bytes = output.try_bytes()?;
    if bytes[..descriptor_start]
        .iter()
        .chain(&bytes[hist_end..])
        .any(|&byte| byte != GUARD)
        || bytes[descriptor_start..hist_start] != plan.descriptors
    {
        return Err("B696 changed its descriptor block or a guard".into());
    }
    let result = &bytes[hist_start..hist_end];
    verify_scan(&plan.histogram, result)?;
    Ok(Output {
        guest_va: histogram.start,
        guest_bytes: result.to_vec(),
    })
}
