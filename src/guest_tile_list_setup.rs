//! The authenticated wave32 CS81DF tile-list setup dispatch.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
use crate::guest_packed_grid_followup::{readback, stage};
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2::Lowered, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 48;
pub const SRT_BYTES: usize = 5 * 16;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: u64 = 4096;
const SHADER_SHA: [u8; 32] = [
    0xa7, 0xce, 0xb0, 0xcf, 0x98, 0x66, 0x80, 0x9c, 0x71, 0xf2, 0xf0, 0x87, 0x11, 0x9b, 0x57, 0xb3,
    0x91, 0xef, 0xbb, 0xb5, 0x90, 0x89, 0x45, 0x82, 0x35, 0x94, 0x95, 0x42, 0x68, 0xaf, 0x7f, 0xa4,
];
const GROUPS: [u32; 3] = [5120, 1, 1];
const THREADS: [u32; 3] = [32, 1, 1];
const RSRC: [u32; 3] = [0x402c_0040, 0x88, 0];
const RECORDS: u32 = GROUPS[0] * THREADS[0];
const ARG_STRIDE: usize = 32;
const ARGS: [u8; 12] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const DESCRIPTORS: [[u32; 3]; 5] = [
    [1, 6 * ARG_STRIDE as u32, 0x3000_5004],
    [1, 24 * ARG_STRIDE as u32, 0x3000_5004],
    [1, RECORDS, 0x5204],
    [4, RECORDS, 0x14204],
    [4, 22, 0x14204],
];
const WRITTEN: [usize; 5] = [
    5 * ARG_STRIDE + ARGS.len(),
    23 * ARG_STRIDE + ARGS.len(),
    RECORDS as usize,
    RECORDS as usize * 4,
    22 * 4,
];

pub struct Plan {
    lowered: Lowered,
    outputs: [Range<u64>; 5],
}

impl Plan {
    pub fn outputs(&self) -> &[Range<u64>; 5] {
        &self.outputs
    }
}

fn checked_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if address < 4096
        || !address.is_multiple_of(alignment)
        || address >= VA_LIMIT
        || bytes > VA_LIMIT - address
    {
        return Err("CS81DF range is misaligned or exceeds guest addressing".into());
    }
    Ok(address..address + bytes)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x8041
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || shader.len() != SHADER_DWORDS * 4
        || <[u8; 32]>::from(Sha256::digest(shader)) != SHADER_SHA
    {
        return Err("tile-list setup launch or shader differs from CS81DF".into());
    }
    let lowered = guest_buffer_dispatch::lower_exact(shader, 5)?;
    let root = u64::from(request.user_data[2]) | u64::from(request.user_data[3]) << 32;
    let root = checked_range(root, SRT_BYTES as u64, 8)?;
    let mut srt = [0; SRT_BYTES];
    read(root.start, &mut srt)?;
    let mut declared = std::array::from_fn::<_, 5, _>(|_| 0..0);
    for (slot, [stride, count, flags]) in DESCRIPTORS.into_iter().enumerate() {
        let [lo, hi, records, controls] = std::array::from_fn(|word| {
            let at = 16 * slot + 4 * word;
            u32::from_le_bytes(srt[at..at + 4].try_into().unwrap())
        });
        if [hi >> 16, records, controls] != [stride, count, flags] {
            return Err(format!(
                "CS81DF output V# {slot} differs from the checked shape"
            ));
        }
        let address = u64::from(lo) | u64::from(hi & 0xffff) << 32;
        let range = checked_range(address, u64::from(stride) * u64::from(count), 4)?;
        if overlaps(&range, &root) || declared[..slot].iter().any(|other| overlaps(&range, other)) {
            return Err("CS81DF output V#s alias themselves or the resource table".into());
        }
        declared[slot] = range;
    }
    // The first two V#s receive a three-DWORD store every 32 bytes. Their
    // published prefixes include unchanged intra-record bytes but exclude
    // the untouched suffix after each final store.
    let outputs = std::array::from_fn(|slot| {
        let start = declared[slot].start;
        start..start + WRITTEN[slot] as u64
    });
    Ok(Plan { lowered, outputs })
}

fn verify_outputs(output: &[Vec<u8>; 5], previous: [&[u8]; 2]) -> Result<(), String> {
    for (slot, bytes) in output.iter().enumerate() {
        if bytes.len() != WRITTEN[slot] {
            return Err(format!("CS81DF native output {slot} has the wrong extent"));
        }
        let valid = if let Some(previous) = previous.get(slot) {
            if previous.len() != bytes.len() {
                return Err(format!(
                    "CS81DF argument preimage {slot} has the wrong extent"
                ));
            }
            bytes
                .chunks(ARG_STRIDE)
                .zip(previous.chunks(ARG_STRIDE))
                .all(|(after, before)| {
                    after.starts_with(&ARGS) && after[ARGS.len()..] == before[ARGS.len()..]
                })
        } else {
            let expected = if slot == 3 { 0xff } else { 0 };
            bytes.iter().all(|&byte| byte == expected)
        };
        if !valid {
            return Err(format!(
                "CS81DF native output {slot} differs from the checked writeback"
            ));
        }
    }
    Ok(())
}

/// Run the original shader and return exact fenced writeback spans in V# order.
/// The first two ordered preimages preserve their sparse argument-record gaps.
pub fn execute(device: &Device, plan: &Plan, previous: [&[u8]; 2]) -> Result<[Vec<u8>; 5], String> {
    if previous[0].len() != WRITTEN[0] || previous[1].len() != WRITTEN[1] {
        return Err("CS81DF argument preimages differ from the checked prefixes".into());
    }
    let mut buffers = [
        stage(device, WRITTEN[0], Some(previous[0]))?,
        stage(device, WRITTEN[1], Some(previous[1]))?,
        stage(device, WRITTEN[2], None)?,
        stage(device, WRITTEN[3], None)?,
        stage(device, WRITTEN[4], None)?,
    ];
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    checked_range(root.va, root.size, 8)?;
    let root_address = root.va;
    let root_data = root.try_bytes()?;
    root_data.fill(0);
    for (slot, [stride, count, flags]) in DESCRIPTORS.into_iter().enumerate() {
        let address = buffers[slot].va + GUARD_BYTES;
        let words = [
            address as u32,
            (address >> 32) as u32 | stride << 16,
            count,
            flags,
        ];
        for (dst, word) in root_data[slot * 16..][..16].chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
    let root_before = root_data.to_vec();
    let native = plan
        .lowered
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let code = device.alloc_initialized(&native, DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![0, 0, root_address as u32, (root_address >> 32) as u32],
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut resources = vec![&ib, &code, &root];
    resources.extend(buffers.iter());
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &resources,
        Duration::from_secs(2),
    );
    if context.query_reset_flags()? != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("CS81DF native dispatch did not complete cleanly".into());
    }
    if root.try_bytes()? != root_before {
        return Err("CS81DF changed its immutable resource table".into());
    }
    let mut output = std::array::from_fn(|_| Vec::new());
    for (slot, buffer) in buffers.iter_mut().enumerate() {
        output[slot] = readback(buffer, WRITTEN[slot])?.to_vec();
    }
    verify_outputs(&output, previous)?;
    Ok(output)
}
