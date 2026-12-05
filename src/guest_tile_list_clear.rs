//! Exact wave32 CS739C tile-list initializer. It writes both complete planes.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_buffer_dispatch;
use crate::guest_packed_grid_followup::{readback, stage};
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2::Lowered, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 24;
pub const SRT_BYTES: usize = 0x28;
const PITCH: u32 = 0x8000;
const RECORDS: u32 = PITCH * 5;
const SHADER_SHA: [u8; 32] = [
    0x67, 0x1e, 0x79, 0xae, 0x88, 0xc6, 0x7a, 0xff, 0x3d, 0x12, 0x4e, 0xc7, 0x33, 0xe8, 0xe5, 0x9d,
    0x81, 0xeb, 0x4e, 0xd0, 0xbc, 0x99, 0xa8, 0xf7, 0x27, 0x1f, 0x04, 0xb4, 0x8c, 0xbb, 0xc6, 0xb9,
];
const DESCRIPTORS: [(u32, u32); 2] = [(1, 0x0000_5204), (4, 0x0001_4204)];
const GUARD_BYTES: u64 = 4096;
const SCALARS_OFFSET: u64 = 0x100;
const PITCH_OFFSET: u64 = 0x14;

pub struct Plan {
    lower: Lowered,
    outputs: [Range<u64>; 2],
}

impl Plan {
    pub fn outputs(&self) -> &[Range<u64>; 2] {
        &self.outputs
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|index| {
        let at = offset + index * 4;
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    })
}

fn range(va: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = va.checked_add(bytes).filter(|&end| end <= 1 << 48);
    if let Some(end) = end
        && va != 0
        && va.is_multiple_of(alignment)
    {
        return Ok(va..end);
    }
    Err("tile-list clear range is invalid".into())
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn output(srt: &[u8], slot: usize) -> Result<Range<u64>, String> {
    let [lo, hi, records, flags] = words(srt, 16 * slot);
    let (stride, expected_flags) = DESCRIPTORS[slot];
    if [hi >> 16, records, flags] != [stride, RECORDS, expected_flags] {
        return Err("tile-list clear destination differs from the captured V#".into());
    }
    range(
        address([lo, hi & 0xffff]),
        u64::from(RECORDS) * u64::from(stride),
        u64::from(stride),
    )
}

pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != [1024, 5, 1]
        || request.threads != [32, 1, 1]
        || request.initiator != 0x8041
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0080, 0x188, 0]
        || shader.len() != SHADER_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHADER_SHA
    {
        return Err("tile-list clear launch or shader differs from CS739C".into());
    }
    let lower = guest_buffer_dispatch::lower_exact(shader, 3)?;
    let root = range(
        address([request.user_data[2], request.user_data[3]]),
        SRT_BYTES as u64,
        8,
    )?;
    let mut srt = [0; SRT_BYTES];
    read(root.start, &mut srt)?;

    let child = address(words(&srt, 0x20));
    range(child, PITCH_OFFSET + 4, 4)?;
    let pitch_range = child + PITCH_OFFSET..child + PITCH_OFFSET + 4;
    let outputs = [output(&srt, 0)?, output(&srt, 1)?];
    if overlaps(&root, &pitch_range)
        || overlaps(&outputs[0], &outputs[1])
        || outputs
            .iter()
            .any(|o| overlaps(o, &root) || overlaps(o, &pitch_range))
    {
        return Err("tile-list clear output or controls alias".into());
    }
    let mut pitch = [0; 4];
    read(pitch_range.start, &mut pitch)?;
    // Original ISA computes x*32 + lane + y*pitch. The authenticated launch
    // covers every destination record exactly once at the captured row pitch.
    if u32::from_le_bytes(pitch) != PITCH {
        return Err("tile-list clear row pitch differs from the captured extent".into());
    }
    Ok(Plan { lower, outputs })
}

fn set_words(memory: &mut [u8], offset: usize, words: &[u32]) {
    for (slot, word) in memory[offset..].chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

pub fn execute(device: &Device, plan: &Plan) -> Result<[Vec<u8>; 2], String> {
    let sizes = plan
        .outputs
        .each_ref()
        .map(|output| (output.end - output.start) as usize);
    let mut outputs = [
        stage(device, sizes[0], None)?,
        stage(device, sizes[1], None)?,
    ];
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, root.size, 8)?;
    let scalar = root.va + SCALARS_OFFSET;
    let user = address_words(root.va);
    let root_bytes = root.try_bytes()?;
    root_bytes.fill(0);
    for (slot, ((stride, flags), buffer)) in DESCRIPTORS.iter().zip(&outputs).enumerate() {
        let [lo, hi] = address_words(buffer.va + GUARD_BYTES);
        set_words(
            root_bytes,
            slot * 16,
            &[lo, hi | (stride << 16), RECORDS, *flags],
        );
    }
    set_words(root_bytes, 0x20, &address_words(scalar));
    set_words(
        root_bytes,
        (SCALARS_OFFSET + PITCH_OFFSET) as usize,
        &[PITCH],
    );
    let root_before = root_bytes.to_vec();
    let shader: Vec<_> = plan
        .lower
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = device.alloc_initialized(&shader, DOMAIN_GTT)?;
    let mut dispatch = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: 0x402c_0080,
        rsrc2: 0x188,
        rsrc3: 0,
        threads: [32, 1, 1],
        groups: [1024, 5, 1],
        user_data: vec![0, 0, user[0], user[1]],
        wave32: true,
    }
    .emit(&mut dispatch);
    dispatch.pad();
    let mut ib = device.alloc((dispatch.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..dispatch.dw.len()].copy_from_slice(&dispatch.dw);
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        dispatch.dw.len(),
        &[&ib, &code, &root, &outputs[0], &outputs[1]],
        Duration::from_secs(2),
    );
    if context.query_reset_flags()? != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("tile-list clear native dispatch did not complete cleanly".into());
    }
    if root.try_bytes()? != root_before {
        return Err("tile-list clear changed its immutable root".into());
    }
    let mut result = [Vec::new(), Vec::new()];
    for (slot, expected) in [0x00, 0xff].into_iter().enumerate() {
        let bytes = readback(&mut outputs[slot], sizes[slot])?;
        if !bytes.iter().all(|&byte| byte == expected) {
            return Err("tile-list clear native writeback differs from the checked fill".into());
        }
        result[slot] = bytes.to_vec();
    }
    Ok(result)
}
