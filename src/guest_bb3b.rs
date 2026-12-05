//! Bound the captured BB3B compute append, then execute the original GPU traversal.

use crate::{
    amdgpu::{DOMAIN_GTT, Device, IpType, Wait},
    gfx::raphael_ring,
    guest_dcc::Output,
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 1024;
const SHADER_SHA: &str = "8ef27ff9cb4c4fea383f002d8a85892bc859f6650fe5e9edb71a9cc17d0d1c2b";
const NATIVE_SHA: &str = "cbf7679dc41ebe5178ddde83fe3728ff952818b5048c517efd3d44c21b4a8195";
const GROUPS: [u32; 3] = [8, 8, 40];
const THREADS: [u32; 3] = [4, 4, 4];
const LANES: usize = 0x28000;
const GUARD_BYTES: usize = 0x1000;
const GUARD: u8 = 0xa7;
const ADDRESS_LIMIT: u64 = 1 << 48;

#[derive(Clone, Copy)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub start: [u32; 3],
    /// Initiator, RSRC1, RSRC2, RSRC3.
    pub registers: [u32; 4],
    pub user: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    Immutable,
    OutputPreimage,
}

struct View {
    bytes: usize,
    offset: usize,
    controls: [u32; 3],
}

const VIEWS: [View; 5] = [
    View {
        bytes: 0x7fc,
        offset: 0x140,
        controls: [0x7fc, 1, 0x5204],
    },
    View {
        bytes: 0x28000,
        offset: 0x900,
        controls: [1, 0x28000, 0x5204],
    },
    View {
        bytes: 0x58,
        offset: 0x20,
        controls: [4, 22, 0x14204],
    },
    View {
        bytes: 0xa0000,
        offset: 0,
        controls: [4, 0x28000, 0x14204],
    },
    View {
        bytes: 0xa0000,
        offset: 0x10,
        controls: [4, 0x28000, 0x14204],
    },
];

pub struct Plan {
    native: rdna2::Lowered,
    descriptors: [[u32; 4]; 5],
    ranges: [Range<u64>; 5],
    originals: [Vec<u8>; 5],
    stride: [u8; 4],
}

impl Plan {
    /// Occupancy, count allocation, append list, per-slot state.
    pub fn output_ranges(&self) -> &[Range<u64>; 4] {
        self.ranges[1..].try_into().unwrap()
    }
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|i| {
        let start = offset + 4 * i;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn span(va: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    if va < 4096
        || !va.is_multiple_of(alignment)
        || va >= ADDRESS_LIMIT
        || bytes as u64 > ADDRESS_LIMIT - va
    {
        return Err(format!("BB3B invalid backing {va:#x}+{bytes:#x}"));
    }
    Ok(va..va + bytes as u64)
}

/// The reader must supply immutable typed inputs and the current ordered writable preimages.
/// Descriptor lookup uses fixed scalar offsets; data-driven selection stays in the shader.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.start != [0; 3]
        || request.registers != [0x41, 0x402c0103, 0x1388, 0]
        || shader.len() != SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA
    {
        return Err("BB3B launch or original source differs".into());
    }
    let shared = address(request.user[..2].try_into().unwrap());
    let local = address(request.user[2..].try_into().unwrap());
    let mut shared_words = [0; 0x910];
    let mut local_words = [0; 0x38];
    let shared_range = span(shared, shared_words.len(), 8)?;
    let local_range = span(local, local_words.len(), 8)?;
    // Capture only the immutable descriptor windows addressed by the original program.
    for (offset, bytes) in [(0x140, 16), (0x900, 16)] {
        read(
            ReadKind::Immutable,
            shared + offset as u64,
            &mut shared_words[offset..offset + bytes],
        )?;
    }
    read(ReadKind::Immutable, local, &mut local_words)?;
    let child = address(words(&local_words, 0x30));
    let child_stride = child.checked_add(0x10).ok_or("BB3B child overflow")?;
    let stride_range = span(child_stride, 4, 4)?;
    let mut descriptors = [[0; 4]; 5];
    let mut ranges = std::array::from_fn(|_| 0..0);
    for (i, view) in VIEWS.iter().enumerate() {
        let root = if i < 2 {
            &shared_words[..]
        } else {
            &local_words[..]
        };
        let descriptor = words::<4>(root, view.offset);
        if [descriptor[1] >> 16, descriptor[2], descriptor[3]] != view.controls {
            return Err(format!("BB3B descriptor {i} differs"));
        }
        ranges[i] = span(
            address([descriptor[0], descriptor[1] & 0xffff]),
            view.bytes,
            4,
        )?;
        descriptors[i] = descriptor;
    }
    let mut independent: Vec<_> = ranges
        .iter()
        .chain([&shared_range, &local_range, &stride_range])
        .collect();
    independent.sort_unstable_by_key(|range| range.start);
    if independent
        .windows(2)
        .any(|pair| pair[0].end > pair[1].start)
    {
        return Err("BB3B roots and writable data need disjoint backing".into());
    }
    let mut stride = [0; 4];
    read(ReadKind::Immutable, stride_range.start, &mut stride)?;
    let mut originals = std::array::from_fn(|i| vec![0; VIEWS[i].bytes]);
    read(ReadKind::Immutable, ranges[0].start, &mut originals[0])?;
    for (range, bytes) in ranges[1..].iter().zip(&mut originals[1..]) {
        read(ReadKind::OutputPreimage, range.start, bytes)?;
    }
    // A 32x32x160 dispatch has one lane for each occupancy cell. The first counter
    // word reserves at most one append slot per cell, with no preexisting records.
    if words::<2>(&originals[0], 0x408) != [32, 32]
        || u32::from_le_bytes(stride) != 32768
        || words::<1>(&originals[2], 0)[0] != 0
    {
        return Err("BB3B grid dimensions, pitch or initial count differs".into());
    }
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| words::<1>(word, 0)[0])
        .collect();
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    let lowered: Vec<_> = native
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    if native.vgprs != 17
        || native.code.len() != 336
        || format!("{:x}", Sha256::digest(lowered)) != NATIVE_SHA
    {
        return Err("BB3B native lowering differs".into());
    }
    Ok(Plan {
        native,
        descriptors,
        ranges,
        originals,
        stride,
    })
}

fn set_words(data: &mut [u8], offset: usize, words: &[u32]) {
    for (slot, word) in data[offset..offset + words.len() * 4]
        .chunks_exact_mut(4)
        .zip(words)
    {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

/// Fences the original compute before returning any guest output for publication.
/// Always publishes the actual GPU append order.
pub fn execute(device: &Device, plan: &Plan) -> Result<[Output; 4], String> {
    let ring = raphael_ring(device, IpType::Compute)?;
    let mut backing = Vec::new();
    for before in &plan.originals {
        let mut buffer = device.alloc((GUARD_BYTES * 2 + before.len()) as u64, DOMAIN_GTT)?;
        span(buffer.va, buffer.size as usize, 4096)?;
        let data = buffer.try_bytes()?;
        data.fill(GUARD);
        data[GUARD_BYTES..GUARD_BYTES + before.len()].copy_from_slice(before);
        backing.push(buffer);
    }
    let mut child = device.alloc(4096, DOMAIN_GTT)?;
    span(child.va, child.size as usize, 4096)?;
    child.try_bytes()?[0x10..0x14].copy_from_slice(&plan.stride);
    let mut shared = device.alloc(4096, DOMAIN_GTT)?;
    let mut local = device.alloc(4096, DOMAIN_GTT)?;
    span(shared.va, shared.size as usize, 4096)?;
    span(local.va, local.size as usize, 4096)?;
    for (i, original) in plan.descriptors.iter().enumerate() {
        let mut moved = *original;
        let va = backing[i].va + GUARD_BYTES as u64;
        moved[0] = va as u32;
        moved[1] = (moved[1] & !0xffff) | (va >> 32) as u32;
        let srt = if i < 2 {
            shared.try_bytes()?
        } else {
            local.try_bytes()?
        };
        set_words(srt, VIEWS[i].offset, &moved);
    }
    let stride_root = child.va;
    set_words(
        local.try_bytes()?,
        0x30,
        &[stride_root as u32, (stride_root >> 32) as u32],
    );
    let program = device.alloc_shader(&plan.native.code)?;
    let mut pm4_stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: program.va,
        rsrc1: (0x402c0103 & !0x3f) | pm4::rsrc1(plan.native.vgprs, false) & 0x3f,
        rsrc2: 0x1388,
        rsrc3: 0,
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![
            shared.va as u32,
            (shared.va >> 32) as u32,
            local.va as u32,
            (local.va >> 32) as u32,
        ],
        wave32: false,
    }
    .emit(&mut pm4_stream);
    pm4_stream.pad();
    let mut ib = device.alloc((pm4_stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..pm4_stream.dw.len()].copy_from_slice(&pm4_stream.dw);
    let mut residency = vec![&ib, &program, &shared, &local, &child];
    residency.extend(backing.iter());
    let context = device.context()?;
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        pm4_stream.dw.len(),
        &residency,
        Duration::from_secs(2),
    )?;
    if context.query_reset_flags()? != 0 || !matches!(completion, Wait::Done(_)) {
        return Err("BB3B native GPU dispatch failed to complete cleanly".into());
    }
    let mut output = Vec::new();
    for (i, buffer) in backing.iter_mut().enumerate() {
        let original = &plan.originals[i];
        let bytes = buffer.try_bytes()?;
        let end = GUARD_BYTES + original.len();
        if bytes[..GUARD_BYTES]
            .iter()
            .chain(&bytes[end..])
            .any(|&byte| byte != GUARD)
        {
            return Err("BB3B native buffer guard changed".into());
        }
        let payload = &bytes[GUARD_BYTES..end];
        if i == 0 {
            if payload != original {
                return Err("BB3B parameter table changed".into());
            }
            continue;
        }
        output.push(Output {
            guest_va: plan.ranges[i].start,
            guest_bytes: payload.to_vec(),
        });
    }
    let counters = &output[1].guest_bytes;
    let count = words::<1>(counters, 0)[0] as usize;
    if count > LANES
        || counters[4..] != plan.originals[2][4..]
        || output[2].guest_bytes[count * 4..] != plan.originals[3][count * 4..]
    {
        return Err("BB3B native append changed the protected counter or list tail".into());
    }
    output
        .try_into()
        .map_err(|_| "BB3B needs four prepared outputs".into())
}
