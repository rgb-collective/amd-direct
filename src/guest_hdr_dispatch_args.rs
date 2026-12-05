//! Exact 8448 and F3B6 generated arguments in the compute tract preceding 081E.

pub use crate::guest_bb3b::Request;
use crate::{
    amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_dcc::Output,
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 24 * 4;
pub const ARGUMENT_BYTES: usize = 0xc0;
pub const COUNT_BYTES: usize = 0x58;
const ARGUMENT_CONTROLS: [u32; 3] = [1, ARGUMENT_BYTES as u32, 0x3000_5004];
const COUNT_CONTROLS: [u32; 3] = [4, 22, 0x14204];
const INITIATOR: u32 = 0x8041;
const RSRC1: u32 = 0x402c0040;
const RSRC2: u32 = 0x8;
const BB3B_CAPACITY: u32 = 0x28000;
const TILE_LIST_CAPACITY: u32 = 0x1000;
const ADDRESS_LIMIT: u64 = 1u64 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0x6a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Initial,
    Followup,
}

impl Stage {
    pub const fn output_count(self) -> usize {
        match self {
            Self::Initial => 2,
            Self::Followup => 1,
        }
    }

    fn source_hash(self) -> &'static str {
        match self {
            Self::Initial => "f310c0b7e2ffb93f98500c2bc327f7f1e3276e2ea7d8f1e2d8d571d68eef2194",
            Self::Followup => "726e53dee537b54af7993ba96090f1ec7d52a15fe56f7efb88efdab31b77f646",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    Immutable,
    RetiredCounts,
    ArgumentsPreimage,
}

pub struct Plan {
    stage: Stage,
    native: rdna2::Lowered,
    ranges: [Range<u64>; 2],
    arguments: [u8; ARGUMENT_BYTES],
    counts: [u8; COUNT_BYTES],
    limit: Option<u32>,
}

impl Plan {
    pub fn arguments_range(&self) -> &Range<u64> {
        &self.ranges[0]
    }

    pub fn counts_range(&self) -> &Range<u64> {
        &self.ranges[1]
    }

    pub fn output_count(&self) -> usize {
        self.stage.output_count()
    }

    /// Full original writeback spans in publication order.
    pub fn output_ranges(&self) -> &[Range<u64>] {
        &self.ranges[..self.output_count()]
    }
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|i| {
        let start = offset + 4 * i;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn write_words(buffer: &mut [u8], offset: usize, values: &[u32]) {
    for (out, value) in buffer[offset..offset + values.len() * 4]
        .chunks_exact_mut(4)
        .zip(values)
    {
        out.copy_from_slice(&value.to_le_bytes());
    }
}

fn ptr([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn span(va: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    if va < 4096
        || !va.is_multiple_of(alignment)
        || va >= ADDRESS_LIMIT
        || bytes as u64 > ADDRESS_LIMIT - va
    {
        return Err(format!(
            "HDR dispatch arguments invalid range {va:#x}+{bytes:#x}"
        ));
    }
    Ok(va..va + bytes as u64)
}

fn describe_view(raw: [u32; 4], controls: [u32; 3], size: usize) -> Result<Range<u64>, String> {
    if [raw[1] >> 16, raw[2], raw[3]] != controls {
        return Err("HDR dispatch arguments need the exact argument and count V# controls".into());
    }
    span(ptr([raw[0], raw[1] & 0xffff]), size, 4)
}

/// The reader must prove the current ordered producer of the count allocation and the
/// original arguments preimage. The stage only changes its authenticated records.
pub fn prepare(
    stage: Stage,
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != [1; 3]
        || request.threads != [1; 3]
        || request.start != [0; 3]
        || request.registers != [INITIATOR, RSRC1, RSRC2, 0]
        || shader.len() != SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != stage.source_hash()
    {
        return Err("HDR dispatch arguments launch or original shader differs".into());
    }
    let local = ptr(request.user[2..].try_into().unwrap());
    let roots_size = if stage == Stage::Initial { 0x28 } else { 0x20 };
    let root = span(local, roots_size, 8)?;
    let mut local_words = [0; 0x28];
    read(
        ReadKind::Immutable,
        root.start,
        &mut local_words[..roots_size],
    )?;
    let args = describe_view(words(&local_words, 0), ARGUMENT_CONTROLS, ARGUMENT_BYTES)?;
    let counts = describe_view(words(&local_words, 0x10), COUNT_CONTROLS, COUNT_BYTES)?;
    let limit_range = if stage == Stage::Initial {
        let limit = ptr(words(&local_words, 0x20))
            .checked_add(0x18)
            .ok_or("8448 count-limit address overflows")?;
        Some(span(limit, 4, 4)?)
    } else {
        None
    };
    let mut independent: Vec<_> = [&root, &args, &counts]
        .into_iter()
        .chain(limit_range.iter())
        .collect();
    independent.sort_unstable_by_key(|range| range.start);
    if independent
        .windows(2)
        .any(|pair| pair[0].end > pair[1].start)
    {
        return Err("HDR dispatch argument resources overlap".into());
    }
    let limit = if let Some(range) = limit_range {
        let mut limit_word = [0; 4];
        read(ReadKind::Immutable, range.start, &mut limit_word)?;
        let limit = u32::from_le_bytes(limit_word);
        if limit != TILE_LIST_CAPACITY {
            return Err("8448 count limit differs from the checked list capacity".into());
        }
        Some(limit)
    } else {
        None
    };
    let mut argument_bytes = [0; ARGUMENT_BYTES];
    let mut count_bytes = [0; COUNT_BYTES];
    read(ReadKind::RetiredCounts, counts.start, &mut count_bytes)?;
    let in_capacity = match stage {
        Stage::Initial => words::<1>(&count_bytes, 0)[0] <= BB3B_CAPACITY,
        Stage::Followup => [0xc, 0x18]
            .into_iter()
            .all(|slot| words::<1>(&count_bytes, slot)[0] <= TILE_LIST_CAPACITY),
    };
    if !in_capacity {
        return Err("HDR dispatch arguments count exceeds the checked producer aperture".into());
    }
    read(ReadKind::ArgumentsPreimage, args.start, &mut argument_bytes)?;
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| words::<1>(word, 0)[0])
        .collect();
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    if !native.code.starts_with(&original) || native.vgprs != 4 || native.code.len() > 1024 {
        return Err("HDR dispatch arguments lowering differs from the checked program".into());
    }
    Ok(Plan {
        stage,
        native,
        ranges: [args, counts],
        arguments: argument_bytes,
        counts: count_bytes,
        limit,
    })
}

fn guarded<'d>(device: &'d Device, data: &[u8]) -> Result<Buffer<'d>, String> {
    let mut buffer = device.alloc((GUARD_BYTES * 2 + data.len()) as u64, DOMAIN_GTT)?;
    span(buffer.va, buffer.size as usize, 4096)?;
    let bytes = buffer.try_bytes()?;
    bytes.fill(GUARD);
    bytes[GUARD_BYTES..GUARD_BYTES + data.len()].copy_from_slice(data);
    Ok(buffer)
}

fn payload<'a>(buffer: &'a mut Buffer<'_>, bytes: usize) -> Result<&'a [u8], String> {
    let data = buffer.try_bytes()?;
    let end = GUARD_BYTES + bytes;
    if data[..GUARD_BYTES]
        .iter()
        .chain(&data[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("HDR dispatch argument output changed a guard region".into());
    }
    Ok(&data[GUARD_BYTES..end])
}

fn install_view(table: &mut [u8], offset: usize, va: u64, controls: [u32; 3]) {
    let [stride, count, format] = controls;
    write_words(
        table,
        offset,
        &[va as u32, (va >> 32) as u32 | stride << 16, count, format],
    );
}

fn expected(plan: &Plan) -> ([u8; ARGUMENT_BYTES], [u8; COUNT_BYTES]) {
    let mut args = plan.arguments;
    let mut counts = plan.counts;
    if let Some(limit) = plan.limit {
        let raw = words::<1>(&counts, 0)[0];
        write_words(&mut args, 0, &[raw.div_ceil(32), 1, 1]);
        write_words(&mut counts, 4, &[raw.min(limit)]);
    } else {
        for (argument, count) in [(0x20, 0xc), (0x40, 0x18)] {
            write_words(
                &mut args,
                argument,
                &[words::<1>(&counts, count)[0].div_ceil(32), 1, 1],
            );
        }
    }
    (args, counts)
}

/// Execute the original wave32 program and publish its checked outputs after retirement.
pub fn execute(device: &Device, plan: &Plan) -> Result<Vec<Output>, String> {
    let mut arguments = guarded(device, &plan.arguments)?;
    let mut counts = guarded(device, &plan.counts)?;
    let mut table = device.alloc(4096, DOMAIN_GTT)?;
    let mut program = device.alloc(4096, DOMAIN_GTT)?;
    span(table.va, table.size as usize, 4096)?;
    span(program.va, program.size as usize, 4096)?;
    let table_va = table.va;
    let mapped = table.try_bytes()?;
    install_view(
        mapped,
        0,
        arguments.va + GUARD_BYTES as u64,
        ARGUMENT_CONTROLS,
    );
    install_view(mapped, 0x10, counts.va + GUARD_BYTES as u64, COUNT_CONTROLS);
    if let Some(limit) = plan.limit {
        const CHILD_OFFSET: u64 = 0x100;
        let child = table_va + CHILD_OFFSET;
        write_words(mapped, 0x20, &[child as u32, (child >> 32) as u32]);
        write_words(mapped, CHILD_OFFSET as usize + 0x18, &[limit]);
    }
    program.try_dwords()?[..plan.native.code.len()].copy_from_slice(&plan.native.code);
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: program.va,
        rsrc1: (RSRC1 & !0x3f) | (pm4::rsrc1(plan.native.vgprs, true) & 0x3f),
        rsrc2: RSRC2,
        rsrc3: 0,
        groups: [1; 3],
        threads: [1; 3],
        user_data: vec![0, 0, table_va as u32, (table_va >> 32) as u32],
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let mut commands = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    commands.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &commands,
        stream.dw.len(),
        &[&commands, &program, &table, &arguments, &counts],
        Duration::from_secs(2),
    )?;
    if context.query_reset_flags()? != 0 || matches!(completion, Wait::TimedOut) {
        return Err("HDR dispatch argument GPU submission did not complete cleanly".into());
    }
    let (expected_arguments, expected_counts) = expected(plan);
    let actual_arguments = payload(&mut arguments, ARGUMENT_BYTES)?;
    let actual_counts = payload(&mut counts, COUNT_BYTES)?;
    if actual_arguments != expected_arguments || actual_counts != expected_counts {
        return Err("HDR dispatch argument result or untouched bytes differ".into());
    }
    let mut output = vec![Output {
        guest_va: plan.ranges[0].start,
        guest_bytes: actual_arguments.to_vec(),
    }];
    if plan.stage == Stage::Initial {
        output.push(Output {
            guest_va: plan.ranges[1].start,
            guest_bytes: actual_counts.to_vec(),
        });
    }
    Ok(output)
}
