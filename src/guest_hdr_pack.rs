//! Checked 8DE9 GPU bucket packing in the HDR compute path.

use crate::{
    amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait},
    gfx::raphael_ring,
    guest_dcc::Output,
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 132 * 4;
pub const COUNT_BYTES: usize = 22 * 4;
const SOURCE_SHA: &str = "f7604dca0d6ceb92891cf6862ef2ab447f4b6ec1f48b60b91173b8f3db3100c3";
const THREADS: [u32; 3] = [256, 1, 1];
const REGISTERS: [u32; 4] = [0x8041, 0x402c0081, 0x0002808a, 0];
const GUARD_BYTES: usize = 4096;
const GUARD_VALUE: u8 = 0x6a;
const ADDRESS_LIMIT: u64 = 1 << 48;

#[derive(Clone, Copy)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub start: [u32; 3],
    /// Initiator, RSRC1, RSRC2, RSRC3.
    pub registers: [u32; 4],
    pub user: [u32; 5],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    Immutable,
    RetiredInput,
    RetiredCounts,
    OutputPreimage,
}

struct Binding {
    range: Range<u64>,
    descriptor: [u32; 4],
    bytes: Vec<u8>,
}

pub struct Plan {
    native: rdna2::Lowered,
    input: Binding,
    output: Binding,
    counts: Binding,
    slot: u32,
    active_bytes: usize,
}

impl Plan {
    pub fn input_range(&self) -> &Range<u64> {
        &self.input.range
    }

    pub fn output_range(&self) -> &Range<u64> {
        &self.output.range
    }

    pub fn counts_range(&self) -> &Range<u64> {
        &self.counts.range
    }

    pub fn count_slot(&self) -> u32 {
        self.slot
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn pair(low: u32, high: u32) -> u64 {
    u64::from(low) | u64::from(high) << 32
}

fn span(address: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    if address < GUARD_BYTES as u64
        || !address.is_multiple_of(alignment)
        || address >= ADDRESS_LIMIT
        || bytes as u64 > ADDRESS_LIMIT - address
    {
        return Err(format!("invalid HDR pack range {address:#x}+{bytes:#x}"));
    }
    Ok(address..address + bytes as u64)
}

fn binding(table: &[u8], offset: usize, records: u32) -> Result<Binding, String> {
    let descriptor = std::array::from_fn(|i| word(table, offset + i * 4));
    if [descriptor[1] >> 16, descriptor[2], descriptor[3]] != [4, records, 0x14204] {
        return Err(format!(
            "HDR pack V# at {offset:#x} differs from the checked format and extent"
        ));
    }
    let bytes = records as usize * 4;
    let range = span(pair(descriptor[0], descriptor[1] & 0xffff), bytes, 4)?;
    Ok(Binding {
        range,
        descriptor,
        bytes: vec![0; bytes],
    })
}

/// The caller supplies authenticated immutable descriptors, current ordered producer bytes,
/// and the existing destination allocation. The original shader walks the records on Radeon.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let slot = request.user[4];
    let capacity = match slot {
        0 => 0x28000u32,
        3 | 6 => 0x1000,
        _ => return Err("HDR pack count slot differs from the checked layout".into()),
    };
    if request.groups != [1; 3]
        || request.threads != THREADS
        || request.start != [0; 3]
        || request.registers != REGISTERS
        || shader.len() != SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SOURCE_SHA
    {
        return Err("HDR pack launch or original shader differs".into());
    }
    let mut table = [0; 0x30];
    let local = span(pair(request.user[2], request.user[3]), table.len(), 8)?;
    read(ReadKind::Immutable, local.start, &mut table)?;
    let mut input = binding(&table, 0, capacity)?;
    let mut output = binding(&table, 0x10, capacity)?;
    let mut counts = binding(&table, 0x20, 22)?;
    let mut ranges = [&local, &input.range, &output.range, &counts.range];
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err("HDR pack source, destination, counters or table overlap".into());
    }
    read(
        ReadKind::RetiredCounts,
        counts.range.start,
        &mut counts.bytes,
    )?;
    let active = word(&counts.bytes, slot as usize * 4);
    if active > capacity {
        return Err("HDR pack active count exceeds its checked record aperture".into());
    }
    read(ReadKind::RetiredInput, input.range.start, &mut input.bytes)?;
    read(
        ReadKind::OutputPreimage,
        output.range.start,
        &mut output.bytes,
    )?;

    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    if native.code.len() > 1024 {
        return Err("lowered HDR pack shader does not fit its checked program allocation".into());
    }
    Ok(Plan {
        native,
        input,
        output,
        counts,
        slot,
        active_bytes: active as usize * 4,
    })
}

fn stage_buffer<'d>(device: &'d Device, bytes: &[u8]) -> Result<Buffer<'d>, String> {
    let mut buffer = device.alloc((bytes.len() + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    span(buffer.va, buffer.size as usize, GUARD_BYTES as u64)?;
    let storage = buffer.try_bytes()?;
    storage.fill(GUARD_VALUE);
    storage[GUARD_BYTES..GUARD_BYTES + bytes.len()].copy_from_slice(bytes);
    Ok(buffer)
}

fn checked_payload<'a>(buffer: &'a mut Buffer<'_>, bytes: usize) -> Result<&'a [u8], String> {
    let storage = buffer.try_bytes()?;
    let end = GUARD_BYTES + bytes;
    if storage[..GUARD_BYTES]
        .iter()
        .chain(&storage[end..])
        .any(|&byte| byte != GUARD_VALUE)
    {
        return Err("HDR pack shader changed a guard region".into());
    }
    Ok(&storage[GUARD_BYTES..end])
}

fn retarget(table: &mut [u32], binding: &Binding, buffer: &Buffer<'_>) {
    let va = buffer.va + GUARD_BYTES as u64;
    table.copy_from_slice(&binding.descriptor);
    table[0] = va as u32;
    table[1] = (table[1] & 0xffff0000) | (va >> 32) as u32;
}

/// Return the packed destination only after native retirement and untouched-range checks.
pub fn execute(device: &Device, plan: &Plan) -> Result<Output, String> {
    let mut input = stage_buffer(device, &plan.input.bytes)?;
    let mut output = stage_buffer(device, &plan.output.bytes)?;
    let mut counts = stage_buffer(device, &plan.counts.bytes)?;
    let mut table = device.alloc(4096, DOMAIN_GTT)?;
    let mut program = device.alloc(4096, DOMAIN_GTT)?;
    span(table.va, table.size as usize, 4096)?;
    span(program.va, program.size as usize, 4096)?;
    let descriptors = table.try_dwords()?;
    retarget(&mut descriptors[0..4], &plan.input, &input);
    retarget(&mut descriptors[4..8], &plan.output, &output);
    retarget(&mut descriptors[8..12], &plan.counts, &counts);
    program.try_dwords()?[..plan.native.code.len()].copy_from_slice(&plan.native.code);

    let ring = raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: program.va,
        rsrc1: (REGISTERS[1] & !0x3f) | (pm4::rsrc1(plan.native.vgprs, true) & 0x3f),
        rsrc2: REGISTERS[2],
        rsrc3: 0,
        groups: [1; 3],
        threads: THREADS,
        user_data: vec![0, 0, table.va as u32, (table.va >> 32) as u32, plan.slot],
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
        &[&commands, &program, &table, &input, &output, &counts],
        Duration::from_secs(2),
    )?;
    if context.query_reset_flags()? != 0 || matches!(completion, Wait::TimedOut) {
        return Err("HDR pack GPU submission did not complete cleanly".into());
    }

    if checked_payload(&mut counts, plan.counts.bytes.len())? != plan.counts.bytes
        || checked_payload(&mut input, plan.input.bytes.len())? != plan.input.bytes
    {
        return Err("HDR pack shader modified its immutable inputs".into());
    }
    let packed = checked_payload(&mut output, plan.output.bytes.len())?;
    if packed[plan.active_bytes..] != plan.output.bytes[plan.active_bytes..] {
        return Err("HDR pack shader modified the inactive destination suffix".into());
    }
    Ok(Output {
        guest_va: plan.output.range.start,
        guest_bytes: packed.to_vec(),
    })
}
