//! Checked CS9164 radix pass on ordered Morton and histogram data.
//!
//! Three GPU dispatches compute the original stable permutation and tagged scratch
//! without cross-workgroup spinning or competing tile writers.

use crate::{
    amdgpu::{Buffer, Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_bvh_bounds::{MAX_TRIANGLES, morton},
    isa::rdna2,
    pm4,
};
pub use crate::{guest_bvh_bounds::Request, guest_dcc::Output};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 296;
const NATIVE_DWORDS: usize = 312;
const SOURCE_SHA: &str = "4eefd626276cd874c51027f661d743a7f0b6656cae2288ad1bab6fe2e5ccf566";
const NATIVE_SHA: &str = "9828eb0df3e6a5c5f74cbbe8c822452d1ea7c5097f2775feb9975ce8d741679b";
const THREADS: [u32; 3] = [256, 1, 1];
const RSRC: [u32; 3] = [0x402c_0084, 0x0003_0012, 0];
const CONTROL: u32 = 0x0800_0200;
const DIGITS: usize = 8;
const BINS: usize = 256;
const RECORDS_PER_GROUP: usize = 512;
const RECORD_BYTES: usize = morton::RECORD_BYTES;
const DESC_BYTES: usize = 40;
const ROW_BYTES: usize = BINS * size_of::<u32>();
const HISTOGRAM_BYTES: usize = DIGITS * ROW_BYTES;
const COUNTER_BYTES: u64 = (DIGITS * size_of::<u32>()) as u64;
const SCRATCH_TAG_SHIFT: u32 = 29;
const SCRATCH_VALUE_MASK: u32 = (1 << SCRATCH_TAG_SHIFT) - 1;
const VA_LIMIT: u64 = 1 << 48;
const PAGE_BYTES: u64 = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

/// Each role is supplied by the corresponding ordered writer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadKind {
    DescriptorBlock,
    MortonRecords,
    ScannedHistogram,
    Scratch,
    InitializedCounter,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Views {
    pub digit: u32,
    pub descriptor_block: Range<u64>,
    pub source: Range<u64>,
    pub destination: Range<u64>,
    pub prefix_row: Range<u64>,
    pub scratch: Range<u64>,
    pub counter: Range<u64>,
}

pub struct Plan {
    request: Request,
    views: Views,
    descriptors: [u8; DESC_BYTES],
    source: Vec<u8>,
    prefix: [u8; ROW_BYTES],
    scratch: Vec<u8>,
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

fn pointer(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn guarded_mapping(range: Range<u64>) -> Result<Range<u64>, String> {
    if range.start < 2 * PAGE_BYTES || range.end > VA_LIMIT - PAGE_BYTES {
        return Err("9164 guarded mapping exceeds the native aperture".into());
    }
    let start = (range.start & !(PAGE_BYTES - 1)) - PAGE_BYTES;
    Ok(start..range.end.next_multiple_of(PAGE_BYTES) + PAGE_BYTES)
}

fn mappings(views: &Views) -> Result<[Range<u64>; 2], String> {
    let records = guarded_mapping(
        views.source.start.min(views.destination.start)
            ..views.source.end.max(views.destination.end),
    )?;
    let job = guarded_mapping(views.descriptor_block.start..views.scratch.end + COUNTER_BYTES)?;
    if records.start < job.end && job.start < records.end {
        return Err("9164 Morton and radix-job mappings overlap".into());
    }
    Ok([records, job])
}

/// Authenticate the captured shader and the exact eight-pass ping-pong layout.
pub fn validate(request: &Request, shader: &[u32]) -> Result<Views, String> {
    let [
        job_lo,
        job_hi,
        src_lo,
        src_hi,
        dst_lo,
        dst_hi,
        records,
        groups,
        control,
    ] = request.user_data[..9].try_into().unwrap();
    let digit = control >> 28;
    if digit >= DIGITS as u32
        || (control & 0x0fff_ffff) != CONTROL
        || !(1..=morton::MAX_WORK_TRIANGLES).contains(&records)
        || groups != records.div_ceil(RECORDS_PER_GROUP as u32)
        || request.groups != [groups, 1, 1]
        || request.threads != THREADS
        || request.rsrc != RSRC
        || request.initiator != 0x41
        || job_hi > 0xffff
        || src_hi > 0xffff
        || dst_hi > 0xffff
        || job_lo & 7 != 0
        || (src_lo | dst_lo) & 3 != 0
    {
        return Err("9164 launch or user data differs from the checked radix pass".into());
    }

    let root = pointer(job_lo, job_hi);
    let source = pointer(src_lo, src_hi);
    let destination = pointer(dst_lo, dst_hi);
    let bytes = u64::from(records) * RECORD_BYTES as u64;
    if (digit % 2 == 0 && source + bytes != destination)
        || (digit % 2 != 0 && destination + bytes != source)
    {
        return Err("9164 Morton views differ from the checked pass parity".into());
    }
    let histogram = root + DESC_BYTES as u64;
    let prefix = histogram + u64::from(digit) * ROW_BYTES as u64;
    let scratch = histogram + HISTOGRAM_BYTES as u64;
    let counters = scratch + u64::from(groups) * ROW_BYTES as u64;
    let counter = counters + u64::from(digit) * 4;
    let views = Views {
        digit,
        descriptor_block: root..histogram,
        source: source..source + bytes,
        destination: destination..destination + bytes,
        prefix_row: prefix..prefix + ROW_BYTES as u64,
        scratch: scratch..counters,
        counter: counter..counter + 4,
    };
    mappings(&views)?;
    if shader.len() != SHADER_DWORDS || digest(shader) != SOURCE_SHA {
        return Err("9164 original shader differs from the verified program".into());
    }
    Ok(views)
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

fn validate_descriptors(views: &Views, descriptors: &[u8; DESC_BYTES]) -> Result<(), String> {
    let fields: [u32; 10] = std::array::from_fn(|i| word(&descriptors[i * 4..]));
    if fields[..4] != dword_view(views.descriptor_block.end, (DIGITS * BINS) as u32)
        || fields[4..8] != dword_view(views.scratch.end, DIGITS as u32)
        || fields[8..]
            != [
                views.scratch.start as u32,
                (views.scratch.start >> 32) as u32,
            ]
    {
        return Err("9164 descriptor block differs from the matching FC30/B696 job".into());
    }
    Ok(())
}

fn validate_morton(bytes: &[u8], count: u32) -> Result<(), String> {
    let triangle_limit = count.min(MAX_TRIANGLES);
    for (i, record) in bytes.chunks_exact(RECORD_BYTES).enumerate() {
        if (word(record) | word(&record[4..]) | word(&record[12..])) > 0x3fff_ffff
            || word(&record[8..]) >= triangle_limit
        {
            return Err(format!(
                "9164 Morton record {i} differs from the D53E format"
            ));
        }
    }
    Ok(())
}

fn digit_counts(records: &[u8], groups: u32, digit: usize) -> [u32; BINS] {
    let mut bins = [0u32; BINS];
    for row in records.chunks_exact(RECORD_BYTES) {
        bins[usize::from(row[digit])] += 1;
    }
    // Inactive lanes in the original final workgroup contribute 0xff keys.
    let padded = groups as usize * RECORDS_PER_GROUP - records.len() / RECORD_BYTES;
    bins[BINS - 1] += padded as u32;
    bins
}

fn validate_prefix(
    records: &[u8],
    groups: u32,
    digit: usize,
    prefix: &[u8; ROW_BYTES],
) -> Result<(), String> {
    let mut expected = 0;
    for (bin, count) in digit_counts(records, groups, digit).into_iter().enumerate() {
        if word(&prefix[bin * 4..]) != expected {
            return Err(format!(
                "9164 digit {digit}, bin {bin} differs from the retired B696 prefix"
            ));
        }
        expected += count;
    }
    Ok(())
}

fn complete_tag(digit: usize) -> u32 {
    (((digit as u32 & 1) << 2) | 2) << SCRATCH_TAG_SHIFT
}

fn validate_previous_scratch(
    records: &[u8],
    groups: u32,
    digit: usize,
    scratch: &[u8],
) -> Result<(), String> {
    if digit == 0 {
        if scratch.iter().any(|&byte| byte != 0) {
            return Err("9164 first pass needs its retired zero scratch".into());
        }
        return Ok(());
    }

    let tag = complete_tag(digit - 1);
    let totals = digit_counts(records, groups, digit - 1);
    let mut prior = [0u32; BINS];
    for (tile, input) in scratch.chunks_exact(ROW_BYTES).enumerate() {
        let mut changed = 0;
        for (bin, counter) in input.chunks_exact(4).enumerate() {
            let packed = word(counter);
            let value = packed & SCRATCH_VALUE_MASK;
            if packed & !SCRATCH_VALUE_MASK != tag || !(prior[bin]..=totals[bin]).contains(&value) {
                return Err(format!(
                    "9164 retired scratch has incorrect tile {tile}, bin {bin}"
                ));
            }
            changed += value - prior[bin];
            prior[bin] = value;
        }
        if changed != RECORDS_PER_GROUP as u32 {
            return Err(format!(
                "9164 retired scratch tile {tile} differs from the padded count"
            ));
        }
    }
    if prior != totals {
        return Err("9164 retired scratch totals differ from the previous pass".into());
    }
    Ok(())
}

pub fn prepare(
    request: &Request,
    shader: &[u32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let views = validate(request, shader)?;
    let native = rdna2::lower(shader)?;
    rdna2::verify(shader, &native)?;
    if native.code.len() != NATIVE_DWORDS
        || native.vgprs != 20
        || !native.code.starts_with(shader)
        || digest(&native.code) != NATIVE_SHA
    {
        return Err("9164 native shader differs from the verified program".into());
    }

    let mut read_exact = |role, range: &Range<u64>, output: &mut [u8]| {
        read(role, range.start, output).map_err(|error| format!("9164 ordered {role:?}: {error}"))
    };
    let mut descriptors = [GUARD; DESC_BYTES];
    read_exact(
        ReadKind::DescriptorBlock,
        &views.descriptor_block,
        &mut descriptors,
    )?;
    validate_descriptors(&views, &descriptors)?;
    let mut source = vec![GUARD; (views.source.end - views.source.start) as usize];
    read_exact(ReadKind::MortonRecords, &views.source, &mut source)?;
    validate_morton(&source, request.user_data[6])?;
    let mut prefix = [GUARD; ROW_BYTES];
    read_exact(ReadKind::ScannedHistogram, &views.prefix_row, &mut prefix)?;
    let groups = request.groups[0];
    let digit = views.digit as usize;
    validate_prefix(&source, groups, digit, &prefix)?;
    let mut scratch = vec![GUARD; (views.scratch.end - views.scratch.start) as usize];
    read_exact(ReadKind::Scratch, &views.scratch, &mut scratch)?;
    validate_previous_scratch(&source, groups, digit, &scratch)?;
    let mut counter = [GUARD; 4];
    read_exact(ReadKind::InitializedCounter, &views.counter, &mut counter)?;
    if word(&counter) != 0 {
        return Err("9164 current digit counter requires its retired zero".into());
    }

    Ok(Plan {
        request: *request,
        views,
        descriptors,
        source,
        prefix,
        scratch,
    })
}

fn indices(mapping: &Range<u64>, resource: &Range<u64>) -> Range<usize> {
    (resource.start - mapping.start) as usize..(resource.end - mapping.start) as usize
}

fn verify_morton_sort(plan: &Plan, actual: &[u8]) -> Result<(), String> {
    let digit = plan.views.digit as usize;
    let mut next: [usize; BINS] = std::array::from_fn(|bin| word(&plan.prefix[bin * 4..]) as usize);
    for (input_index, row) in plan.source.chunks_exact(RECORD_BYTES).enumerate() {
        let cursor = &mut next[usize::from(row[digit])];
        let begin = *cursor * RECORD_BYTES;
        if actual[begin..begin + RECORD_BYTES] != *row {
            return Err(format!(
                "9164 digit {digit} differs from stable Morton order for input {input_index}, output {cursor}"
            ));
        }
        *cursor += 1;
    }
    Ok(())
}

fn verify_scratch(plan: &Plan, actual: &[u8]) -> Result<(), String> {
    let digit = plan.views.digit as usize;
    let tag = complete_tag(digit);
    let mut prefix = [0u32; BINS];
    for (tile, (source, scratch)) in plan
        .source
        .chunks(RECORDS_PER_GROUP * RECORD_BYTES)
        .zip(actual.chunks_exact(ROW_BYTES))
        .enumerate()
    {
        let counts = digit_counts(source, 1, digit);
        for (bin, count) in counts.into_iter().enumerate() {
            prefix[bin] += count;
            let packed = word(&scratch[bin * 4..]);
            let expected = tag | prefix[bin];
            if packed != expected {
                return Err(format!(
                    "9164 digit {digit}, tile {tile}, bin {bin} scratch {packed:#x} differs from {expected:#x}"
                ));
            }
        }
    }
    Ok(())
}

fn outside_unchanged(actual: &[u8], expected: &[u8], excluded: &[Range<usize>]) -> bool {
    let mut from = 0;
    for range in excluded {
        if actual[from..range.start] != expected[from..range.start] {
            return false;
        }
        from = range.end;
    }
    actual[from..] == expected[from..]
}

const TILE_HISTOGRAM: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/guest_bvh_radix_tile_histogram.bin"
));
const TILE_PREFIX: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/guest_bvh_radix_tile_prefix.bin"));
const STABLE_SCATTER: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/guest_bvh_radix_stable_scatter.bin"
));

fn compute_barrier(stream: &mut pm4::Stream) {
    // A compute partial flush followed by the Raphael full-range GCR acquire.
    stream.dw.extend([
        0xc0004600,
        0x407,
        0xc0065800,
        0,
        0xffff_ffff,
        0x01ff_ffff,
        0,
        0,
        10,
        0xc3b1,
    ]);
}

fn emit_radix_pass<'d>(
    device: &'d Device,
    plan: &Plan,
    stream: &mut pm4::Stream,
) -> Result<Vec<Buffer<'d>>, String> {
    let mut user = Vec::with_capacity(14);
    for range in [
        &plan.views.source,
        &plan.views.destination,
        &plan.views.prefix_row,
        &plan.views.scratch,
        &plan.views.counter,
    ] {
        user.extend([range.start as u32, (range.start >> 32) as u32]);
    }
    user.extend([
        plan.request.user_data[6],
        plan.request.groups[0],
        plan.views.digit,
        0,
    ]);
    let launches = [
        (TILE_HISTOGRAM, 6, plan.request.groups, true),
        (TILE_PREFIX, 5, [1, 1, 1], false),
        (STABLE_SCATTER, 16, plan.request.groups, true),
    ];
    let mut shaders = Vec::new();
    for (shader, vgprs, groups, uses_tile_id) in launches {
        let code: Vec<_> = shader.chunks_exact(4).map(word).collect();
        let code = device.alloc_shader(&code)?;
        pm4::Dispatch {
            code_va: code.va,
            rsrc1: pm4::rsrc1(vgprs, false),
            rsrc2: pm4::rsrc2(user.len() as u32, [uses_tile_id, false, false], 0),
            rsrc3: 0,
            threads: plan.request.threads,
            groups,
            user_data: user.clone(),
            wave32: false,
        }
        .emit(stream);
        compute_barrier(stream);
        shaders.push(code);
    }
    Ok(shaders)
}

/// Runs one bounded native radix pass using three ordered GPU dispatches.
/// Only destination records, scratch and the digit counter are returned, after
/// both guarded allocations and the complete result verify.
pub fn execute(device: &Device, context: &Context<'_>, plan: &Plan) -> Result<[Output; 3], String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting 9164 context reset".into());
    }
    let views = &plan.views;
    let [records_map, job_map] = mappings(views)?;
    let mut records = device.alloc_at(
        records_map.end - records_map.start,
        DOMAIN_GTT,
        Some(records_map.start),
    )?;
    let mut job = device.alloc_at(job_map.end - job_map.start, DOMAIN_GTT, Some(job_map.start))?;
    if records.va != records_map.start || job.va != job_map.start {
        return Err("9164 private mapping moved from the checked addresses".into());
    }

    let destination = indices(&records_map, &views.destination);
    let mut records_before = vec![GUARD; records.try_bytes()?.len()];
    records_before[indices(&records_map, &views.source)].copy_from_slice(&plan.source);
    records.try_bytes()?.copy_from_slice(&records_before);
    let scratch = indices(&job_map, &views.scratch);
    let counter = indices(&job_map, &views.counter);
    let mut job_before = vec![GUARD; job.try_bytes()?.len()];
    job_before[indices(&job_map, &views.descriptor_block)].copy_from_slice(&plan.descriptors);
    job_before[indices(&job_map, &views.prefix_row)].copy_from_slice(&plan.prefix);
    job_before[scratch.clone()].copy_from_slice(&plan.scratch);
    job_before[counter.clone()].fill(0);
    job.try_bytes()?.copy_from_slice(&job_before);

    let mut stream = pm4::Stream::default();
    let shaders = emit_radix_pass(device, plan, &mut stream)?;
    if shaders
        .iter()
        .any(|code| code.va == 0 || code.va >= VA_LIMIT || !code.va.is_multiple_of(256))
    {
        return Err("9164 program address is outside the native aperture".into());
    }
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut buffers = vec![&ib, &records, &job];
    buffers.extend(shaders.iter());
    let status = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &buffers, TIMEOUT)?;
    let reset = context.query_reset_flags()?;
    if !matches!(status, Wait::Done(_)) || reset != 0 {
        return Err(format!(
            "9164 did not complete cleanly ({status:?}, reset {reset:#x})"
        ));
    }

    let records_after = records.try_bytes()?;
    let job_after = job.try_bytes()?;
    if !outside_unchanged(
        records_after,
        &records_before,
        std::slice::from_ref(&destination),
    ) || !outside_unchanged(job_after, &job_before, &[scratch.clone(), counter.clone()])
    {
        return Err("9164 changed an immutable input or a guard".into());
    }
    let result = &records_after[destination];
    let scratch = &job_after[scratch];
    let counter = &job_after[counter];
    if word(counter) != plan.request.groups[0] {
        return Err("9164 digit counter did not retire exactly one ordinal per group".into());
    }
    verify_scratch(plan, scratch)?;
    verify_morton_sort(plan, result)?;
    Ok([
        Output {
            guest_va: views.destination.start,
            guest_bytes: result.to_vec(),
        },
        Output {
            guest_va: views.scratch.start,
            guest_bytes: scratch.to_vec(),
        },
        Output {
            guest_va: views.counter.start,
            guest_bytes: counter.to_vec(),
        },
    ])
}
