//! Original FC30 radix histogram over ordered D53E Morton records.

use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_bvh_bounds::{MAX_TRIANGLES, morton},
    isa::rdna2,
    pm4,
};
pub use crate::{guest_bvh_bounds::Request, guest_dcc::Output};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 120;
const NATIVE_DWORDS: usize = 136;
const SOURCE_SHA: &str = "15e5e0e60a3c725f85b4709b7b909e71b7021928f1056eea221dce5e43760cee";
const NATIVE_SHA: &str = "0f1ee38954048d364a068b72c73211b8a9c90c33c7cbc01561e8750c388b82b6";
const THREADS: [u32; 3] = [256, 1, 1];
const RSRC: [u32; 3] = [0x402c_0081, 0x0008_0092, 0];
const RECORDS_PER_GROUP: u32 = 512;
const DIGITS: usize = 8;
const BINS: usize = 256;
const HISTOGRAM_BYTES: usize = DIGITS * BINS * size_of::<u32>();
const SCRATCH_BYTES_PER_GROUP: u64 = 1024;
const COUNTER_BYTES: u64 = (DIGITS * size_of::<u32>()) as u64;
const DESCRIPTOR_BYTES: usize = 40;
const VA_LIMIT: u64 = 1 << 48;
const PAGE_BYTES: u64 = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

/// Ordered input roles. The caller must prove retirement and ownership.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadKind {
    DescriptorBlock,
    MortonRecords,
    InitializedHistogram,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Views {
    pub descriptor_block: Range<u64>,
    pub morton_records: Range<u64>,
    /// Histogram, per-workgroup scratch, and digit counters, in that order.
    pub outputs: [Range<u64>; 3],
}

pub struct Plan {
    request: Request,
    views: Views,
    descriptors: [u8; DESCRIPTOR_BYTES],
    morton: Vec<u8>,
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

fn pointer(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn guarded_mapping(range: &Range<u64>) -> Result<Range<u64>, String> {
    if range.start < 2 * PAGE_BYTES || range.end > VA_LIMIT - PAGE_BYTES {
        return Err("FC30 guarded mapping exceeds the native aperture".into());
    }
    let start = (range.start & !(PAGE_BYTES - 1)) - PAGE_BYTES;
    let end = range.end.next_multiple_of(PAGE_BYTES) + PAGE_BYTES;
    Ok(start..end)
}

fn output_range(views: &Views) -> Range<u64> {
    views.descriptor_block.start..views.outputs[2].end
}

fn validate_launch(request: &Request) -> Result<Views, String> {
    let [
        root_lo,
        root_hi,
        morton_lo,
        morton_hi,
        _,
        _,
        records,
        groups,
        control,
    ] = request.user_data[..9].try_into().unwrap();
    if !(1..=morton::MAX_WORK_TRIANGLES).contains(&records)
        || groups != records.div_ceil(RECORDS_PER_GROUP)
        || request.groups != [groups, 1, 1]
        || request.threads != THREADS
        || request.rsrc != RSRC
        || request.initiator != 0x41
        || control != 0x0800_0200
        || root_hi > 0xffff
        || morton_hi > 0xffff
        || root_lo & 7 != 0
        || morton_lo & 3 != 0
    {
        return Err("FC30 launch or user data differs from the checked radix profile".into());
    }

    let root = pointer(root_lo, root_hi);
    let morton = pointer(morton_lo, morton_hi);
    let histogram = root + DESCRIPTOR_BYTES as u64;
    let scratch = histogram + HISTOGRAM_BYTES as u64;
    let counters = scratch + u64::from(groups) * SCRATCH_BYTES_PER_GROUP;
    let views = Views {
        descriptor_block: root..histogram,
        morton_records: morton..morton + u64::from(records) * morton::RECORD_BYTES as u64,
        outputs: [
            histogram..scratch,
            scratch..counters,
            counters..counters + COUNTER_BYTES,
        ],
    };
    let source = guarded_mapping(&views.morton_records)?;
    let destination = guarded_mapping(&output_range(&views))?;
    if source.start < destination.end && destination.start < source.end {
        return Err("FC30 Morton input and job mappings overlap".into());
    }
    Ok(views)
}

/// Authenticates the shader and describes the bounded views from the launch.
/// The descriptor block is verified against these views by `prepare`.
pub fn validate(request: &Request, shader: &[u32]) -> Result<Views, String> {
    let views = validate_launch(request)?;
    if shader.len() != SHADER_DWORDS || digest(shader) != SOURCE_SHA {
        return Err("FC30 original shader differs from the verified program".into());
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

fn validate_descriptors(views: &Views, descriptors: &[u8; DESCRIPTOR_BYTES]) -> Result<(), String> {
    let fields: [u32; 10] = std::array::from_fn(|i| word(&descriptors[i * 4..]));
    let [histogram, scratch, counters] = &views.outputs;
    if fields[..4] != dword_view(histogram.start, (DIGITS * BINS) as u32)
        || fields[4..8] != dword_view(counters.start, DIGITS as u32)
        || fields[8..] != [scratch.start as u32, (scratch.start >> 32) as u32]
    {
        return Err(
            "FC30 histogram, scratch or counter descriptor differs from the verified layout".into(),
        );
    }
    Ok(())
}

fn validate_morton(bytes: &[u8], count: u32) -> Result<(), String> {
    const MASK: u32 = 0x3fff_ffff;
    let triangle_limit = count.min(MAX_TRIANGLES);
    for (index, record) in bytes.chunks_exact(morton::RECORD_BYTES).enumerate() {
        // The D53E bounds path requires finite geometry. Local triangle
        // ordinals can restart at each retired producer slice.
        if (word(record) | word(&record[4..]) | word(&record[12..])) > MASK
            || word(&record[8..]) >= triangle_limit
        {
            return Err(format!(
                "FC30 record {index} differs from the ordered D53E format"
            ));
        }
    }
    Ok(())
}

/// Captures the ordered descriptor, Morton table and initialized histogram.
/// The histogram, scratch and counter results are computed by the native shader.
pub fn prepare(
    request: &Request,
    shader: &[u32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let views = validate(request, shader)?;
    let native = rdna2::lower(shader)?;
    rdna2::verify(shader, &native)?;
    if native.code.len() != NATIVE_DWORDS
        || native.vgprs != 6
        || !native.code.starts_with(shader)
        || digest(&native.code) != NATIVE_SHA
    {
        return Err("FC30 native shader differs from the verified program".into());
    }

    let mut descriptors = [GUARD; DESCRIPTOR_BYTES];
    read(
        ReadKind::DescriptorBlock,
        views.descriptor_block.start,
        &mut descriptors,
    )
    .map_err(|err| format!("FC30 ordered descriptor block: {err}"))?;
    validate_descriptors(&views, &descriptors)?;

    let mut histogram = vec![GUARD; HISTOGRAM_BYTES];
    read(
        ReadKind::InitializedHistogram,
        views.outputs[0].start,
        &mut histogram,
    )
    .map_err(|err| format!("FC30 ordered zero histogram: {err}"))?;
    if histogram.iter().any(|&byte| byte != 0) {
        return Err("FC30 histogram requires the retired zero initializer".into());
    }
    let mut morton = vec![GUARD; (views.morton_records.end - views.morton_records.start) as usize];
    read(
        ReadKind::MortonRecords,
        views.morton_records.start,
        &mut morton,
    )
    .map_err(|err| format!("FC30 ordered D53E records: {err}"))?;
    validate_morton(&morton, request.user_data[6])?;
    Ok(Plan {
        request: *request,
        views,
        descriptors,
        morton,
        native: native.code,
    })
}

fn mapped_indices(mapping: &Range<u64>, range: &Range<u64>) -> Range<usize> {
    (range.start - mapping.start) as usize..(range.end - mapping.start) as usize
}

fn guards_unchanged(bytes: &[u8], active: Range<usize>) -> bool {
    bytes[..active.start]
        .iter()
        .chain(&bytes[active.end..])
        .all(|&byte| byte == GUARD)
}

#[derive(Debug)]
enum AttemptError {
    Fatal(String),
    Counts(String),
}

impl From<String> for AttemptError {
    fn from(message: String) -> Self {
        Self::Fatal(message)
    }
}

fn verify_histogram(morton: &[u8], groups: u32, histogram: &[u8]) -> Result<(), AttemptError> {
    if histogram.len() != HISTOGRAM_BYTES {
        return Err(AttemptError::Fatal(
            "FC30 returned an incorrect histogram extent".into(),
        ));
    }
    let mut expected = [[0u32; BINS]; DIGITS];
    for record in morton.chunks_exact(morton::RECORD_BYTES) {
        for (bins, &digit) in expected.iter_mut().zip(&record[..DIGITS]) {
            bins[digit as usize] += 1;
        }
    }
    // Missing records in the last workgroup are counted as eight 0xff bytes.
    let padded = groups * RECORDS_PER_GROUP - (morton.len() / morton::RECORD_BYTES) as u32;
    for bins in &mut expected {
        bins[BINS - 1] += padded;
    }
    if let Some((index, (actual, expected))) = histogram
        .chunks_exact(4)
        .map(word)
        .zip(expected.into_iter().flatten())
        .enumerate()
        .find(|&(_, (actual, expected))| actual != expected)
    {
        return Err(AttemptError::Counts(format!(
            "FC30 digit {}, bin {} differs from the retired-record histogram ({actual} vs {expected})",
            index / BINS,
            index % BINS
        )));
    }
    Ok(())
}

/// Runs FC30 against guarded private copies at their original shader addresses.
/// Only the three fully verified regions are returned for ordered publication.
pub fn execute(device: &Device, context: &Context<'_>, plan: &Plan) -> Result<[Output; 3], String> {
    retry_count_mismatch(|| execute_once(device, context, plan))
}

fn retry_count_mismatch<T>(
    mut attempt: impl FnMut() -> Result<T, AttemptError>,
) -> Result<T, String> {
    let first = match attempt() {
        Ok(output) => return Ok(output),
        Err(AttemptError::Fatal(error)) => return Err(error),
        Err(AttemptError::Counts(error)) => error,
    };
    // The earlier private mappings have been released. Recreate and initialize
    // them from the same immutable ordered plan before submitting a second IB.
    match attempt() {
        Ok(output) => Ok(output),
        Err(AttemptError::Counts(error) | AttemptError::Fatal(error)) => Err(format!(
            "FC30 retry after a histogram mismatch failed ({first}). {error}"
        )),
    }
}

fn execute_once(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
) -> Result<[Output; 3], AttemptError> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err(AttemptError::Fatal("preexisting FC30 context reset".into()));
    }

    let source_mapping = guarded_mapping(&plan.views.morton_records)?;
    let destination = output_range(&plan.views);
    let output_mapping = guarded_mapping(&destination)?;
    let mut source = device.alloc_at(
        source_mapping.end - source_mapping.start,
        DOMAIN_GTT,
        Some(source_mapping.start),
    )?;
    let mut output = device.alloc_at(
        output_mapping.end - output_mapping.start,
        DOMAIN_GTT,
        Some(output_mapping.start),
    )?;
    if source.va != source_mapping.start || output.va != output_mapping.start {
        return Err(AttemptError::Fatal(
            "FC30 private mapping moved from the shader address".into(),
        ));
    }
    let source_active = mapped_indices(&source_mapping, &plan.views.morton_records);
    let output_active = mapped_indices(&output_mapping, &destination);
    let descriptors = mapped_indices(&output_mapping, &plan.views.descriptor_block);
    let ranges = plan
        .views
        .outputs
        .each_ref()
        .map(|range| mapped_indices(&output_mapping, range));
    let source_bytes = source.try_bytes()?;
    source_bytes.fill(GUARD);
    source_bytes[source_active.clone()].copy_from_slice(&plan.morton);
    let output_bytes = output.try_bytes()?;
    output_bytes.fill(GUARD);
    output_bytes[descriptors.clone()].copy_from_slice(&plan.descriptors);
    output_bytes[ranges[0].clone()].fill(0);

    let code = device.alloc_shader(&plan.native)?;
    if code.va == 0 || code.va >= VA_LIMIT || !code.va.is_multiple_of(256) {
        return Err(AttemptError::Fatal(
            "FC30 program address is outside the native aperture".into(),
        ));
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
        user_data: plan.request.user_data[..9].to_vec(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completed = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &source, &output],
        TIMEOUT,
    )?;
    let reset = context.query_reset_flags()?;
    if !matches!(completed, Wait::Done(_)) || reset != 0 {
        return Err(AttemptError::Fatal(format!(
            "FC30 did not complete cleanly ({completed:?}, reset {reset:#x})"
        )));
    }

    let source_bytes = source.try_bytes()?;
    let output_bytes = output.try_bytes()?;
    if !guards_unchanged(source_bytes, source_active.clone())
        || !guards_unchanged(output_bytes, output_active)
        || source_bytes[source_active] != plan.morton
        || output_bytes[descriptors] != plan.descriptors
    {
        return Err(AttemptError::Fatal(
            "FC30 changed its immutable input or a guard".into(),
        ));
    }
    if output_bytes[ranges[1].start..ranges[2].end]
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err(AttemptError::Fatal(
            "FC30 did not fully clear its scratch and digit counters".into(),
        ));
    }
    verify_histogram(
        &plan.morton,
        plan.request.groups[0],
        &output_bytes[ranges[0].clone()],
    )?;
    Ok(std::array::from_fn(|i| Output {
        guest_va: plan.views.outputs[i].start,
        guest_bytes: output_bytes[ranges[i].clone()].to_vec(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_every_digit_and_padding_bin() {
        let morton = [3, 17, 41, 5, 11, 7, 5, 2, 6, 8, 9, 10, 12, 14, 16, 18];
        let mut counts = [0; HISTOGRAM_BYTES];
        for (digit, &value) in morton[..DIGITS].iter().enumerate() {
            let bin = (digit * BINS + value as usize) * 4;
            let padding = (digit * BINS + BINS - 1) * 4;
            counts[bin..bin + 4].copy_from_slice(&1u32.to_le_bytes());
            counts[padding..padding + 4].copy_from_slice(&511u32.to_le_bytes());
        }
        assert!(verify_histogram(&morton, 1, &counts).is_ok());
        assert!(matches!(
            verify_histogram(&morton, 1, &counts[..HISTOGRAM_BYTES - 4]),
            Err(AttemptError::Fatal(_))
        ));
        counts[HISTOGRAM_BYTES - 4] ^= 1;
        assert!(matches!(
            verify_histogram(&morton, 1, &counts),
            Err(AttemptError::Counts(_))
        ));
    }

    #[test]
    fn retries_only_completed_histogram_comparisons_once() {
        let mut attempts = 0;
        assert_eq!(
            retry_count_mismatch(|| {
                attempts += 1;
                if attempts == 1 {
                    Err(AttemptError::Counts("incorrect count".into()))
                } else {
                    Ok(42)
                }
            }),
            Ok(42),
        );
        assert_eq!(attempts, 2);

        for message in ["reset", "guard", "immutable input", "counter", "extent"] {
            let mut attempts = 0;
            let result: Result<(), _> = retry_count_mismatch(|| {
                attempts += 1;
                Err(AttemptError::Fatal(message.into()))
            });
            assert_eq!(result, Err(message.into()));
            assert_eq!(attempts, 1);
        }

        let mut attempts = 0;
        let result: Result<(), _> = retry_count_mismatch(|| {
            attempts += 1;
            Err(AttemptError::Counts(format!("mismatch {attempts}")))
        });
        let error = result.unwrap_err();
        assert!(error.contains("mismatch 1") && error.contains("mismatch 2"));
        assert_eq!(attempts, 2);
    }
}
