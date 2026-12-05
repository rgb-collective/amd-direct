//! The captured scene dispatch pair: initialize two indirect arguments, then
//! partition all 256 grid coordinates into a private two-bucket worklist.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const COUNTER_DWORDS: usize = 12;
pub const WORKLIST_DWORDS: usize = 316;
pub const COUNTERS_BYTES: usize = 64;
pub const LIST_BYTES: usize = 2048;
const RESET_SHA256: [u8; 32] = [
    0x12, 0xd0, 0x54, 0x53, 0x3f, 0xb4, 0x76, 0x80, 0x04, 0xa5, 0x5b, 0x4f, 0x15, 0x37, 0xa9, 0x97,
    0xa8, 0x02, 0x96, 0x62, 0xf8, 0x2e, 0x50, 0x03, 0x0e, 0x5d, 0x5d, 0x96, 0x10, 0x1c, 0x8f, 0x95,
];
const WORKLIST_SHA256: [u8; 32] = [
    0xd8, 0x2c, 0x03, 0x90, 0xa2, 0xbc, 0x37, 0x77, 0xd1, 0x20, 0x8d, 0xfd, 0x33, 0x09, 0xce, 0xfb,
    0x1e, 0xbf, 0x2a, 0x9e, 0x65, 0xd2, 0xb9, 0xc5, 0xd6, 0x61, 0x08, 0x52, 0x21, 0xb3, 0xcd, 0x2a,
];
const RESET_RSRC: [u32; 3] = [0x402c_0000, 0x8, 0];
const WORKLIST_RSRC: [u32; 3] = [0x402c_01c2, 0x988, 0];
const WORKLIST_NATIVE_RSRC1: u32 = 0x402c_01c3;
const INITIATOR: u32 = 0x41;
const SIDE: usize = 16;
const BUCKET_SIZE: usize = SIDE * SIDE;
const STRIDE: usize = size_of::<u32>();
const COUNTER_1: usize = 0x20;
const ARG_BYTES: usize = 3 * STRIDE;
const COUNTER_FIELDS: [u32; 3] = [0, 1, 1];
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0x9b;
const LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

struct Worklist {
    global: [u8; 0xa0],
    local: [u8; 0x30],
    parameters: [u8; 0x110],
    bounds: [u8; 0xc8],
    constants: [u8; 0x800],
    list: Range<u64>,
}

pub struct Plan {
    request: Request,
    code: &'static rdna2::Lowered,
    counters: Range<u64>,
    worklist: Option<Box<Worklist>>,
}

impl Plan {
    /// Each indirect argument starts at offset 0 or 0x20 within this allocation.
    pub fn counters(&self) -> Range<u64> {
        self.counters.clone()
    }

    pub fn list(&self) -> Option<Range<u64>> {
        self.worklist.as_ref().map(|worklist| worklist.list.clone())
    }
}

pub struct Output {
    pub counters: [u8; COUNTERS_BYTES],
    pub list: Option<Vec<u8>>,
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn put_words(bytes: &mut [u8], words: &[u32]) {
    for (destination, word) in bytes.chunks_exact_mut(4).zip(words) {
        destination.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn addr_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(base: u64, offset: usize, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(alignment) {
        return Err("scene worklist base is invalid or misaligned".into());
    }
    let start = base
        .checked_add(offset as u64)
        .ok_or("scene worklist range overflow")?;
    let end = start
        .checked_add(size as u64)
        .filter(|&end| end <= LIMIT)
        .ok_or("scene worklist range exceeds 48-bit addressing")?;
    Ok(start..end)
}

fn check_disjoint(regions: &[&Range<u64>]) -> Result<(), String> {
    for (i, region) in regions.iter().enumerate() {
        if regions[..i]
            .iter()
            .any(|other| other.start < region.end && region.start < other.end)
        {
            return Err("scene worklist snapshot ranges overlap".into());
        }
    }
    Ok(())
}

fn descriptor(
    [lo, hi, count, control]: [u32; 4],
    shape: [u32; 3],
    bytes: usize,
) -> Result<Range<u64>, String> {
    if [hi >> 16, count, control] != shape || (shape[0] * count) as usize != bytes {
        return Err("scene worklist V# differs from the captured shape".into());
    }
    range(address([lo, hi & 0xffff]), 0, bytes, 4)
}

fn lower(shader: &[u8], is_worklist: bool) -> Result<&'static rdna2::Lowered, String> {
    static RESET: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static WORKLIST: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    let (cache, digest, dw, expected) = if is_worklist {
        (&WORKLIST, WORKLIST_SHA256, WORKLIST_DWORDS, (460, 13, 46))
    } else {
        (&RESET, RESET_SHA256, COUNTER_DWORDS, (28, 3, 0))
    };
    if shader.len() != dw * 4 || Sha256::digest(shader).as_slice() != digest {
        return Err("scene worklist shader differs from the authenticated capture".into());
    }
    cache
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let code = rdna2::lower(&words)?;
            rdna2::verify(&words, &code)?;
            if (code.code.len(), code.vgprs, code.mads) != expected
                || code.branches != 0
                || code.pc_relocs != 0
                || code.image_sample_adjustments != 0
                || !code.islands.is_empty()
            {
                return Err(
                    "scene worklist native lowering differs from the audited instructions".into(),
                );
            }
            Ok(code)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Validates and snapshots the original code and resource roots. The reader
/// supplies the authoritative bytes at this dispatch's queue position.
/// Counter and list preimages are supplied separately to execute after fences.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let rsrc = [request.rsrc1, request.rsrc2, request.rsrc3];
    let is_worklist = match (request.groups, request.threads, rsrc, request.initiator) {
        ([1, 1, 1], [1, 1, 1], RESET_RSRC, INITIATOR) => false,
        ([2, 2, 1], [8, 8, 1], WORKLIST_RSRC, INITIATOR) => true,
        _ => return Err("scene worklist launch differs from both captured dispatches".into()),
    };
    let code = lower(shader, is_worklist)?;
    let [glo, ghi, llo, lhi, ..] = request.user_data;
    let local_range = range(
        address([llo, lhi]),
        0,
        if is_worklist { 0x30 } else { 0x10 },
        8,
    )?;
    let mut local = [0; 0x30];
    read(
        local_range.start,
        &mut local[..(local_range.end - local_range.start) as usize],
    )?;
    let counters = descriptor(words(&local), [1, 64, 0x3000_5004], COUNTERS_BYTES)?;
    let worklist = if is_worklist {
        let list = descriptor(words(&local[0x10..]), [4, 512, 0x14204], LIST_BYTES)?;
        let bounds_range = range(address(words(&local[0x20..])), 0xc0, 8, 8)?;
        let params_range = range(address(words(&local[0x28..])), 0xc, 0x104, 4)?;
        let global_range = range(address([glo, ghi]), 0x90, 16, 8)?;
        check_disjoint(&[
            &counters,
            &list,
            &local_range,
            &global_range,
            &bounds_range,
            &params_range,
        ])?;

        let mut global = [0; 0xa0];
        let mut parameters = [0; 0x110];
        let mut bounds = [0; 0xc8];
        let mut constants = [0; 0x800];
        read(global_range.start, &mut global[0x90..])?;
        let scalar_view = descriptor(words(&global[0x90..]), [0x800, 1, 0x5204], constants.len())?;
        let scalar_range = range(scalar_view.start, 0x6d0, 16, 4)?;
        check_disjoint(&[
            &counters,
            &list,
            &local_range,
            &global_range,
            &bounds_range,
            &params_range,
            &scalar_range,
        ])?;
        read(params_range.start, &mut parameters[0xc..])?;
        // +0xe4 derives half the dimension. The second bucket begins at half².
        if words::<1>(&parameters[0xc..])[0] != (2 * SIDE) as u32 {
            return Err("scene worklist dimension is outside the captured 32-wide grid".into());
        }
        read(bounds_range.start, &mut bounds[0xc0..])?;
        read(scalar_range.start, &mut constants[0x6d0..0x6e0])?;
        Some(Box::new(Worklist {
            global,
            local,
            parameters,
            bounds,
            constants,
            list,
        }))
    } else {
        check_disjoint(&[&local_range, &counters])?;
        None
    };
    Ok(Plan {
        request: *request,
        code,
        counters,
        worklist,
    })
}

fn native_buffer(va: u64, stride: u32, count: u32, control: u32) -> [u32; 4] {
    let [lo, hi] = addr_words(va);
    [lo, hi | stride << 16, count, control]
}

fn check_reset(before: &[u8], after: &[u8]) -> Result<(), String> {
    let mut exact = [0; COUNTERS_BYTES];
    exact.copy_from_slice(before);
    for start in [0, COUNTER_1] {
        put_words(&mut exact[start..start + ARG_BYTES], &COUNTER_FIELDS);
    }
    if exact != after {
        return Err(
            "scene worklist reset changed unexpected bytes or produced invalid counters".into(),
        );
    }
    Ok(())
}

fn counter_initial_zero(counters: &[u8]) -> Result<(), String> {
    if [0, COUNTER_1]
        .into_iter()
        .any(|start| words::<3>(&counters[start..]) != COUNTER_FIELDS)
    {
        return Err("scene worklist requires both ordered, zero-count indirect arguments".into());
    }
    Ok(())
}

fn check_worklist(
    counters_before: &[u8],
    counters_after: &[u8],
    list_before: &[u8],
    list_after: &[u8],
) -> Result<(), String> {
    let [x0] = words::<1>(counters_after);
    let [x1] = words::<1>(&counters_after[COUNTER_1..]);
    if x0 > (2 * BUCKET_SIZE) as u32
        || x1 > BUCKET_SIZE as u32
        || !x0.is_multiple_of(2)
        || x0 / 2 + x1 != BUCKET_SIZE as u32
    {
        return Err(
            "scene worklist indirect counters are outside the 256-coordinate partition".into(),
        );
    }
    if counters_before[STRIDE..COUNTER_1] != counters_after[STRIDE..COUNTER_1]
        || counters_before[COUNTER_1 + STRIDE..] != counters_after[COUNTER_1 + STRIDE..]
    {
        return Err("scene worklist modified untouched indirect argument bytes".into());
    }

    let mut seen = [false; BUCKET_SIZE];
    for (bucket, count) in [x0 / 2, x1].into_iter().enumerate() {
        let base = bucket * BUCKET_SIZE * STRIDE;
        let end = base + count as usize * STRIDE;
        let tail = end..base + BUCKET_SIZE * STRIDE;
        if list_before[tail.clone()] != list_after[tail] {
            return Err("scene worklist changed unused list records".into());
        }
        for bytes in list_after[base..end].chunks_exact(STRIDE) {
            let [coordinate] = words::<1>(bytes);
            let x = coordinate >> 17;
            let y = (coordinate >> 1) & 0xffff;
            // Bits 1..4 and 17..20 are the only independent input components.
            if coordinate & !0x001e_001e != 0 || x >= SIDE as u32 || y >= SIDE as u32 {
                return Err("scene worklist stored an out-of-range coordinate".into());
            }
            let ordinal = (x as usize) * SIDE + y as usize;
            if std::mem::replace(&mut seen[ordinal], true) {
                return Err("scene worklist stored a duplicate coordinate".into());
            }
        }
    }
    // Count arithmetic and uniqueness imply the full 16×16 set. Atomic order
    // within each occupied prefix is intentionally unconstrained.
    Ok(())
}

struct Guarded<'d> {
    buffer: Buffer<'d>,
    bytes: usize,
}

impl<'d> Guarded<'d> {
    fn new(device: &'d Device, bytes: &[u8]) -> Result<Self, String> {
        let mut buffer = device.alloc((2 * GUARD_BYTES + bytes.len()) as u64, DOMAIN_GTT)?;
        range(buffer.va, 0, buffer.size as usize, GUARD_BYTES as u64)?;
        let memory = buffer.try_bytes()?;
        memory.fill(GUARD);
        memory[GUARD_BYTES..][..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            buffer,
            bytes: bytes.len(),
        })
    }

    fn va(&self) -> u64 {
        self.buffer.va + GUARD_BYTES as u64
    }

    fn checked(&mut self) -> Result<&[u8], String> {
        let memory = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.bytes;
        if memory[..GUARD_BYTES]
            .iter()
            .chain(&memory[end..])
            .any(|&b| b != GUARD)
        {
            return Err("scene worklist changed a guarded native buffer".into());
        }
        Ok(&memory[GUARD_BYTES..end])
    }
}

fn submit(
    device: &Device,
    plan: &Plan,
    local: u64,
    global: u64,
    resources: &[&Buffer<'_>],
) -> Result<(), String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let code: Vec<_> = plan
        .code
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = device.alloc_initialized(&code, DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: if plan.worklist.is_some() {
            WORKLIST_NATIVE_RSRC1
        } else {
            RESET_RSRC[0]
        },
        rsrc2: plan.request.rsrc2,
        rsrc3: plan.request.rsrc3,
        threads: plan.request.threads,
        groups: plan.request.groups,
        user_data: [global, local].into_iter().flat_map(addr_words).collect(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream
        .dw
        .last_mut()
        .ok_or("scene worklist dispatch is empty")? = INITIATOR;
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;
    let mut submitted = vec![&ib, &code];
    submitted.extend_from_slice(resources);
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &submitted, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "scene worklist did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    Ok(())
}

/// Runs the authenticated dispatch and returns only fenced, verified writebacks.
/// Counter reset requires a 64-byte preimage; worklist build adds the previous
/// 2 KiB list and requires both indirect counts to come from the ordered reset.
pub fn execute(
    device: &Device,
    plan: &Plan,
    counters_before: &[u8],
    list_before: Option<&[u8]>,
) -> Result<Output, String> {
    if counters_before.len() != COUNTERS_BYTES {
        return Err("scene worklist requires the exact counter preimage".into());
    }
    match (&plan.worklist, list_before) {
        (None, None) => {
            let mut counters = Guarded::new(device, counters_before)?;
            let mut root = [0; 0x10];
            put_words(&mut root, &native_buffer(counters.va(), 1, 64, 0x3000_5004));
            let mut local = Guarded::new(device, &root)?;
            submit(
                device,
                plan,
                local.va(),
                0,
                &[&local.buffer, &counters.buffer],
            )?;
            if local.checked()? != root {
                return Err("scene worklist reset changed its read-only descriptor".into());
            }
            let counter_bytes = counters.checked()?;
            check_reset(counters_before, counter_bytes)?;
            Ok(Output {
                counters: counter_bytes.try_into().unwrap(),
                list: None,
            })
        }
        (Some(worklist), Some(previous)) if previous.len() == LIST_BYTES => {
            counter_initial_zero(counters_before)?;
            let mut counters = Guarded::new(device, counters_before)?;
            let mut list = Guarded::new(device, previous)?;
            let mut parameters = Guarded::new(device, &worklist.parameters)?;
            let mut bounds = Guarded::new(device, &worklist.bounds)?;
            let mut constants = Guarded::new(device, &worklist.constants)?;
            let mut local_root = worklist.local;
            let mut global_root = worklist.global;
            put_words(
                &mut local_root,
                &native_buffer(counters.va(), 1, 64, 0x3000_5004),
            );
            put_words(
                &mut local_root[0x10..],
                &native_buffer(list.va(), 4, 512, 0x14204),
            );
            put_words(&mut local_root[0x20..], &addr_words(bounds.va()));
            put_words(&mut local_root[0x28..], &addr_words(parameters.va()));
            put_words(
                &mut global_root[0x90..],
                &native_buffer(constants.va(), 0x800, 1, 0x5204),
            );
            let mut local = Guarded::new(device, &local_root)?;
            let mut global = Guarded::new(device, &global_root)?;
            submit(
                device,
                plan,
                local.va(),
                global.va(),
                &[
                    &local.buffer,
                    &global.buffer,
                    &counters.buffer,
                    &list.buffer,
                    &parameters.buffer,
                    &bounds.buffer,
                    &constants.buffer,
                ],
            )?;
            if local.checked()? != local_root
                || global.checked()? != global_root
                || parameters.checked()? != worklist.parameters
                || bounds.checked()? != worklist.bounds
                || constants.checked()? != worklist.constants
            {
                return Err("scene worklist changed a read-only shader resource".into());
            }
            let counter_bytes = counters.checked()?;
            let list_bytes = list.checked()?;
            check_worklist(counters_before, counter_bytes, previous, list_bytes)?;
            Ok(Output {
                counters: counter_bytes.try_into().unwrap(),
                list: Some(list_bytes.to_vec()),
            })
        }
        _ => Err("scene worklist has an invalid list preimage for this dispatch".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_preserves_both_argument_tails() {
        let before = [0x5a; COUNTERS_BYTES];
        let mut after = before;
        put_words(&mut after[..ARG_BYTES], &COUNTER_FIELDS);
        put_words(
            &mut after[COUNTER_1..COUNTER_1 + ARG_BYTES],
            &COUNTER_FIELDS,
        );
        check_reset(&before, &after).unwrap();
        counter_initial_zero(&after).unwrap();
        after[COUNTER_1 + 4] ^= 1;
        assert!(check_reset(&before, &after).is_err());
        assert!(counter_initial_zero(&after).is_err());
    }

    #[test]
    fn accepts_partition_order_and_preserves_inactive_records() {
        let mut before_counters = [0x72; COUNTERS_BYTES];
        put_words(&mut before_counters, &COUNTER_FIELDS);
        put_words(&mut before_counters[COUNTER_1..], &COUNTER_FIELDS);
        let mut counters = before_counters;
        put_words(&mut counters, &[226]);
        put_words(&mut counters[COUNTER_1..], &[143]);

        let previous = [0x8c; LIST_BYTES];
        let mut list = previous;
        for i in (0..BUCKET_SIZE).rev() {
            let record = if i < 113 { i } else { i + BUCKET_SIZE - 113 };
            let coordinate = ((i / SIDE) as u32) << 17 | ((i % SIDE) as u32) << 1;
            put_words(&mut list[record * 4..], &[coordinate]);
        }
        check_worklist(&before_counters, &counters, &previous, &list).unwrap();
        let mut corrupt = list;
        corrupt[113 * 4] ^= 1;
        assert!(check_worklist(&before_counters, &counters, &previous, &corrupt).is_err());
        let mut corrupt = list;
        corrupt[4..8].fill(0);
        assert!(check_worklist(&before_counters, &counters, &previous, &corrupt).is_err());
        let mut odd = counters;
        odd[0] |= 1;
        assert!(check_worklist(&before_counters, &odd, &previous, &list).is_err());
    }
}
