//! Bounded native replay of the measured mesh remap, position quantization, and normal preparation.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const REMAP_SHADER_BYTES: usize = 48 * 4;
pub const QUANTIZATION_SHADER_BYTES: usize = 476 * 4;
pub const NORMALS_SHADER_BYTES: usize = 316 * 4;
pub const MAX_INPUTS: usize = 8;

const VA_LIMIT: u64 = 1 << 48;
const RAW: u32 = 0x3000_5004;
const U16: u32 = 0x0000_b204;
const MAX_BUFFER_BYTES: usize = 8 * 1024 * 1024;
const HEADER_BYTES: usize = 28;
const NEUTRAL_NORMAL: u32 = 0x1ff7_fdff;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0x97;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Stage {
    Remap = 1,
    Quantization = 2,
    Normals = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    Remap = 1,
    Positions = 2,
}

#[derive(Debug)]
pub struct Input {
    pub kind: ReadKind,
    pub range: Range<u64>,
    binding: Option<(usize, u32, u32)>,
}

pub struct Plan {
    stage: Stage,
    output: Range<u64>,
    inputs: Vec<Input>,
    request: Request,
    lowered: &'static rdna2::Lowered,
    scalars: Vec<u8>,
}

impl Plan {
    pub fn stage(&self) -> Stage {
        self.stage
    }

    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }

    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }
}

struct View {
    range: Range<u64>,
    stride: u32,
    flags: u32,
}

impl View {
    fn decode(root: &[u8], offset: usize, stride: u32, flags: u32) -> Result<Self, String> {
        let [lo, hi, count, actual_flags] = words(&root[offset..]);
        if hi >> 16 != stride || actual_flags != flags {
            return Err(format!(
                "mesh preparation V# at +{offset:#x} differs from the audited buffer"
            ));
        }
        let length = u64::from(count) * u64::from(stride);
        let range = guest_range(address([lo, hi & 0xffff]), length as usize)?;
        Ok(Self {
            range,
            stride,
            flags,
        })
    }

    fn subrange(&self, offset: usize, length: usize) -> Result<Range<u64>, String> {
        let end = offset
            .checked_add(length)
            .ok_or("mesh preparation range overflow")?;
        if end as u64 > self.range.end - self.range.start {
            return Err("mesh preparation span crosses its V# bound".into());
        }
        guest_range(self.range.start + offset as u64, length)
    }

    fn input(&self, kind: ReadKind, slot: usize, range: Range<u64>) -> Input {
        Input {
            kind,
            range,
            binding: Some((slot, self.stride, self.flags)),
        }
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap()))
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    words::<1>(&bytes[offset..])[0]
}

fn put(bytes: &mut [u8], offset: usize, values: &[u32]) {
    for (dst, value) in bytes[offset..].chunks_exact_mut(4).zip(values) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn guest_range(base: u64, length: usize) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(4) || !(1..=MAX_BUFFER_BYTES).contains(&length) {
        return Err("mesh preparation has an invalid buffer address or length".into());
    }
    let end = base
        .checked_add(length as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("mesh preparation buffer crosses the 48-bit address space")?;
    Ok(base..end)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn span_bytes(range: &Range<u64>) -> usize {
    (range.end - range.start) as usize
}

fn authenticate(
    request: &Request,
    shader: &[u8],
) -> Result<(Stage, &'static rdna2::Lowered), String> {
    static REMAP: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static QUANTIZATION: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static NORMALS: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    let (stage, digest, shape, cache, threads, rsrc, groups) = match shader.len() {
        REMAP_SHADER_BYTES => (
            Stage::Remap,
            "1355db101c1952135f622dfda95739cf7e49cdb64504e4a7c466de8c94bc2730",
            (64, 3, 0, 2),
            &REMAP,
            [256, 1, 1],
            [0x402c_0040, 0x84, 0],
            [12, 36],
        ),
        QUANTIZATION_SHADER_BYTES => (
            Stage::Quantization,
            "74097e7991f2d3046a365a105100decb2658dbe1c30693ec2fce561ea2ea9f01",
            (556, 17, 20, 21),
            &QUANTIZATION,
            [1024, 1, 1],
            [0x402c_0103, 0x88, 0],
            [2, 7],
        ),
        NORMALS_SHADER_BYTES => (
            Stage::Normals,
            "f0137a762f32fb84d33f1dc85db4ffee5e5fe411340349e79fb7952a33555ba7",
            (396, 20, 25, 8),
            &NORMALS,
            [256, 2, 1],
            [0x402c_0044, 0x6_0884, 0],
            [7, 27],
        ),
        _ => return Err("mesh preparation requires one of the measured shader sizes".into()),
    };
    if request.threads != threads
        || request.initiator != 0x41
        || request.groups[1..] != [1, 1]
        || !groups.contains(&request.groups[0])
        || [request.rsrc1, request.rsrc2, request.rsrc3] != rsrc
        || stage == Stage::Quantization && request.user_data[2..4] != [1, 0]
        || format!("{:x}", Sha256::digest(shader)) != digest
    {
        return Err("mesh preparation launch or shader differs from the measured profile".into());
    }
    let code = cache.get_or_init(|| {
        let original = shader
            .chunks_exact(4)
            .map(|bytes| word(bytes, 0))
            .collect::<Vec<_>>();
        let code = rdna2::lower(&original)?;
        rdna2::verify(&original, &code)?;
        if (code.code.len(), code.vgprs, code.mads, code.branches) != shape
            || code.pc_relocs != 0
            || code.image_sample_adjustments != 0
            || !code.islands.is_empty()
        {
            return Err("mesh preparation lowering differs from the audited ISA".into());
        }
        Ok(code)
    });
    Ok((stage, code.as_ref().map_err(Clone::clone)?))
}

fn read_window(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    window: &Range<u64>,
) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; span_bytes(window)];
    read(window.start, &mut bytes)?;
    Ok(bytes)
}

/// Reads only the typed root and immutable scalars. The caller checks START=0
/// and owns ordered publication of both the inputs and the returned output.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let (stage, lowered) = authenticate(request, shader)?;
    let (root_bytes, scalar_bytes) = match stage {
        Stage::Remap => (0x28, 0x20),
        Stage::Quantization => (0x78, 0x40),
        Stage::Normals => (0x48, 0x38),
    };
    let root_range = guest_range(address(words_from_request(request)), root_bytes)?;
    let root = read_window(&mut read, &root_range)?;
    let pointer = address(words(&root[root.len() - 8..]));
    let scalar_range = guest_range(pointer, scalar_bytes)?;
    let mut scalars = read_window(&mut read, &scalar_range)?;
    let raw = |slot| View::decode(&root, slot, 1, RAW);
    let mut inputs = Vec::new();

    let output = if stage == Stage::Remap {
        let destination = raw(0)?;
        let source = raw(0x10)?;
        let count = word(&scalars, 0);
        let bias = word(&scalars, 0x18) as usize;
        let stride = word(&scalars, 0x1c) as usize;
        if count == 0
            || count.div_ceil(256) != request.groups[0]
            || stride != 16
            || !bias.is_multiple_of(4)
            || !(4..=4 * usize::from(u16::MAX)).contains(&span_bytes(&destination.range))
            || !span_bytes(&destination.range).is_multiple_of(4)
        {
            return Err(
                "mesh remap count, stride or destination differs from the audited map".into(),
            );
        }
        let records = source.subrange(bias, count as usize * stride)?;
        inputs.push(source.input(ReadKind::Ordinary, 0x10, records));
        put(&mut scalars, 0x18, &[0]);
        destination.range
    } else {
        let count = word(&scalars, 4);
        let source_count = word(&scalars, 0);
        let base = word(&scalars, 0x30) as usize;
        let position_bytes = word(&scalars, 0x34) as usize;
        if count == 0
            || count.div_ceil(request.threads[0]) != request.groups[0]
            || !(1..=u32::from(u16::MAX)).contains(&source_count)
            || word(&scalars, 0x0c) != 3
            || word(&scalars, 0x14) != 8
            || word(&scalars, 0x1c) != 16
            || word(&scalars, 0x24) != 4
            || word(&scalars, 0x28) != 1
            || position_bytes != HEADER_BYTES + 8 * count as usize
        {
            return Err("mesh positions or normal plane differs from the audited layout".into());
        }
        let output = if stage == Stage::Quantization {
            if root[0x10..0x30].iter().any(|&byte| byte != 0) {
                return Err("mesh quantization requires disabled auxiliary buffer views".into());
            }
            let previous = raw(0)?;
            let map = raw(0x40)?;
            let delta = View::decode(&root, 0x50, 2, U16)?;
            let source = raw(0x60)?;
            if !word(&scalars, 0x10).is_multiple_of(4) || !word(&scalars, 0x18).is_multiple_of(4) {
                return Err("mesh source position or record table is misaligned".into());
            }
            let source_end = (word(&scalars, 0x10) as usize + 8 * source_count as usize)
                .max(word(&scalars, 0x18) as usize + 16 * source_count as usize)
                .max(0x7c);
            inputs.extend([
                previous.input(ReadKind::Ordinary, 0, previous.range.clone()),
                map.input(ReadKind::Remap, 0x40, map.subrange(0, 4 * count as usize)?),
                delta.input(ReadKind::Ordinary, 0x50, delta.range.clone()),
                source.input(ReadKind::Ordinary, 0x60, source.subrange(0, source_end)?),
            ]);
            raw(0x30)?.subrange(base, position_bytes + 4 * count as usize)?
        } else {
            let mesh = raw(0)?;
            let edges = raw(0x10)?;
            let map = raw(0x20)?;
            let source = raw(0x30)?;
            let bias = word(&scalars, 0x20) as usize;
            let raw_normals = source.subrange(bias, 4 * source_count as usize)?;
            inputs.extend([
                Input {
                    kind: ReadKind::Positions,
                    range: mesh.subrange(base, position_bytes)?,
                    binding: None,
                },
                edges.input(
                    ReadKind::Ordinary,
                    0x10,
                    edges.subrange(0, 8 * count as usize)?,
                ),
                map.input(ReadKind::Remap, 0x20, map.subrange(0, 4 * count as usize)?),
                source.input(ReadKind::Ordinary, 0x30, raw_normals),
            ]);
            put(&mut scalars, 0x20, &[0]);
            mesh.subrange(base + position_bytes, 4 * count as usize)?
        };
        put(&mut scalars, 0x30, &[0]);
        output
    };
    if std::iter::once(&root_range)
        .chain([&scalar_range])
        .chain(inputs.iter().map(|input| &input.range))
        .any(|read| overlaps(read, &output))
    {
        return Err("mesh preparation output overlaps a read window".into());
    }
    Ok(Plan {
        stage,
        output,
        inputs,
        request: *request,
        lowered,
        scalars,
    })
}

fn words_from_request(request: &Request) -> [u32; 2] {
    [request.user_data[0], request.user_data[1]]
}

fn checked_index(
    index: u32,
    stride: usize,
    bias: usize,
    width: usize,
    buffer: &[u8],
) -> Result<(), String> {
    let offset = (index as usize)
        .checked_mul(stride)
        .and_then(|bytes| bytes.checked_add(bias));
    if offset
        .and_then(|at| at.checked_add(width))
        .is_none_or(|end| end > buffer.len())
    {
        return Err("mesh preparation computed a read outside its bounded input".into());
    }
    Ok(())
}

fn remap_candidates(records: &[u8], destination_dwords: usize) -> Result<Vec<Vec<u32>>, String> {
    let mut candidates = vec![Vec::new(); destination_dwords];
    for (lane, record) in records.chunks_exact(16).enumerate() {
        if record[15] != 0xb6 {
            continue;
        }
        let source = word(record, 0) >> 16;
        let index = (word(record, 4) >> 16).wrapping_sub(1) as usize;
        let words = candidates
            .get_mut(index)
            .ok_or("mesh remap index crosses its destination")?;
        let high = if source == 0xffff {
            source
        } else {
            source.wrapping_sub(1)
        };
        words.push(high << 16 | lane as u32);
    }
    Ok(candidates)
}

fn validate_quantization(scalars: &[u8], inputs: &[Vec<u8>]) -> Result<(), String> {
    let [previous, map, deltas, source] = inputs else {
        return Err("wrong mesh quantization binding count".into());
    };
    if previous.len() < 0x20 || word(source, 0x6c) > 2 {
        return Err("mesh quantization header has an invalid coordinate mode".into());
    }
    let previous_stride = if word(previous, 0) == 0 { 12 } else { 8 };
    let records = word(scalars, 0);
    let table = word(scalars, 0x18) as usize;
    let delta_bias = word(scalars, 0x3c) as usize;
    for bytes in map.chunks_exact(4) {
        let remap = word(bytes, 0);
        let index = remap & 0xffff;
        let delta = remap >> 16;
        if index >= records {
            return Err("mesh quantization remap references a missing source record".into());
        }
        if delta != 0xffff {
            checked_index(
                delta,
                6,
                delta_bias
                    .checked_mul(2)
                    .ok_or("mesh delta offset overflow")?,
                6,
                deltas,
            )?;
        }
        let rem = (word(source, table + 16 * index as usize + 8) >> 16).wrapping_sub(1);
        if rem < 0xffff {
            checked_index(rem, previous_stride, 0x20, previous_stride, previous)?;
        }
    }
    Ok(())
}

fn validate_normals(scalars: &[u8], inputs: &[Vec<u8>]) -> Result<(), String> {
    let [positions, edges, map, _source] = inputs else {
        return Err("wrong mesh normal binding count".into());
    };
    let vertices = word(scalars, 4);
    let records = word(scalars, 0);
    if word(positions, 12) > 2 {
        return Err("mesh normal source has an invalid coordinate mode".into());
    }
    for bytes in edges.chunks_exact(4) {
        let vertices_pair = word(bytes, 0);
        if vertices_pair & 0xffff >= vertices || vertices_pair >> 16 >= vertices {
            return Err("mesh normal edge references a missing quantized position".into());
        }
    }
    for bytes in map.chunks_exact(4) {
        if word(bytes, 0) & 0xffff >= records {
            return Err("mesh normal remap references a missing source record".into());
        }
    }
    Ok(())
}

fn capture_inputs(
    plan: &Plan,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Vec<Vec<u8>>, String> {
    plan.inputs
        .iter()
        .map(|input| {
            let mut bytes = vec![0; span_bytes(&input.range)];
            read(input.kind, input.range.start, &mut bytes)?;
            Ok(bytes)
        })
        .collect()
}

fn validate_captured(plan: &Plan, inputs: &[Vec<u8>]) -> Result<Option<Vec<Vec<u32>>>, String> {
    Ok(match plan.stage {
        Stage::Remap => Some(remap_candidates(&inputs[0], span_bytes(&plan.output) / 4)?),
        Stage::Quantization => {
            validate_quantization(&plan.scalars, inputs)?;
            None
        }
        Stage::Normals => {
            validate_normals(&plan.scalars, inputs)?;
            None
        }
    })
}

/// Checks every data-dependent address using the same ordered reads as execution.
pub fn validate_inputs(
    plan: &Plan,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    let inputs = capture_inputs(plan, read)?;
    validate_captured(plan, &inputs).map(drop)
}

struct Guarded<'a> {
    bo: Buffer<'a>,
    len: usize,
}

impl<'a> Guarded<'a> {
    fn new(device: &'a Device, payload: &[u8]) -> Result<Self, String> {
        let mut bo = device.alloc((2 * GUARD_BYTES + payload.len()) as u64, DOMAIN_GTT)?;
        let whole = bo.try_bytes()?;
        whole.fill(GUARD);
        whole[GUARD_BYTES..][..payload.len()].copy_from_slice(payload);
        guest_range(bo.va + GUARD_BYTES as u64, payload.len())?;
        Ok(Self {
            bo,
            len: payload.len(),
        })
    }

    fn descriptor(&self, stride: u32, flags: u32) -> [u32; 4] {
        let [lo, hi] = address_words(self.bo.va + GUARD_BYTES as u64);
        [lo, hi | stride << 16, self.len as u32 / stride, flags]
    }

    fn payload(&mut self) -> Result<&[u8], String> {
        let memory = self.bo.try_bytes()?;
        let end = GUARD_BYTES + self.len;
        if memory[..GUARD_BYTES]
            .iter()
            .chain(&memory[end..])
            .any(|&byte| byte != GUARD)
        {
            return Err("native mesh preparation changed a buffer guard".into());
        }
        Ok(&memory[GUARD_BYTES..end])
    }
}

/// Takes ordered inputs at the point of execution. All dynamic references are
/// bounded before submit and only the validated destination bytes are returned.
pub fn execute(
    device: &Device,
    plan: &Plan,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    output_before: &[u8],
) -> Result<Vec<u8>, String> {
    let inputs = capture_execution_inputs(plan, read, output_before)?;
    let candidates = validate_captured(plan, &inputs)?;
    execute_checked(device, plan, inputs, output_before, |after| {
        let candidates = candidates.ok_or("missing mesh remap candidate proof")?;
        for (index, words) in candidates.into_iter().enumerate() {
            let at = index * 4;
            let actual = word(after, at);
            if if words.is_empty() {
                actual != word(output_before, at)
            } else {
                !words.contains(&actual)
            } {
                return Err(format!(
                    "native mesh remap selected an invalid result for slot {index}"
                ));
            }
        }
        Ok(())
    })
}

/// Executes an authenticated mesh program after proving its dynamic reads on the GPU.
///
/// # Safety
/// `check_inputs` must prove every table-derived access in the immutable staged
/// inputs. `check_remap` must verify the resulting remap winners and untouched slots.
pub unsafe fn execute_with_native_checks<P>(
    device: &Device,
    plan: &Plan,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    output_before: &[u8],
    check_inputs: impl FnOnce(Stage, &[u8], &[Vec<u8>], usize) -> Result<P, String>,
    check_remap: impl FnOnce(P, &[u8], &[u8]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    let inputs = capture_execution_inputs(plan, read, output_before)?;
    let proof = check_inputs(plan.stage, &plan.scalars, &inputs, output_before.len())?;
    execute_checked(device, plan, inputs, output_before, |after| {
        check_remap(proof, output_before, after)
    })
}

fn capture_execution_inputs(
    plan: &Plan,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    output_before: &[u8],
) -> Result<Vec<Vec<u8>>, String> {
    if output_before.len() != span_bytes(&plan.output) {
        return Err("mesh preparation requires the exact ordered output preimage".into());
    }
    capture_inputs(plan, read)
}

fn execute_checked(
    device: &Device,
    plan: &Plan,
    inputs: Vec<Vec<u8>>,
    output_before: &[u8],
    check_remap: impl FnOnce(&[u8]) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let scalar_bo = device.alloc_initialized(&plan.scalars, DOMAIN_GTT)?;
    let (root_bytes, output_slot) = match plan.stage {
        Stage::Remap => (0x28, 0),
        Stage::Quantization => (0x78, 0x30),
        Stage::Normals => (0x48, 0),
    };
    let mut root = vec![0; root_bytes];
    put(&mut root, root_bytes - 8, &address_words(scalar_bo.va));
    let prefix = if plan.stage == Stage::Normals {
        inputs[0].as_slice()
    } else {
        &[]
    };
    let mut payload = Vec::with_capacity(prefix.len() + output_before.len());
    payload.extend_from_slice(prefix);
    payload.extend_from_slice(output_before);
    let mut output = Guarded::new(device, &payload)?;
    put(&mut root, output_slot, &output.descriptor(1, RAW));
    let mut buffers = Vec::new();
    for (input, bytes) in plan.inputs.iter().zip(&inputs) {
        if let Some((slot, stride, flags)) = input.binding {
            let buffer = Guarded::new(device, bytes)?;
            put(&mut root, slot, &buffer.descriptor(stride, flags));
            buffers.push((bytes, buffer));
        }
    }
    let root_bo = device.alloc_initialized(&root, DOMAIN_GTT)?;
    let code = plan
        .lowered
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let code_bo = device.alloc_initialized(&code, DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    let mut user_data = address_words(root_bo.va).to_vec();
    if plan.stage == Stage::Quantization {
        user_data.extend([1, 0]);
    }
    pm4::Dispatch {
        code_va: code_bo.va,
        rsrc1: plan.request.rsrc1 & !0x3ff | (pm4::rsrc1(plan.lowered.vgprs, false) & 0x3f),
        rsrc2: plan.request.rsrc2,
        rsrc3: plan.request.rsrc3,
        threads: plan.request.threads,
        groups: plan.request.groups,
        user_data,
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let commands = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;
    let resources = [&ib, &code_bo, &root_bo, &scalar_bo, &output.bo]
        .into_iter()
        .chain(buffers.iter().map(|(_, buffer)| &buffer.bo))
        .collect::<Vec<_>>();
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native mesh preparation did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    for (before, buffer) in &mut buffers {
        if buffer.payload()? != before.as_slice() {
            return Err("native mesh preparation modified a read-only buffer".into());
        }
    }
    let bytes = output.payload()?;
    if &bytes[..prefix.len()] != prefix {
        return Err("native mesh normals modified the ordered quantization output".into());
    }
    let after = &bytes[prefix.len()..];
    if plan.stage == Stage::Remap {
        check_remap(after)?;
    } else if plan.stage == Stage::Quantization {
        let position_bytes = word(&plan.scalars, 0x34) as usize;
        if word(after, 12) != word(&inputs[3], 0x6c)
            || after[position_bytes..]
                .chunks_exact(4)
                .any(|bytes| word(bytes, 0) != NEUTRAL_NORMAL)
        {
            return Err(
                "native mesh quantization produced an unexpected header or normal initialization"
                    .into(),
            );
        }
    } else if after.chunks_exact(4).any(|bytes| word(bytes, 0) >> 30 != 0) {
        return Err("native mesh normal packing contains unexpected high bits".into());
    }
    Ok(after.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_verifies_every_collision_candidate_and_the_high_sentinel() {
        let mut records = [0; 48];
        put(&mut records, 0, &[0xffff_0000, 0x0002_0000, 0, 0xb600_0000]);
        put(
            &mut records,
            16,
            &[0x0003_0000, 0x0002_0000, 0, 0xb600_0000],
        );
        put(&mut records, 32, &[0, 0, 0, 0x8000_0000]);
        assert_eq!(
            remap_candidates(&records, 2).unwrap(),
            [vec![], vec![0xffff_0000, 0x0002_0001]]
        );
        put(&mut records, 4, &[0]);
        assert!(remap_candidates(&records, 2).is_err());
    }
}
