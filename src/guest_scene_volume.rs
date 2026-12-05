//! Native replay of the six-SGPR 6378 scene-volume shader. The admitted
//! branch writes two full S_4KB volumes of packed RGB9E5 words.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_BYTES: usize = 1744 * 4;
pub const OUTPUT_BYTES: usize = 128 * 128 * 8 * 4;
const SHA256: [u8; 32] = [
    0x44, 0x75, 0x2a, 0x85, 0x0d, 0x57, 0xa0, 0x02, 0x92, 0x50, 0x0f, 0xc1, 0x2c, 0x65, 0x84, 0xe3,
    0x40, 0x8d, 0x7b, 0x1e, 0x33, 0x33, 0x69, 0x4d, 0x53, 0x5a, 0xf4, 0x0e, 0xc5, 0x78, 0x20, 0x31,
];
const GROUPS: [u32; 3] = [32, 32, 2];
const THREADS: [u32; 3] = [4, 4, 4];
const RSRC: [u32; 3] = [0x402c_0314, 0x138c, 0];
const NATIVE_RSRC1: u32 = 0x402c_0315;
const INITIATOR: u32 = 0x41;
const SHARED_BYTES: usize = 0xb68;
const LOCAL_BYTES: usize = 0xe0;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xb9;
const TIMEOUT: Duration = Duration::from_secs(2);
const OUTPUT_OFFSETS: [usize; 2] = [0x80, 0xc0];

/// Provenance of a byte window. Root descriptors and immutable static assets
/// use Ordinary. Other kinds identify the required ordered producer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    Fp16Reduce = 1,
    Reciprocal = 2,
    Fp16Image = 3,
    SceneLight = 4,
    SceneVolume = 5,
}

#[derive(Copy, Clone)]
struct Slot {
    root: usize,
    offset: usize,
}

const fn shared(offset: usize) -> Slot {
    Slot { root: 0, offset }
}

const fn local(offset: usize) -> Slot {
    Slot { root: 1, offset }
}

impl Slot {
    fn bytes<'a>(&self, roots: &'a [Vec<u8>; 2]) -> &'a [u8] {
        &roots[self.root][self.offset..]
    }

    fn bytes_mut<'a>(&self, roots: &'a mut [Vec<u8>; 2]) -> &'a mut [u8] {
        &mut roots[self.root][self.offset..]
    }
}

struct ImageSpec {
    slot: Slot,
    controls: [u32; 5],
    bytes: usize,
    kind: ReadKind,
}

const fn image(slot: Slot, controls: [u32; 5], bytes: usize, kind: ReadKind) -> ImageSpec {
    ImageSpec {
        slot,
        controls,
        bytes,
        kind,
    }
}

// Words 1–5 with the base address removed from word 1. Words 6–7 must be zero.
const OUTPUT: [u32; 5] = [0xc140_0000, 0x001f_c01f, 0xa050_0204, 7, 0x0070_0000];
const SEED: ImageSpec = image(
    local(0x20),
    [0x0380_0000, 0, 0xa050_0fac, 0, 0x0070_0000],
    4096,
    ReadKind::Ordinary,
);
const HISTORY: ImageSpec = image(
    local(0x20),
    [0xc840_0000, 0x001f_c01f, 0xa050_03ac, 7, 0x0070_0000],
    OUTPUT_BYTES,
    ReadKind::SceneVolume,
);
const IMAGE_INPUTS: [ImageSpec; 6] = [
    image(
        local(0x40),
        [0xc240_0000, 0x001f_c01f, 0x9014_03ac, 0, 0x0070_0040],
        87296,
        ReadKind::SceneLight,
    ),
    image(
        shared(0x1f0),
        [0xcb10_0000, 0x001f_c01f, 0xa057_022c, 127, 0x0070_0070],
        2818048,
        ReadKind::Ordinary,
    ),
    image(
        shared(0x230),
        [0xc380_0000, 0x003f_c03f, 0xa050_0fac, 15, 0x0070_0000],
        4194304,
        ReadKind::Ordinary,
    ),
    image(
        shared(0x330),
        [0xc820_0000, 0x003f_c001, 0x9050_0fac, 0, 0x0070_0000],
        32768,
        ReadKind::Ordinary,
    ),
    image(
        shared(0x3d0),
        [0xc470_0000, 0x001f_c01f, 0x91b6_0fac, 0, 0x0070_0060],
        196608,
        ReadKind::Fp16Image,
    ),
    image(
        shared(0xa10),
        [0xc320_0000, 3, 0x8000_0fac, 0, 0x0070_0000],
        256,
        ReadKind::Ordinary,
    ),
];

struct BufferSpec {
    slot: Slot,
    controls: [u32; 3],
    window: Range<usize>,
    kind: ReadKind,
}

const BUFFER_INPUTS: [BufferSpec; 5] = [
    BufferSpec {
        slot: local(0x10),
        controls: [1, 0x120, 0x3000_5004],
        window: 0x38..0x3c,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0x60),
        controls: [16, 1, 0x5204],
        window: 0x8..0x10,
        kind: ReadKind::Reciprocal,
    },
    BufferSpec {
        slot: shared(0x80),
        controls: [0x7fc, 1, 0x5204],
        window: 0x258..0x260,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0x90),
        controls: [0x800, 1, 0x5204],
        window: 0x6e0..0x6f4,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0xb0),
        controls: [12, 32, 0x5204],
        window: 0x48..0xa0,
        kind: ReadKind::Fp16Reduce,
    },
];
const POINTER_INPUTS: [(usize, Range<usize>); 2] = [(0xb50, 0x20..0x30), (0xb60, 0x290..0xd58)];

struct ImageView {
    desc: TSharp,
    guest_range: Range<u64>,
    layout: tile::Layout,
}

struct ImageInput {
    slot: Slot,
    desc: TSharp,
    mode: u32,
    alignment: u64,
    bytes: Vec<u8>,
}

pub struct Plan {
    lowered: &'static rdna2::Lowered,
    roots: [Vec<u8>; 2],
    buffers: Vec<(Slot, Vec<u8>)>,
    scalars: Vec<(Slot, Vec<u8>)>,
    images: Vec<ImageInput>,
    outputs: [ImageView; 2],
}

impl Plan {
    pub fn outputs(&self) -> [Range<u64>; 2] {
        std::array::from_fn(|i| self.outputs[i].guest_range.clone())
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn put_words(bytes: &mut [u8], values: &[u32]) {
    for (slot, word) in bytes.chunks_exact_mut(4).zip(values) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(base: u64, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(size as u64)
        .filter(|&e| e <= VA_LIMIT)
        .ok_or("scene volume range exceeds 48-bit GPU addresses")?;
    if base == 0 || !base.is_multiple_of(alignment) {
        return Err("scene volume resource has an invalid or misaligned address".into());
    }
    Ok(base..end)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn view(raw: [u32; 8], controls: [u32; 5], bytes: usize) -> Result<ImageView, String> {
    let desc = TSharp(raw);
    if [raw[1] & !0xff, raw[2], raw[3], raw[4], raw[5]] != controls
        || raw[6..] != [0; 2]
        || desc.tile_mode() == tile::R_X_64KB && raw[0] & 0xff != 0
    {
        return Err("scene volume T# differs from its measured uncompressed or BC5 view".into());
    }
    let format = tile::format(desc.format()).ok_or("missing scene volume texture format")?;
    let surface = desc.surface(format, desc.max_mip() + 1, 1)?;
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != bytes as u64 {
        return Err(format!(
            "scene volume format {} extent disagrees with measured backing",
            desc.format()
        ));
    }
    let guest_range = range(desc.base_field(), bytes, u64::from(layout.base_align))?;
    Ok(ImageView {
        desc,
        guest_range,
        layout,
    })
}

fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("scene volume shader differs from the captured digest".into());
    }
    LOWERED
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let lower = rdna2::lower(&words)?;
            rdna2::verify(&words, &lower)?;
            if (
                lower.code.len(),
                lower.vgprs,
                lower.mads,
                lower.branches,
                lower.pc_relocs,
                lower.image_sample_adjustments,
            ) != (2272, 85, 212, 34, 0, 0)
            {
                return Err("scene volume lowering differs from the audited shader".into());
            }
            Ok(lower)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn verified_branch(scalar: &[u8]) -> Result<(), String> {
    // PC 0x1978 selects the packed output pair. The loop at 0x1850 either
    // processes up to two captured records at 0x550 + 16 * i.
    let count = words::<1>(&scalar[0xa1c..])[0];
    if words::<1>(&scalar[0x96c..])[0] != 0xeef || count > 2 {
        return Err("scene volume branch or indexed scalar count differs from the capture".into());
    }
    Ok(())
}

/// Capture a sealed resource plan. The reader supplies each tagged window
/// from the authoritative guest state at this dispatch.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("scene volume launch differs from the audited wave64 dispatch".into());
    }
    let lowered = lower(shader)?;
    let [_, _, slo, shi, llo, lhi, _, _] = request.user_data;
    let shared = range(address([slo, shi]), SHARED_BYTES, 8)?.start;
    let local_range = range(address([llo, lhi]), LOCAL_BYTES, 8)?;
    let mut roots = [vec![0; SHARED_BYTES], vec![0; LOCAL_BYTES]];
    read(ReadKind::Ordinary, local_range.start, &mut roots[1])?;
    let outputs =
        OUTPUT_OFFSETS.map(|offset| view(words(&roots[1][offset..]), OUTPUT, OUTPUT_BYTES));
    let [first, second] = outputs;
    let outputs = [first?, second?];
    if overlaps(&outputs[0].guest_range, &outputs[1].guest_range) {
        return Err("scene volume outputs overlap each other".into());
    }
    let outside_outputs = |span: &Range<u64>| -> Result<(), String> {
        if outputs
            .iter()
            .any(|output| overlaps(&output.guest_range, span))
        {
            return Err("scene volume output aliases a shader input".into());
        }
        Ok(())
    };
    outside_outputs(&local_range)?;
    let offsets = BUFFER_INPUTS
        .iter()
        .filter(|s| s.slot.root == 0)
        .map(|s| (s.slot.offset, 16))
        .chain(
            IMAGE_INPUTS
                .iter()
                .filter(|s| s.slot.root == 0)
                .map(|s| (s.slot.offset, 32)),
        )
        .chain(POINTER_INPUTS.iter().map(|(offset, _)| (*offset, 8)));
    for (offset, size) in offsets {
        let va = shared + offset as u64;
        outside_outputs(&(va..va + size as u64))?;
        read(ReadKind::Ordinary, va, &mut roots[0][offset..][..size])?;
    }
    let mut scalars = Vec::with_capacity(POINTER_INPUTS.len());
    for (offset, window) in POINTER_INPUTS {
        let slot = self::shared(offset);
        let ptr = address(words(slot.bytes(&roots)));
        let allocation = range(ptr, window.end, 4)?;
        let span = ptr + window.start as u64..allocation.end;
        outside_outputs(&span)?;
        let mut bytes = vec![0; window.end];
        read(ReadKind::Ordinary, span.start, &mut bytes[window])?;
        scalars.push((slot, bytes));
    }
    verified_branch(&scalars[1].1)?;
    let mut buffers = Vec::with_capacity(BUFFER_INPUTS.len());
    for spec in BUFFER_INPUTS {
        let [lo, hi, count, flags] = words(spec.slot.bytes(&roots));
        let stride = hi >> 16;
        if [stride, count, flags] != spec.controls {
            return Err("scene volume V# differs from its measured buffer view".into());
        }
        let origin = address([lo, hi & 0xffff]);
        range(origin, (stride * count) as usize, 4)?;
        let span = range(origin + spec.window.start as u64, spec.window.len(), 4)?;
        outside_outputs(&span)?;
        let mut bytes = vec![0; (stride * count) as usize];
        read(spec.kind, span.start, &mut bytes[spec.window])?;
        buffers.push((spec.slot, bytes));
    }
    let local_view: [u32; 8] = words(&roots[1][0x20..]);
    let prior = if TSharp(local_view).format() == 56 {
        &SEED
    } else {
        &HISTORY
    };
    let mut images = Vec::with_capacity(IMAGE_INPUTS.len() + 1);
    for spec in std::iter::once(prior).chain(&IMAGE_INPUTS) {
        let measured = view(words(spec.slot.bytes(&roots)), spec.controls, spec.bytes)?;
        outside_outputs(&measured.guest_range)?;
        let mut bytes = vec![0; spec.bytes];
        read(spec.kind, measured.guest_range.start, &mut bytes)?;
        let (mode, alignment, bytes) = if measured.layout.surface.mode == tile::R_X_64KB {
            let (surface, bytes) = tile::retile(&measured.layout.surface, &bytes, tile::S_64KB)?;
            let layout = tile::Layout::new(&surface)?;
            (surface.mode, u64::from(layout.base_align), bytes)
        } else {
            (
                measured.layout.surface.mode,
                u64::from(measured.layout.base_align),
                bytes,
            )
        };
        images.push(ImageInput {
            slot: spec.slot,
            desc: measured.desc,
            mode,
            alignment,
            bytes,
        });
    }
    // The packed branch never touches the alternate pair. Remove those unused
    // guest descriptors from the native root before staging.
    roots[1][0x60..0x80].fill(0);
    roots[1][0xa0..0xc0].fill(0);
    Ok(Plan {
        lowered,
        roots,
        buffers,
        scalars,
        images,
        outputs,
    })
}

fn native_descriptor(desc: TSharp, va: u64, mode: u32) -> [u32; 8] {
    let mut raw = desc.retargeted(va, mode).0;
    raw[2] |= 1 << 31;
    raw[5] = raw[5] & !(7 << 20) | 4 << 20;
    raw
}

fn stage_image<'d>(
    device: &'d Device,
    bytes: &[u8],
    alignment: u64,
) -> Result<(Buffer<'d>, u64), String> {
    let mut buffer = device.alloc(bytes.len() as u64 + alignment - 1, DOMAIN_GTT)?;
    range(buffer.va, buffer.size as usize, 256)?;
    let va = buffer.va.next_multiple_of(alignment);
    let offset = (va - buffer.va) as usize;
    buffer.try_bytes()?[offset..][..bytes.len()].copy_from_slice(bytes);
    Ok((buffer, va))
}

fn guarded_output<'d>(device: &'d Device, preimage: &[u8]) -> Result<Buffer<'d>, String> {
    if preimage.len() != OUTPUT_BYTES {
        return Err("scene volume preimage has the wrong physical size".into());
    }
    let mut output = device.alloc((2 * GUARD_BYTES + OUTPUT_BYTES) as u64, DOMAIN_GTT)?;
    range(output.va, output.size as usize, GUARD_BYTES as u64)?;
    let memory = output.try_bytes()?;
    memory.fill(GUARD);
    memory[GUARD_BYTES..][..OUTPUT_BYTES].copy_from_slice(preimage);
    Ok(output)
}

fn checked_output(memory: &[u8]) -> Result<Vec<u8>, String> {
    let end = GUARD_BYTES + OUTPUT_BYTES;
    if memory[..GUARD_BYTES]
        .iter()
        .chain(&memory[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("scene volume changed an allocation guard".into());
    }
    Ok(memory[GUARD_BYTES..end].to_vec())
}

/// Execute using the two current ordered output preimages. The selected
/// branch stores every texel of its two physical backing ranges.
pub fn execute(
    device: &Device,
    plan: &Plan,
    preimages: [&[u8]; 2],
) -> Result<[Vec<u8>; 2], String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let alloc = |bytes: &[u8]| -> Result<Buffer<'_>, String> {
        let bo = device.alloc_initialized(bytes, DOMAIN_GTT)?;
        range(bo.va, bytes.len(), 256)?;
        Ok(bo)
    };
    let mut roots = plan.roots.clone();
    let mut refs =
        Vec::with_capacity(plan.buffers.len() + plan.scalars.len() + plan.images.len() + 4);
    for (slot, bytes) in &plan.buffers {
        let bo = alloc(bytes)?;
        let [lo, hi] = address_words(bo.va);
        let old = words::<2>(slot.bytes(&roots))[1];
        put_words(slot.bytes_mut(&mut roots), &[lo, old & !0xffff | hi]);
        refs.push(bo);
    }
    for (slot, bytes) in &plan.scalars {
        let bo = alloc(bytes)?;
        put_words(slot.bytes_mut(&mut roots), &address_words(bo.va));
        refs.push(bo);
    }
    for input in &plan.images {
        let (bo, va) = stage_image(device, &input.bytes, input.alignment)?;
        put_words(
            input.slot.bytes_mut(&mut roots),
            &native_descriptor(input.desc, va, input.mode),
        );
        refs.push(bo);
    }
    let mut outputs = [
        guarded_output(device, preimages[0])?,
        guarded_output(device, preimages[1])?,
    ];
    for ((offset, view), output) in OUTPUT_OFFSETS.into_iter().zip(&plan.outputs).zip(&outputs) {
        let desc = native_descriptor(view.desc, output.va + GUARD_BYTES as u64, tile::S_4KB);
        put_words(&mut roots[1][offset..], &desc);
    }
    let shared = alloc(&roots[0])?;
    let local = alloc(&roots[1])?;
    let code_bytes: Vec<_> = plan
        .lowered
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = alloc(&code_bytes)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: NATIVE_RSRC1,
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: [0, 0]
            .into_iter()
            .chain([shared.va, local.va].into_iter().flat_map(address_words))
            .collect(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = alloc(&commands)?;
    let resources: Vec<_> = [&ib, &code, &shared, &local]
        .into_iter()
        .chain(&refs)
        .chain(&outputs)
        .collect();
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "scene volume dispatch did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok([
        checked_output(outputs[0].try_bytes()?)?,
        checked_output(outputs[1].try_bytes()?)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(controls: [u32; 5]) -> [u32; 8] {
        [
            0x1000_0000,
            controls[0],
            controls[1],
            controls[2],
            controls[3],
            controls[4],
            0,
            0,
        ]
    }

    #[test]
    fn measured_views_have_the_exact_physical_sizes() {
        for s in [SEED, HISTORY].iter().chain(&IMAGE_INPUTS) {
            let image = view(raw(s.controls), s.controls, s.bytes).unwrap();
            assert_eq!(image.layout.total_size, s.bytes as u64);
        }
        let image = view(raw(OUTPUT), OUTPUT, OUTPUT_BYTES).unwrap();
        assert_eq!(
            (image.desc.width(), image.desc.height(), image.desc.depth()),
            (128, 128, 7)
        );
        assert_eq!(image.layout.total_size, 128 * 128 * 8 * 4);
    }

    #[test]
    fn branch_proves_at_most_two_indexed_records_and_full_packed_stores() {
        let mut scalars = vec![0; 0xd58];
        put_words(&mut scalars[0x96c..], &[0xeef]);
        assert!(verified_branch(&scalars).is_ok());
        put_words(&mut scalars[0xa1c..], &[2]);
        assert!(verified_branch(&scalars).is_ok());
        put_words(&mut scalars[0xa1c..], &[1]);
        assert!(verified_branch(&scalars).is_ok());
        put_words(&mut scalars[0xa1c..], &[3]);
        assert!(verified_branch(&scalars).is_err());
        put_words(&mut scalars[0xa1c..], &[2]);
        put_words(&mut scalars[0x96c..], &[0xecf]);
        assert!(verified_branch(&scalars).is_err());
    }

    #[test]
    fn guards_both_sides_of_the_packed_volume() {
        let mut memory = vec![GUARD; 2 * GUARD_BYTES + OUTPUT_BYTES];
        memory[GUARD_BYTES..][..OUTPUT_BYTES].fill(0x1b);
        assert_eq!(checked_output(&memory).unwrap(), vec![0x1b; OUTPUT_BYTES]);
        memory[GUARD_BYTES - 1] ^= 1;
        assert!(checked_output(&memory).is_err());
        memory[GUARD_BYTES - 1] ^= 1;
        memory[GUARD_BYTES + OUTPUT_BYTES] ^= 1;
        assert!(checked_output(&memory).is_err());
    }
}
