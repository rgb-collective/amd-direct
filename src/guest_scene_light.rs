//! Captured CA0B scene-light compute. All descriptor and scalar accesses have
//! static root offsets. The authenticated shader writes only mip zero.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 704;
pub const OUTPUT_BYTES: usize = 0x15500;
pub const MIP_ZERO_OFFSET: usize = 0x5500;
pub const MIP_ZERO_BYTES: usize = 128 * 128 * 4;
const SHA256: [u8; 32] = [
    0x9a, 0xe5, 0x05, 0x62, 0x9a, 0xb3, 0x9f, 0xff, 0xf8, 0x9e, 0x5c, 0xe4, 0x90, 0x49, 0x4e, 0x9d,
    0xb8, 0xfa, 0xd5, 0x69, 0x27, 0x84, 0x18, 0xfc, 0x35, 0xda, 0x73, 0x04, 0x4a, 0x24, 0xfe, 0xdc,
];
const GROUPS: [u32; 3] = [16, 16, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const INITIATOR: u32 = 0x41;
const GUEST_RSRC1: u32 = 0x402c_0207;
const NATIVE_RSRC1: u32 = 0x402c_0208;
const RSRC2: u32 = 0x98c;
const LOCAL_BYTES: usize = 0xc8;
const SHARED_BYTES: usize = 0xb78;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xb9;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy)]
enum Root {
    Shared = 0,
    Local = 1,
}

#[derive(Clone, Copy)]
struct Slot {
    root: Root,
    offset: usize,
}

const fn local(offset: usize) -> Slot {
    Slot {
        root: Root::Local,
        offset,
    }
}

const fn shared(offset: usize) -> Slot {
    Slot {
        root: Root::Shared,
        offset,
    }
}

#[derive(Clone, Copy)]
struct ImageSpec {
    slot: Slot,
    format_width_low: u32,
    width_height: u32,
    view: u32,
    max_mip: u32,
    bytes: usize,
}

const fn local_bc7(offset: usize) -> ImageSpec {
    ImageSpec {
        slot: local(offset),
        format_width_low: 0xcb50_0000,
        width_height: 0x001f_c01f,
        view: 0x9057_0fac,
        max_mip: 7,
        bytes: 0x6000,
    }
}

const fn shared_bc6(offset: usize) -> ImageSpec {
    ImageSpec {
        slot: shared(offset),
        format_width_low: 0xcb30_0000,
        width_height: 0x0107_c07f,
        view: 0x9050_03ac,
        max_mip: 0,
        bytes: 0x88000,
    }
}

const OUTPUT: ImageSpec = ImageSpec {
    slot: local(0x90),
    format_width_low: 0xc240_0000,
    width_height: 0x001f_c01f,
    view: 0x9010_03ac,
    max_mip: 4,
    bytes: OUTPUT_BYTES,
};

const IMAGES: [ImageSpec; 9] = [
    local_bc7(0x30),
    local_bc7(0x50),
    local_bc7(0x70),
    shared_bc6(0x190),
    shared_bc6(0x250),
    ImageSpec {
        slot: shared(0x610),
        format_width_low: 0x8170_0000,
        width_height: 0x001f_c01f,
        view: 0x91b0_022c,
        max_mip: 0,
        bytes: 0x10000,
    },
    ImageSpec {
        slot: shared(0x6f0),
        format_width_low: 0xc470_0000,
        width_height: 0x005f_c05f,
        view: 0x9014_0fac,
        max_mip: 4,
        bytes: 0x17fa00,
    },
    ImageSpec {
        slot: shared(0x730),
        format_width_low: 0xcb30_0000,
        width_height: 0x01ff_c0ff,
        view: 0x905b_03ac,
        max_mip: 11,
        bytes: 0x2ab000,
    },
    ImageSpec {
        slot: shared(0xa10),
        format_width_low: 0xc320_0000,
        width_height: 0x0000_0003,
        view: 0x8000_0fac,
        max_mip: 0,
        bytes: 0x100,
    },
];

#[derive(Clone, Copy)]
struct BufferSpec {
    slot: Slot,
    stride: u32,
    records: u32,
    control: u32,
    start: usize,
    end: usize,
}

const BUFFERS: [BufferSpec; 5] = [
    BufferSpec {
        slot: local(0),
        stride: 1,
        records: 0x154,
        control: 0x3000_5004,
        start: 0x110,
        end: 0x148,
    },
    BufferSpec {
        slot: shared(0x80),
        stride: 0x7fc,
        records: 1,
        control: 0x5204,
        start: 0xf4,
        end: 0x24c,
    },
    BufferSpec {
        slot: shared(0x90),
        stride: 0x800,
        records: 1,
        control: 0x5204,
        start: 0x4fc,
        end: 0x6e0,
    },
    // Exact D4BB record-15 first float, then the fourth reciprocal float.
    BufferSpec {
        slot: shared(0xb0),
        stride: 12,
        records: 32,
        control: 0x5204,
        start: 0xb4,
        end: 0xb8,
    },
    BufferSpec {
        slot: shared(0x60),
        stride: 16,
        records: 1,
        control: 0x5204,
        start: 0xc,
        end: 0x10,
    },
];
const POINTERS: [(Slot, Range<usize>); 5] = [
    (local(0xb0), 0x210..0x240),
    (local(0xb8), 0xc0..0xd0),
    (local(0xc0), 0x10..0x118),
    (shared(0xb60), 0x700..0xb50),
    (shared(0xb70), 0..0x10),
];

enum Link {
    RawPointer,
    Buffer([u32; 4]),
    Texture(TSharp, u32),
}

struct Input {
    slot: Slot,
    link: Link,
    bytes: Vec<u8>,
}

/// Required producer provenance when the ordered reader snapshots a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    Fp16Reduce = 1,
    Reciprocal = 2,
}

pub struct Plan {
    shader: &'static rdna2::Lowered,
    roots: [Vec<u8>; 2],
    inputs: Vec<Input>,
    output: Range<u64>,
    output_desc: TSharp,
    ordered_inputs: [Range<u64>; 2],
}

impl Plan {
    /// Complete guest allocation needed for initialized output staging.
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }

    /// Physical mip zero is a contiguous 64 KiB suffix, without row padding.
    pub fn written_mip(&self) -> Range<u64> {
        self.output.start + MIP_ZERO_OFFSET as u64..self.output.end
    }

    /// The D4BB-written and reciprocal-derived dwords in shader dependency order.
    pub fn ordered_inputs(&self) -> [Range<u64>; 2] {
        self.ordered_inputs.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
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

fn range(base: u64, offset: usize, length: usize, alignment: u64) -> Result<Range<u64>, String> {
    if base == 0 || !base.is_multiple_of(alignment) {
        return Err("CA0B resource base has invalid address or alignment".into());
    }
    let start = base
        .checked_add(offset as u64)
        .ok_or("CA0B resource address overflow")?;
    let end = start
        .checked_add(length as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("CA0B resource exceeds 48-bit GPU addresses")?;
    Ok(start..end)
}

fn disjoint(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.end <= b.start || b.end <= a.start
}

fn read_input(
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    kind: ReadKind,
    output: &Range<u64>,
    source: &Range<u64>,
    bytes: &mut [u8],
) -> Result<(), String> {
    if !disjoint(output, source) {
        return Err("CA0B writable allocation aliases a shader input".into());
    }
    read(kind, source.start, bytes)
}

fn image(raw: [u32; 8], spec: ImageSpec) -> Result<(Range<u64>, tile::Layout), String> {
    if raw[1] & !0xff != spec.format_width_low
        || raw[2..]
            != [
                spec.width_height,
                spec.view,
                0,
                0x0070_0000 | spec.max_mip << 4,
                0,
                0,
            ]
    {
        return Err(format!(
            "CA0B T# at root offset {:#x} differs from the captured view",
            spec.slot.offset
        ));
    }
    let desc = TSharp(raw);
    let format = tile::format(desc.format()).ok_or("CA0B texture format missing in AddrLib")?;
    let surface = desc.surface(format, spec.max_mip + 1, 1)?;
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != spec.bytes as u64 {
        return Err("CA0B texture storage differs from the captured footprint".into());
    }
    // Retiling from R_X to standard S uses the captured console layout, including its
    // tile equation. This particular 64 KiB allocation has zero pipe/bank XOR.
    let allocation = range(
        desc.base_field(),
        0,
        spec.bytes,
        u64::from(layout.base_align),
    )?;
    Ok((allocation, layout))
}

fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_DWORDS * 4 || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("CA0B shader differs from the captured digest".into());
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
            ) != (976, 33, 97, 7, 0, 0)
                || !lower.islands.is_empty()
            {
                return Err("CA0B lowering differs from the verified desktop shader".into());
            }
            Ok(lower)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn read_root_slot(
    roots: &mut [Vec<u8>; 2],
    shared_base: u64,
    offset: usize,
    len: usize,
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    output: &Range<u64>,
) -> Result<(), String> {
    let source = range(shared_base, offset, len, 8)?;
    read_input(
        read,
        ReadKind::Ordinary,
        output,
        &source,
        &mut roots[Root::Shared as usize][offset..offset + len],
    )
}

/// Snapshots only reached descriptor and scalar windows. For generated inputs
/// the reader must supply the ordered producer's fenced bytes at this dispatch.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [GUEST_RSRC1, RSRC2, 0]
    {
        return Err("CA0B launch differs from the captured wave64 dispatch".into());
    }
    let shader = lower(shader)?;
    // The shader overwrites s0:s1 before reading them.
    let [_, _, slo, shi, llo, lhi, _, _] = request.user_data;
    let shared_base = address([slo, shi]);
    let local_base = address([llo, lhi]);
    let local_range = range(local_base, 0, LOCAL_BYTES, 8)?;
    let mut roots = [vec![0; SHARED_BYTES], vec![0; LOCAL_BYTES]];
    read(
        ReadKind::Ordinary,
        local_range.start,
        &mut roots[Root::Local as usize],
    )?;
    let output_desc = TSharp(words(&roots[Root::Local as usize][OUTPUT.slot.offset..]));
    let (output, layout) = image(output_desc.0, OUTPUT)?;
    let mip = &layout.mips[0];
    if !disjoint(&local_range, &output)
        || (
            mip.offset,
            mip.size,
            mip.pitch,
            mip.rows_padded,
            mip.in_tail,
        ) != (
            MIP_ZERO_OFFSET as u64,
            MIP_ZERO_BYTES as u64,
            128,
            128,
            false,
        )
    {
        return Err("CA0B output aliases the local root or has an unsupported mip layout".into());
    }

    let mut inputs = Vec::with_capacity(BUFFERS.len() + POINTERS.len() + IMAGES.len());
    let mut ordered_inputs = [0..0, 0..0];
    for spec in BUFFERS {
        if matches!(spec.slot.root, Root::Shared) {
            read_root_slot(
                &mut roots,
                shared_base,
                spec.slot.offset,
                16,
                &mut read,
                &output,
            )?;
        }
        let raw @ [lo, hi, records, control] =
            words(&roots[spec.slot.root as usize][spec.slot.offset..]);
        if (hi >> 16, records, control) != (spec.stride, spec.records, spec.control)
            || spec.end > (spec.stride * spec.records) as usize
        {
            return Err(format!(
                "CA0B V# at root offset {:#x} differs from the captured buffer",
                spec.slot.offset
            ));
        }
        let source = range(
            address([lo, hi & 0xffff]),
            spec.start,
            spec.end - spec.start,
            4,
        )?;
        let kind = match (spec.slot.root, spec.slot.offset) {
            (Root::Shared, 0xb0) => {
                ordered_inputs[0] = source.clone();
                ReadKind::Fp16Reduce
            }
            (Root::Shared, 0x60) => {
                ordered_inputs[1] = source.clone();
                ReadKind::Reciprocal
            }
            _ => ReadKind::Ordinary,
        };
        let mut bytes = vec![0; spec.end];
        read_input(&mut read, kind, &output, &source, &mut bytes[spec.start..])?;
        inputs.push(Input {
            slot: spec.slot,
            link: Link::Buffer(raw),
            bytes,
        });
    }

    for (slot, offsets) in POINTERS {
        if matches!(slot.root, Root::Shared) {
            read_root_slot(&mut roots, shared_base, slot.offset, 8, &mut read, &output)?;
        }
        let base = address(words(&roots[slot.root as usize][slot.offset..]));
        let source = range(base, offsets.start, offsets.len(), 4)?;
        let mut bytes = vec![0; offsets.end];
        read_input(
            &mut read,
            ReadKind::Ordinary,
            &output,
            &source,
            &mut bytes[offsets.start..],
        )?;
        inputs.push(Input {
            slot,
            link: Link::RawPointer,
            bytes,
        });
    }

    for spec in IMAGES {
        if matches!(spec.slot.root, Root::Shared) {
            read_root_slot(
                &mut roots,
                shared_base,
                spec.slot.offset,
                32,
                &mut read,
                &output,
            )?;
        }
        let desc = TSharp(words(&roots[spec.slot.root as usize][spec.slot.offset..]));
        let (source, layout) = image(desc.0, spec)?;
        let mut bytes = vec![0; spec.bytes];
        read_input(&mut read, ReadKind::Ordinary, &output, &source, &mut bytes)?;
        let mode = if tile::same_on_every_gfx10(desc.tile_mode()) {
            desc.tile_mode()
        } else {
            if desc.tile_mode() != tile::R_X_64KB {
                return Err("CA0B image has unsupported pipe-dependent tile mode".into());
            }
            let (native, tiled) = tile::retile(&layout.surface, &bytes, tile::S_256B)?;
            bytes = tiled;
            native.mode
        };
        inputs.push(Input {
            slot: spec.slot,
            link: Link::Texture(desc, mode),
            bytes,
        });
    }

    Ok(Plan {
        shader,
        roots,
        inputs,
        output,
        output_desc,
        ordered_inputs,
    })
}

fn native_tsharp(desc: TSharp, va: u64, mode: u32) -> [u32; 8] {
    let mut raw = desc.retargeted(va, mode).0;
    raw[2] |= 1 << 31;
    raw[5] = raw[5] & 0xf0 | 4 << 20;
    raw
}

fn set_link(root: &mut [u8], input: &Input, va: u64) {
    let bytes = &mut root[input.slot.offset..];
    let [lo, hi] = address_words(va);
    match input.link {
        Link::RawPointer => put_words(bytes, &[lo, hi]),
        Link::Buffer(mut raw) => {
            raw[0] = lo;
            raw[1] = raw[1] & !0xffff | hi;
            put_words(bytes, &raw);
        }
        Link::Texture(desc, mode) => put_words(bytes, &native_tsharp(desc, va, mode)),
    }
}

fn guarded_upload<'d>(device: &'d Device, bytes: &[u8]) -> Result<Buffer<'d>, String> {
    let mut bo = device.alloc((2 * GUARD_BYTES + bytes.len()) as u64, DOMAIN_GTT)?;
    range(bo.va, 0, bo.size as usize, GUARD_BYTES as u64)?;
    let mapped = bo.try_bytes()?;
    mapped.fill(GUARD);
    mapped[GUARD_BYTES..][..bytes.len()].copy_from_slice(bytes);
    Ok(bo)
}

fn guarded_address(bo: &Buffer<'_>) -> u64 {
    bo.va + GUARD_BYTES as u64
}

fn guarded_payload<'a>(bo: &'a mut Buffer<'_>, size: usize) -> Result<&'a [u8], String> {
    let mapped = bo.try_bytes()?;
    let end = GUARD_BYTES + size;
    if mapped[..GUARD_BYTES]
        .iter()
        .chain(&mapped[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("CA0B changed a native buffer guard".into());
    }
    Ok(&mapped[GUARD_BYTES..end])
}

fn check_output(before: &[u8], after: &[u8]) -> Result<(), String> {
    if before.len() != OUTPUT_BYTES || after.len() != OUTPUT_BYTES {
        return Err("CA0B output must cover the full 0x15500-byte guest mip allocation".into());
    }
    if before[..MIP_ZERO_OFFSET] != after[..MIP_ZERO_OFFSET] {
        return Err("CA0B changed a higher mip or padding outside the written 128² mip".into());
    }
    Ok(())
}

/// Runs the exact shader in private native BOs and returns the fenced guest
/// allocation only when all read-only inputs, other mips and guards survived.
pub fn execute(device: &Device, plan: &Plan, output_preimage: &[u8]) -> Result<Vec<u8>, String> {
    if output_preimage.len() != OUTPUT_BYTES {
        return Err("CA0B output preimage must cover exactly 0x15500 bytes".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut output = guarded_upload(device, output_preimage)?;
    let mut roots = plan.roots.clone();
    let mut inputs = Vec::with_capacity(plan.inputs.len());
    for input in &plan.inputs {
        let bo = guarded_upload(device, &input.bytes)?;
        set_link(
            &mut roots[input.slot.root as usize],
            input,
            guarded_address(&bo),
        );
        inputs.push(bo);
    }
    put_words(
        &mut roots[Root::Local as usize][OUTPUT.slot.offset..],
        &native_tsharp(plan.output_desc, guarded_address(&output), tile::S_256B),
    );
    let mut shared = guarded_upload(device, &roots[Root::Shared as usize])?;
    let mut local = guarded_upload(device, &roots[Root::Local as usize])?;
    let code = device.alloc_shader(&plan.shader.code)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: NATIVE_RSRC1,
        rsrc2: RSRC2,
        rsrc3: 0,
        threads: THREADS,
        groups: GROUPS,
        user_data: [0, guarded_address(&shared), guarded_address(&local)]
            .into_iter()
            .flat_map(address_words)
            .collect(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream
        .dw
        .last_mut()
        .ok_or("CA0B dispatch packet is empty")? = INITIATOR;
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;

    let mut resources = vec![&ib, &code, &shared, &local, &output];
    resources.extend(inputs.iter());
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "CA0B did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    for (input, bo) in plan.inputs.iter().zip(&mut inputs) {
        if guarded_payload(bo, input.bytes.len())? != input.bytes {
            return Err("CA0B changed a read-only input".into());
        }
    }
    for (expected, bo) in roots.iter().zip([&mut shared, &mut local]) {
        if guarded_payload(bo, expected.len())? != expected {
            return Err("CA0B changed a read-only descriptor root".into());
        }
    }
    let output = guarded_payload(&mut output, OUTPUT_BYTES)?;
    check_output(output_preimage, output)?;
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_mip_zero_is_a_full_unpadded_suffix() {
        let raw = [
            0x10dc_7b08,
            0xc240_0000,
            0x001f_c01f,
            0x9010_03ac,
            0,
            0x0070_0040,
            0,
            0,
        ];
        let (range, layout) = image(raw, OUTPUT).unwrap();
        assert_eq!(range, 0x10dc_7b0800..0x10dc_7c5d00);
        let mut touched = vec![false; OUTPUT_BYTES];
        for y in 0..128 {
            for x in 0..128 {
                let start = layout.offset(0, x, y, 0) as usize;
                for seen in &mut touched[start..start + 4] {
                    assert!(!*seen);
                    *seen = true;
                }
            }
        }
        assert!(touched[..MIP_ZERO_OFFSET].iter().all(|&seen| !seen));
        assert!(touched[MIP_ZERO_OFFSET..].iter().all(|&seen| seen));

        let before = vec![0xa5; OUTPUT_BYTES];
        let mut after = before.clone();
        after[MIP_ZERO_OFFSET..].fill(0xd5);
        check_output(&before, &after).unwrap();
        after[MIP_ZERO_OFFSET - 1] ^= 1;
        assert!(check_output(&before, &after).is_err());
    }

    #[test]
    fn preserves_desktop_formats_and_rejects_an_unmeasured_view() {
        let mut raw = [
            0x1060_4200,
            0x8170_0000,
            0x001f_c01f,
            0x91b0_022c,
            0,
            0x0070_0000,
            0,
            0,
        ];
        let (_, guest) = image(raw, IMAGES[5]).unwrap();
        let (native, bytes) =
            tile::retile(&guest.surface, &vec![0; 0x10000], tile::S_256B).unwrap();
        let rebound = TSharp(native_tsharp(TSharp(raw), 0x3000, native.mode));
        assert_eq!(
            (
                rebound.width(),
                rebound.height(),
                rebound.format(),
                rebound.dst_sel()
            ),
            (127, 128, 23, 0x22c)
        );
        assert_eq!(
            (rebound.base_field(), rebound.tile_mode(), bytes.len()),
            (0x3000, tile::S_256B, 0x10000)
        );
        raw[0] |= 1; // Unmeasured guest XOR.
        assert!(image(raw, IMAGES[5]).is_err());
    }
}
