//! Native replay of the captured D559 scene resolve. Ordered producer reads
//! are authorized by the caller. The guest destination read stays disabled.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
pub use crate::guest_scene_volume::ReadKind;
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 2172;
pub const OUTPUT_BYTES: usize = 512 * 512 * 4;
const SHA256: [u8; 32] = [
    0xd3, 0x0a, 0xd2, 0xaa, 0xf1, 0x39, 0x90, 0x20, 0x01, 0xf3, 0xb3, 0xb4, 0xff, 0x10, 0x20, 0xfb,
    0xae, 0xac, 0x5c, 0x09, 0xd7, 0x38, 0xae, 0xd7, 0xa9, 0x8c, 0x11, 0xa7, 0xce, 0x72, 0x80, 0x3a,
];
const GROUPS: [u32; 3] = [64, 64, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const INITIATOR: u32 = 0x41;
const GUEST_RSRC: [u32; 3] = [0x402c_0311, 0x0001_898c, 0];
const NATIVE_RSRC1: u32 = 0x402c_0312;
const SHARED_BYTES: usize = 0xb68;
const LOCAL_BYTES: usize = 0x60;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xb7;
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

const fn shared(offset: usize) -> Slot {
    Slot {
        root: Root::Shared,
        offset,
    }
}

const fn local(offset: usize) -> Slot {
    Slot {
        root: Root::Local,
        offset,
    }
}

#[derive(Clone, Copy)]
struct ImageSpec {
    slot: Slot,
    kind: ReadKind,
    // Complete measured nonaddress fields of the T#, including physical max mip.
    words: [u32; 5],
    bytes: usize,
}

const INPUTS: [ImageSpec; 8] = [
    ImageSpec {
        slot: shared(0x1f0),
        kind: ReadKind::Ordinary,
        words: [0xcb10_0000, 0x001f_c01f, 0xa057_022c, 0x7f, 7],
        bytes: 2_818_048,
    },
    ImageSpec {
        slot: shared(0x230),
        kind: ReadKind::Ordinary,
        words: [0xc380_0000, 0x003f_c03f, 0xa050_0fac, 0xf, 0],
        bytes: 4_194_304,
    },
    ImageSpec {
        slot: shared(0x3d0),
        kind: ReadKind::Fp16Image,
        words: [0xc470_0000, 0x001f_c01f, 0x91b6_0fac, 0, 6],
        bytes: 196_608,
    },
    ImageSpec {
        slot: shared(0x410),
        kind: ReadKind::Ordinary,
        words: [0xc320_0000, 0x000f_c03f, 0x9010_0fac, 0, 0],
        bytes: 65_536,
    },
    ImageSpec {
        slot: shared(0x5f0),
        kind: ReadKind::Ordinary,
        words: [0xc840_0000, 0x0007_c007, 0x9010_03ac, 0, 0],
        bytes: 4_096,
    },
    ImageSpec {
        slot: shared(0x6f0),
        kind: ReadKind::Ordinary,
        words: [0xc470_0000, 0x005f_c05f, 0x9014_0fac, 0, 4],
        bytes: 1_571_328,
    },
    ImageSpec {
        slot: shared(0x910),
        kind: ReadKind::SceneVolume,
        words: [0xc840_0000, 0x001f_c01f, 0xa050_03ac, 7, 0],
        bytes: 524_288,
    },
    ImageSpec {
        slot: shared(0xa10),
        kind: ReadKind::Ordinary,
        words: [0xc320_0000, 0x0000_0003, 0x8000_0fac, 0, 0],
        bytes: 256,
    },
];

const OUTPUT: ImageSpec = ImageSpec {
    slot: local(0x30),
    kind: ReadKind::Ordinary,
    words: [0xc240_0000, 0x007f_c07f, 0x9010_03ac, 0, 0],
    bytes: OUTPUT_BYTES,
};

struct BufferSpec {
    slot: Slot,
    controls: [u32; 3],
    offsets: Range<usize>,
    kind: ReadKind,
}

const BUFFERS: [BufferSpec; 5] = [
    BufferSpec {
        slot: local(0x20),
        controls: [1, 0x120, 0x3000_5004],
        offsets: 0x38..0x3c,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0x60),
        controls: [16, 1, 0x5204],
        offsets: 8..16,
        kind: ReadKind::Reciprocal,
    },
    BufferSpec {
        slot: shared(0x80),
        controls: [0x7fc, 1, 0x5204],
        offsets: 0x258..0x260,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0x90),
        controls: [0x800, 1, 0x5204],
        offsets: 0x4c8..0x4cc,
        kind: ReadKind::Ordinary,
    },
    BufferSpec {
        slot: shared(0xb0),
        controls: [12, 32, 0x5204],
        offsets: 0x9c..0xa0,
        kind: ReadKind::Fp16Reduce,
    },
];
const POINTERS: [(Slot, Range<usize>); 4] = [
    (shared(0xb60), 0x350..0xd54),
    (shared(0xb50), 0..0xec),
    (local(0x50), 0x210..0x240),
    (local(0x58), 0xc0..0xcc),
];

enum Binding {
    Pointer,
    Buffer([u32; 4]),
    Image(TSharp, u32),
}

struct Input {
    slot: Slot,
    binding: Binding,
    payload: Vec<u8>,
    alignment: u64,
}

pub struct Plan {
    code: &'static rdna2::Lowered,
    roots: [Vec<u8>; 2],
    inputs: Vec<Input>,
    output: Range<u64>,
    output_desc: TSharp,
}

impl Plan {
    /// Complete 512² R11G11B10 guest allocation.
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * (i + 1)].try_into().unwrap()))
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
    if base < 4096 || !base.is_multiple_of(alignment) {
        return Err("D559 resource base has invalid address or alignment".into());
    }
    let start = base
        .checked_add(offset as u64)
        .ok_or("D559 resource address overflow")?;
    let end = start
        .checked_add(length as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("D559 resource exceeds 48-bit GPU addresses")?;
    Ok(start..end)
}

fn disjoint(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.end <= b.start || b.end <= a.start
}

fn read_input(
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    kind: ReadKind,
    output: &Range<u64>,
    source: Range<u64>,
    payload: &mut [u8],
) -> Result<(), String> {
    if !disjoint(output, &source) {
        return Err("D559 destination aliases a shader input".into());
    }
    read(kind, source.start, payload)
}

fn image(raw: [u32; 8], spec: ImageSpec) -> Result<(Range<u64>, tile::Layout), String> {
    let [format, extent, view, depth, max_mip] = spec.words;
    if raw[1] & !0xff != format
        || raw[2..] != [extent, view, depth, 0x0070_0000 | max_mip << 4, 0, 0]
    {
        return Err(format!(
            "D559 texture at root offset {:#x} differs from the captured view",
            spec.slot.offset
        ));
    }
    let desc = TSharp(raw);
    let format = tile::format(desc.format()).ok_or("D559 texture format is unavailable")?;
    let surface = desc.surface(format, max_mip + 1, 1)?;
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != spec.bytes as u64 {
        return Err("D559 texture storage differs from the captured footprint".into());
    }
    // The only X surface is the exact console FP16 chain with zero pipe/bank XOR.
    let allocation = range(desc.base_field(), 0, spec.bytes, layout.base_align.into())?;
    Ok((allocation, layout))
}

fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_DWORDS * 4 || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("D559 shader differs from the authenticated capture".into());
    }
    LOWERED
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let code = rdna2::lower(&words)?;
            rdna2::verify(&words, &code)?;
            if (code.code.len(), code.vgprs, code.mads, code.branches) != (2892, 73, 276, 29)
                || code.pc_relocs != 0
                || code.image_sample_adjustments != 0
                || !code.islands.is_empty()
            {
                return Err("D559 lowering differs from the audited desktop program".into());
            }
            Ok(code)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn checked_tile_mapping(scalars: &[u8]) -> Result<(), String> {
    // Inputs start at (0,0) with unit step. The final integer tiling keeps
    // the lane's offset within its 16² tile and rotates tile indices by
    // (18,16) modulo 32. All 512² pixels are covered once.
    if words::<4>(&scalars[0xad0..]) != [0, 0, 1, 32]
        || words::<2>(&scalars[0xae4..]) != [18, 16]
        || words::<1>(&scalars[0xb10..]) != [16]
        || words::<1>(&scalars[0x7fc..]) != [0x3f00_0000]
    {
        return Err("D559 uses an unverified destination mapping or feedback predicate".into());
    }
    // The output IMAGE_LOAD at +0x2184 is dominated by the scalar
    // ad8 > 1 && f32(7fc) > 0 predicate. Captured ad8 is 1.
    Ok(())
}

fn checked_density(scalars: &[u8], offsets: &[usize]) -> Result<(), String> {
    // The inner ray loop count comes from sqrt(max(transmittance)), with
    // transmittance initialized to 1 and attenuated by exp2(-density*step).
    // These coefficients (including both endpoints of scalar interpolation)
    // keep density nonnegative. The separate outer loop has a hard 10000 cap.
    if offsets.iter().any(|&offset| {
        let value = f32::from_bits(words::<1>(&scalars[offset..])[0]);
        !value.is_finite() || value < 0.0
    }) {
        return Err("D559 has a negative or nonfinite captured density coefficient".into());
    }
    Ok(())
}

fn read_slot(
    roots: &mut [Vec<u8>; 2],
    shared_base: u64,
    slot: Slot,
    length: usize,
    output: &Range<u64>,
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    if matches!(slot.root, Root::Shared) {
        let source = range(shared_base, slot.offset, length, 8)?;
        read_input(
            read,
            ReadKind::Ordinary,
            output,
            source,
            &mut roots[Root::Shared as usize][slot.offset..][..length],
        )?;
    }
    Ok(())
}

/// Snapshots exact resource windows in guest order. The reader receives typed
/// producer roles for the two scalar values, FP16 chain and packed scene volume.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != GUEST_RSRC
    {
        return Err("D559 launch differs from the captured wave64 dispatch".into());
    }
    let code = lower(shader)?;
    let [_, _, slo, shi, llo, lhi, _, _] = request.user_data;
    let shared_base = address([slo, shi]);
    let local_range = range(address([llo, lhi]), 0, LOCAL_BYTES, 8)?;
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
        ) != (0, OUTPUT_BYTES as u64, 512, 512, false)
    {
        return Err("D559 destination aliases the local root or has an unsupported layout".into());
    }

    let mut inputs = Vec::with_capacity(POINTERS.len() + BUFFERS.len() + INPUTS.len());
    for (slot, offsets) in POINTERS {
        read_slot(&mut roots, shared_base, slot, 8, &output, &mut read)?;
        let base = address(words(&roots[slot.root as usize][slot.offset..]));
        let source = range(base, offsets.start, offsets.len(), 4)?;
        let mut payload = vec![0; offsets.end];
        read_input(
            &mut read,
            ReadKind::Ordinary,
            &output,
            source,
            &mut payload[offsets],
        )?;
        if matches!(slot.root, Root::Shared) {
            match slot.offset {
                0xb60 => {
                    checked_tile_mapping(&payload)?;
                    checked_density(&payload, &[0x3b0, 0x3b4, 0x3b8])?;
                }
                0xb50 => checked_density(
                    &payload,
                    &[
                        0x34, 0x38, 0x3c, 0x44, 0x48, 0x4c, 0x60, 0x64, 0x68, 0x84, 0x88, 0x8c,
                        0xb4, 0xc0, 0xc4,
                    ],
                )?,
                _ => unreachable!("shared D559 pointer table is fixed"),
            }
        }
        inputs.push(Input {
            slot,
            binding: Binding::Pointer,
            payload,
            alignment: 8,
        });
    }
    for spec in BUFFERS {
        read_slot(&mut roots, shared_base, spec.slot, 16, &output, &mut read)?;
        let raw @ [lo, hi, records, control] =
            words(&roots[spec.slot.root as usize][spec.slot.offset..]);
        if [hi >> 16, records, control] != spec.controls
            || spec.offsets.end > (spec.controls[0] * spec.controls[1]) as usize
        {
            return Err(format!(
                "D559 V# at root offset {:#x} differs from the captured buffer",
                spec.slot.offset
            ));
        }
        let base = address([lo, hi & 0xffff]);
        let source = range(base, spec.offsets.start, spec.offsets.len(), 4)?;
        let mut payload = vec![0; spec.offsets.end];
        read_input(
            &mut read,
            spec.kind,
            &output,
            source,
            &mut payload[spec.offsets],
        )?;
        inputs.push(Input {
            slot: spec.slot,
            binding: Binding::Buffer(raw),
            payload,
            alignment: 4,
        });
    }
    for spec in INPUTS {
        read_slot(&mut roots, shared_base, spec.slot, 32, &output, &mut read)?;
        let desc = TSharp(words(&roots[spec.slot.root as usize][spec.slot.offset..]));
        let (source, guest) = image(desc.0, spec)?;
        let mut payload = vec![0; spec.bytes];
        read_input(&mut read, spec.kind, &output, source, &mut payload)?;
        let (mode, alignment) = if tile::same_on_every_gfx10(desc.tile_mode()) {
            (desc.tile_mode(), guest.base_align.into())
        } else if desc.tile_mode() == tile::R_X_64KB {
            let (native, tiled) = tile::retile(&guest.surface, &payload, tile::S_64KB)?;
            payload = tiled;
            let layout = tile::Layout::new(&native)?;
            if payload.len() as u64 != layout.total_size {
                return Err("D559 retiled FP16 data does not fill its native mip chain".into());
            }
            (native.mode, layout.base_align.into())
        } else {
            return Err("D559 image uses an unverified native tile family".into());
        };
        inputs.push(Input {
            slot: spec.slot,
            binding: Binding::Image(desc, mode),
            payload,
            alignment,
        });
    }
    Ok(Plan {
        code,
        roots,
        inputs,
        output,
        output_desc,
    })
}

fn native_tsharp(desc: TSharp, va: u64, mode: u32) -> [u32; 8] {
    let mut words = desc.retargeted(va, mode).0;
    words[2] |= 1 << 31;
    words[5] = words[5] & 0xf0 | 4 << 20;
    words
}

fn bind(root: &mut [u8], input: &Input, address: u64) {
    let dst = &mut root[input.slot.offset..];
    let [lo, hi] = address_words(address);
    match input.binding {
        Binding::Pointer => put_words(dst, &[lo, hi]),
        Binding::Buffer(mut raw) => {
            raw[0] = lo;
            raw[1] = raw[1] & !0xffff | hi;
            put_words(dst, &raw);
        }
        Binding::Image(desc, mode) => put_words(dst, &native_tsharp(desc, address, mode)),
    }
}

struct Guarded<'d> {
    bo: Buffer<'d>,
    offset: usize,
    size: usize,
}

impl<'d> Guarded<'d> {
    fn new(device: &'d Device, bytes: &[u8], alignment: u64) -> Result<Self, String> {
        let allocation = 2 * GUARD_BYTES + bytes.len() + alignment as usize - 1;
        let mut bo = device.alloc(allocation as u64, DOMAIN_GTT)?;
        let data = (bo.va + GUARD_BYTES as u64).next_multiple_of(alignment);
        range(data, 0, bytes.len(), alignment)?;
        let offset = (data - bo.va) as usize;
        let memory = bo.try_bytes()?;
        memory.fill(GUARD);
        memory[offset..][..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            bo,
            offset,
            size: bytes.len(),
        })
    }

    fn va(&self) -> u64 {
        self.bo.va + self.offset as u64
    }

    fn checked_payload(&mut self) -> Result<&[u8], String> {
        let memory = self.bo.try_bytes()?;
        let end = self.offset + self.size;
        if memory[..self.offset]
            .iter()
            .chain(&memory[end..])
            .any(|&byte| byte != GUARD)
        {
            return Err("D559 changed a native buffer guard".into());
        }
        Ok(&memory[self.offset..end])
    }
}

/// Runs the original shader on a private target and returns the whole fenced
/// physical allocation. The preimage also permits independent coverage checks
/// against different initial contents.
pub fn execute(device: &Device, plan: &Plan, output_preimage: &[u8]) -> Result<Vec<u8>, String> {
    if output_preimage.len() != OUTPUT_BYTES {
        return Err("D559 preimage must cover exactly the 1 MiB output allocation".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut output = Guarded::new(device, output_preimage, 256)?;
    let mut roots = plan.roots.clone();
    let mut inputs = Vec::with_capacity(plan.inputs.len());
    for input in &plan.inputs {
        let bo = Guarded::new(device, &input.payload, input.alignment)?;
        bind(&mut roots[input.slot.root as usize], input, bo.va());
        inputs.push(bo);
    }
    put_words(
        &mut roots[Root::Local as usize][OUTPUT.slot.offset..],
        &native_tsharp(plan.output_desc, output.va(), tile::S_256B),
    );
    let mut shared = Guarded::new(device, &roots[Root::Shared as usize], 8)?;
    let mut local = Guarded::new(device, &roots[Root::Local as usize], 8)?;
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
        rsrc1: NATIVE_RSRC1,
        rsrc2: GUEST_RSRC[1],
        rsrc3: 0,
        groups: GROUPS,
        threads: THREADS,
        user_data: [0, shared.va(), local.va()]
            .into_iter()
            .flat_map(address_words)
            .collect(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream
        .dw
        .last_mut()
        .ok_or("D559 dispatch packet is empty")? = INITIATOR;
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;
    let mut references = vec![&ib, &code, &shared.bo, &local.bo, &output.bo];
    references.extend(inputs.iter().map(|input| &input.bo));
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &references, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "D559 did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    for (bo, expected) in inputs.iter_mut().zip(&plan.inputs) {
        if bo.checked_payload()? != expected.payload {
            return Err("D559 changed a read-only input".into());
        }
    }
    for (bo, expected) in [&mut shared, &mut local].into_iter().zip(&roots) {
        if bo.checked_payload()? != expected {
            return Err("D559 changed a read-only descriptor root".into());
        }
    }
    Ok(output.checked_payload()?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_mapping_is_bijective_and_rejects_feedback() {
        let mut scalar = [0; 0xd54];
        put_words(&mut scalar[0xad0..], &[0, 0, 1, 32]);
        put_words(&mut scalar[0xae4..], &[18, 16]);
        put_words(&mut scalar[0x7fc..], &[0x3f00_0000]);
        put_words(&mut scalar[0xb10..], &[16]);
        checked_tile_mapping(&scalar).unwrap();
        let map = |pos: usize, rotation: usize| ((pos / 16 + rotation) % 32) * 16 + (pos % 16);
        assert_eq!((map(0, 18), map(0, 16)), (288, 256));
        let mut seen = [false; 512 * 512];
        for y in 0..512 {
            for x in 0..512 {
                let at = map(y, 16) * 512 + map(x, 18);
                assert!(!std::mem::replace(&mut seen[at], true));
            }
        }
        assert!(seen.into_iter().all(|bit| bit));
        put_words(&mut scalar[0xad8..], &[2]);
        assert!(checked_tile_mapping(&scalar).is_err());
    }

    #[test]
    fn rejects_negative_or_nonfinite_attenuation_operands() {
        let mut coefficients = [0; 12];
        checked_density(&coefficients, &[0, 4, 8]).unwrap();
        put_words(
            &mut coefficients,
            &[1.0f32.to_bits(), (-1.0f32).to_bits(), 0],
        );
        assert!(checked_density(&coefficients, &[0, 4, 8]).is_err());
        put_words(
            &mut coefficients,
            &[1.0f32.to_bits(), f32::NAN.to_bits(), 0],
        );
        assert!(checked_density(&coefficients, &[0, 4, 8]).is_err());
    }

    #[test]
    fn native_three_dimensional_input_preserves_format_and_extent() {
        let raw = [
            0x0610_0000,
            0xcb10_0008,
            0x001f_c01f,
            0xa057_022c,
            0x7f,
            0x0070_0070,
            0,
            0,
        ];
        let (_, layout) = image(raw, INPUTS[0]).unwrap();
        assert_eq!(layout.total_size, 2_818_048);
        let rebound = TSharp(native_tsharp(TSharp(raw), 0x4000, tile::S_4KB));
        assert_eq!(
            (
                rebound.format(),
                rebound.width(),
                rebound.height(),
                rebound.depth()
            ),
            (177, 128, 128, 127)
        );
        assert_eq!(
            (
                rebound.base_level(),
                rebound.last_level(),
                rebound.max_mip()
            ),
            (0, 7, 7)
        );
    }
}
