//! The captured 6C76 lighting expansion, after retirement of the coefficient
//! array and the two producers of the composite mip allocation.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 216;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;
pub const OUTPUT_BYTES: usize = 128 * 128 * 7 * 8;
pub const INDIRECT_BYTES: usize = 32 * 32 * 7 * 8;
pub const COMPOSITE_MIP0_BYTES: usize = 128 * 128 * 4;
pub const COMPOSITE_TAIL_BYTES: usize = 21_760;
const COMPOSITE_BYTES: usize = COMPOSITE_MIP0_BYTES + COMPOSITE_TAIL_BYTES;
const MASK_BYTES: usize = 24_576;
const INITIATOR: u32 = 0x41;
const GROUPS: [u32; 3] = [16, 16, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c0148, 0x988, 0];
const SHA256: &str = "054762c14f5936b808982e91ff591b87b14bd3ac755ec3bfa96a944867318942";
const LOCAL_BYTES: usize = 0xb0;
const SHARED_BYTES: usize = 0xa0;
const IMAGE_SLOTS: [usize; 4] = [0x00, 0x40, 0x60, 0x80];
const IMAGE_BYTES: [usize; 4] = [INDIRECT_BYTES, COMPOSITE_BYTES, MASK_BYTES, OUTPUT_BYTES];
// Complete non-address fields: word1 with its low address byte removed, then words2..7.
const IMAGE_VIEWS: [[u32; 7]; 4] = [
    [0xc4700000, 0x0007c007, 0xd0100fac, 6, 0x00700000, 0, 0],
    [0xc2400000, 0x001fc01f, 0x901403ac, 0, 0x00700040, 0, 0],
    [0xcb500000, 0x001fc01f, 0x90570fac, 0, 0x00700070, 0, 0],
    [0xc4700000, 0x001fc01f, 0xd0100fac, 6, 0x00700000, 0, 0],
];
const GUARD_BYTES: usize = 4096;
const CANARY: u8 = 0x6c;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    CompositeMip0 = 6,
    IndirectLighting = 7,
    CompositeTail = 9,
}

pub struct Plan {
    code: &'static rdna2::Lowered,
    output: Range<u64>,
    descriptors: [TSharp; 4],
    coefficients: Vec<u8>,
    composite: Vec<u8>,
    mask: Vec<u8>,
    bounds: [u8; 0xc8],
    frame: [u8; 0x110],
    projection: [u8; 0x800],
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn encoded(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn put(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (slot, value) in bytes[offset..].chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

fn span(base: u64, offset: usize, bytes: usize, align: u64) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(align) {
        return Err("6C76 resource address is invalid or misaligned".into());
    }
    let start = base
        .checked_add(offset as u64)
        .ok_or("6C76 resource offset overflows")?;
    let end = start
        .checked_add(bytes as u64)
        .filter(|&end| end <= 1 << 48)
        .ok_or("6C76 resource exceeds the 48-bit address space")?;
    Ok(start..end)
}

fn disjoint(first: &Range<u64>, second: &Range<u64>) -> bool {
    first.end <= second.start || second.end <= first.start
}

fn image_view(desc: TSharp, index: usize) -> Result<Range<u64>, String> {
    let [_, high, extent, controls, array, mips, metadata0, metadata1] = desc.0;
    if [
        high & !0xff,
        extent,
        controls,
        array,
        mips,
        metadata0,
        metadata1,
    ] != IMAGE_VIEWS[index]
    {
        return Err(format!(
            "unsupported 6C76 image T# at local +{:#x}",
            IMAGE_SLOTS[index]
        ));
    }
    let alignment = if index == 2 { 4096 } else { 256 };
    span(desc.base_field(), 0, IMAGE_BYTES[index], alignment)
}

fn check_layouts() -> Result<(), String> {
    for (format, side, layers, levels, bytes) in [
        (71, 32, 7, 1, INDIRECT_BYTES),
        (36, 128, 1, 5, COMPOSITE_BYTES),
        (71, 128, 7, 1, OUTPUT_BYTES),
    ] {
        let surface = tile::Surface::new_2d(
            tile::S_256B,
            tile::format(format).unwrap(),
            side,
            side,
            layers,
            levels,
        );
        let layout = tile::Layout::new(&surface)?;
        if layout.total_size != bytes as u64
            || GUARD_BYTES % layout.base_align as usize != 0
            || (levels == 5 && layout.offset(0, 0, 0, 0) != COMPOSITE_TAIL_BYTES as u64)
        {
            return Err("6C76 physical mip allocation differs from the verified layout".into());
        }
    }
    Ok(())
}

fn code(guest: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static CODE: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if guest.len() != SHADER_BYTES || format!("{:x}", Sha256::digest(guest)) != SHA256 {
        return Err("unrecognized 6C76 shader".into());
    }
    CODE.get_or_init(|| {
        let words: Vec<_> = guest.chunks_exact(4).map(|v| words::<1>(v)[0]).collect();
        let native = rdna2::lower(&words)?;
        rdna2::verify(&words, &native)?;
        if (
            native.code.len(),
            native.vgprs,
            native.mads,
            native.branches,
            native.pc_relocs,
            native.image_sample_adjustments,
        ) != (296, 36, 13, 1, 0, 0)
            || !native.islands.is_empty()
        {
            return Err("6C76 native shader shape differs from the verified translation".into());
        }
        Ok(native)
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn mask_upload(desc: TSharp, bytes: &[u8]) -> Result<TextureUpload<'_>, String> {
    TextureUpload::new_bc7_packed(
        desc.0,
        TargetSource {
            guest_base: desc.base_field(),
            width: 128,
            height: 128,
            pixels: PixelSource::GuestTiled(bytes),
        },
    )
}

/// Captures the exact read windows. The caller must supply authoritative
/// bytes for the three distinct predecessor ranges after their fences.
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
        return Err("unsupported 6C76 dispatch registers".into());
    }
    let code = code(shader)?;
    check_layouts()?;
    let user = request.user_data;
    let shared = address([user[0], user[1]]);
    let local = span(address([user[2], user[3]]), 0, LOCAL_BYTES, 8)?;
    let mut local_bytes = [0; LOCAL_BYTES];
    read(ReadKind::Ordinary, local.start, &mut local_bytes)?;
    let descriptors = IMAGE_SLOTS.map(|slot| TSharp(words(&local_bytes[slot..])));
    let coefficients_span = image_view(descriptors[0], 0)?;
    let composite = image_view(descriptors[1], 1)?;
    let mask_span = image_view(descriptors[2], 2)?;
    let output = image_view(descriptors[3], 3)?;

    let bounds_span = span(address(words(&local_bytes[0xa0..])), 0xc0, 8, 8)?;
    let frame_span = span(address(words(&local_bytes[0xa8..])), 8, 0x108, 4)?;
    let projection_desc = span(shared, 0x90, 16, 8)?;
    let mut vsharp = [0; 16];
    read(ReadKind::Ordinary, projection_desc.start, &mut vsharp)?;
    let [lo, high, records, control] = words(&vsharp);
    if [high >> 16, records, control] != [0x800, 1, 0x5204] {
        return Err("unsupported 6C76 projection V#".into());
    }
    let projection_span = span(address([lo, high & 0xffff]), 0x6e0, 0x14, 4)?;
    let immutable = [
        &local,
        &projection_desc,
        &coefficients_span,
        &composite,
        &mask_span,
        &bounds_span,
        &frame_span,
        &projection_span,
    ];
    if !immutable.into_iter().all(|input| disjoint(&output, input)) {
        return Err("6C76 output overlaps an input or descriptor".into());
    }

    let mut bounds = [0; 0xc8];
    let mut frame = [0; 0x110];
    let mut projection = [0; 0x800];
    read(ReadKind::Ordinary, bounds_span.start, &mut bounds[0xc0..])?;
    read(ReadKind::Ordinary, frame_span.start, &mut frame[8..])?;
    read(
        ReadKind::Ordinary,
        projection_span.start,
        &mut projection[0x6e0..0x6f4],
    )?;
    let finite = |v| f32::from_bits(v).is_finite();
    if words::<1>(&frame[8..]) != [128]
        || !words::<2>(&bounds[0xc0..])
            .into_iter()
            .chain(words::<2>(&frame[0xf0..]))
            .chain(words::<4>(&frame[0x100..]))
            .chain(words::<2>(&projection[0x6e0..]))
            .chain(words::<2>(&projection[0x6ec..]))
            .all(finite)
    {
        return Err("unsupported 6C76 frame or lighting scalars".into());
    }

    let mut coefficients = vec![0; INDIRECT_BYTES];
    read(
        ReadKind::IndirectLighting,
        coefficients_span.start,
        &mut coefficients,
    )?;
    let mut composite_bytes = vec![0; COMPOSITE_BYTES];
    let (tail, mip0) = composite_bytes.split_at_mut(COMPOSITE_TAIL_BYTES);
    // The image_sample_lz reads mip0, and the original T# exposes the full
    // five-level allocation. Retain the distinct ordered owners of both spans.
    read(ReadKind::CompositeTail, composite.start, tail)?;
    read(
        ReadKind::CompositeMip0,
        composite.start + COMPOSITE_TAIL_BYTES as u64,
        mip0,
    )?;
    let mut mask = vec![0; MASK_BYTES];
    read(ReadKind::Ordinary, mask_span.start, &mut mask)?;
    mask_upload(descriptors[2], &mask)?;
    Ok(Plan {
        code,
        output,
        descriptors,
        coefficients,
        composite: composite_bytes,
        mask,
        bounds,
        frame,
        projection,
    })
}

struct Guarded<'d> {
    buffer: Buffer<'d>,
    size: usize,
}

impl<'d> Guarded<'d> {
    fn new(device: &'d Device, bytes: &[u8]) -> Result<Self, String> {
        let mut buffer = device.alloc((2 * GUARD_BYTES + bytes.len()) as u64, DOMAIN_GTT)?;
        span(buffer.va, GUARD_BYTES, bytes.len(), GUARD_BYTES as u64)?;
        let mapped = buffer.try_bytes()?;
        mapped.fill(CANARY);
        mapped[GUARD_BYTES..][..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            buffer,
            size: bytes.len(),
        })
    }

    fn va(&self) -> u64 {
        self.buffer.va + GUARD_BYTES as u64
    }

    fn checked(&mut self) -> Result<&[u8], String> {
        let mapped = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.size;
        if mapped[..GUARD_BYTES]
            .iter()
            .chain(&mapped[end..])
            .any(|&b| b != CANARY)
        {
            return Err("6C76 changed a native allocation guard".into());
        }
        Ok(&mapped[GUARD_BYTES..end])
    }
}

fn native_image(desc: TSharp, va: u64) -> [u32; 8] {
    let mut words = desc.retargeted(va, tile::S_256B).0;
    words[2] |= 1 << 31;
    words
}

/// Executes the proven 128×128×7 full write on a private attachment. The
/// caller publishes the returned bytes only after the dispatch fence succeeds.
pub fn execute(device: &Device, plan: &Plan, output_before: &[u8]) -> Result<Vec<u8>, String> {
    if output_before.len() != OUTPUT_BYTES {
        return Err("6C76 output preimage must cover its full physical allocation".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut output = Guarded::new(device, output_before)?;
    let mask = mask_upload(plan.descriptors[2], &plan.mask)?;
    let expected = [
        plan.coefficients.as_slice(),
        plan.composite.as_slice(),
        mask.bytes(),
        plan.bounds.as_slice(),
        plan.frame.as_slice(),
        plan.projection.as_slice(),
    ];
    let mut inputs = expected
        .iter()
        .map(|bytes| Guarded::new(device, bytes))
        .collect::<Result<Vec<_>, _>>()?;
    let mut shared = [0; SHARED_BYTES];
    let [lo, high] = address_words(inputs[5].va());
    put(&mut shared, 0x90, &[lo, high | 0x08000000, 1, 0x5204]);
    let mut local = [0; LOCAL_BYTES];
    put(
        &mut local,
        IMAGE_SLOTS[0],
        &native_image(plan.descriptors[0], inputs[0].va()),
    );
    put(
        &mut local,
        IMAGE_SLOTS[1],
        &native_image(plan.descriptors[1], inputs[1].va()),
    );
    put(
        &mut local,
        IMAGE_SLOTS[2],
        &mask.descriptor_at(inputs[2].va(), mask.bytes().len() as u64)?,
    );
    put(
        &mut local,
        IMAGE_SLOTS[3],
        &native_image(plan.descriptors[3], output.va()),
    );
    put(&mut local, 0xa0, &address_words(inputs[3].va()));
    put(&mut local, 0xa8, &address_words(inputs[4].va()));
    let mut shared_bo = Guarded::new(device, &shared)?;
    let mut local_bo = Guarded::new(device, &local)?;
    let code = device.alloc_initialized(&encoded(&plan.code.code), DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: [address_words(shared_bo.va()), address_words(local_bo.va())].concat(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream.dw.last_mut().ok_or("empty 6C76 dispatch")? = INITIATOR;
    stream.pad();
    let ib = device.alloc_initialized(&encoded(&stream.dw), DOMAIN_GTT)?;
    let references = [
        &ib,
        &code,
        &shared_bo.buffer,
        &local_bo.buffer,
        &output.buffer,
    ]
    .into_iter()
    .chain(inputs.iter().map(|input| &input.buffer))
    .collect::<Vec<_>>();
    let context = device.context()?;
    let completed = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &references,
        Duration::from_secs(3),
    );
    let reset = context.query_reset_flags()?;
    let completed = completed?;
    if reset != 0 || matches!(completed, Wait::TimedOut) {
        return Err(format!(
            "6C76 did not complete cleanly ({completed:?}, reset {reset:#x})"
        ));
    }
    for (native, expected) in inputs.iter_mut().zip(expected) {
        if native.checked()? != expected {
            return Err("6C76 changed an immutable input".into());
        }
    }
    if shared_bo.checked()? != shared || local_bo.checked()? != local {
        return Err("6C76 changed an immutable descriptor root".into());
    }
    let output = output.checked()?;
    if output
        .chunks_exact(2)
        .any(|word| u16::from_le_bytes(word.try_into().unwrap()) & 0x7c00 == 0x7c00)
    {
        return Err("6C76 produced a nonfinite coefficient".into());
    }
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_both_mip_owners_and_accepts_adjacent_output() {
        check_layouts().unwrap();
        let composite = image_view(
            TSharp([
                0x10dc7b08, 0xc2400000, 0x001fc01f, 0x901403ac, 0, 0x00700040, 0, 0,
            ]),
            1,
        )
        .unwrap();
        let output = image_view(
            TSharp([
                0x10dc6d08, 0xc4700000, 0x001fc01f, 0xd0100fac, 6, 0x00700000, 0, 0,
            ]),
            3,
        )
        .unwrap();
        assert_eq!(output.end, composite.start);
        assert!(disjoint(&output, &composite));
        assert_eq!(composite.start + COMPOSITE_TAIL_BYTES as u64, 0x10dc7b5d00);
        assert_eq!(composite.end, 0x10dc7c5d00);
        assert!(
            image_view(
                TSharp([
                    0x10dc7b08, 0xc2400000, 0x001fc01f, 0x901443ac, 0, 0x00700040, 0, 0
                ]),
                1
            )
            .is_err()
        );
    }
}
