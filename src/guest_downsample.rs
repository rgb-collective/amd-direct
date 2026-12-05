//! Native replay of the captured RGBA8_UNORM downsample passes.
//!
//! The caller supplies the ordered, resolved source mip and owns publication to
//! the guest R_X allocation. Each native mip lives in a separate uncompressed
//! standard-swizzle image. The original shader produces all output texels.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub mod rgba16f;

pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC2: u32 = 0x984;
pub const RSRC3: u32 = 0;
pub const CONSTANTS_BYTES: usize = 16;

const FOUR_BYTES: usize = 192 * 4;
const FOUR_SHA256: [u8; 32] = [
    0xb7, 0x96, 0x7c, 0xda, 0x46, 0x8e, 0x6d, 0xd9, 0x1c, 0xc3, 0x72, 0x1a, 0xfc, 0xb3, 0x02, 0x7e,
    0x7a, 0x74, 0x45, 0xae, 0x4c, 0x75, 0xb9, 0xfc, 0x25, 0x8f, 0x10, 0x35, 0xac, 0xb7, 0xfe, 0x90,
];
const THREE_BYTES: usize = 140 * 4;
const THREE_SHA256: [u8; 32] = [
    0x01, 0x23, 0x62, 0xe2, 0x10, 0xf2, 0x2e, 0x4b, 0x3a, 0xc2, 0x06, 0xc5, 0xbd, 0x86, 0x37, 0x9a,
    0x97, 0xc3, 0x26, 0xc2, 0xce, 0xcb, 0xa8, 0x0e, 0x12, 0x46, 0xb2, 0xfd, 0x8e, 0x91, 0xd4, 0x9a,
];
const TWO_BYTES: usize = 80 * 4;
const TWO_SHA256: [u8; 32] = [
    0x57, 0x49, 0xfd, 0x0c, 0xec, 0xa3, 0xbd, 0xb9, 0xb0, 0x2c, 0x7a, 0x4d, 0x6c, 0xf3, 0x7f, 0xd3,
    0xa4, 0xd6, 0xed, 0x57, 0xe1, 0x41, 0x50, 0x12, 0x02, 0xe6, 0x1b, 0xed, 0x66, 0xac, 0xd0, 0xac,
];
const RGBA8_UNORM: u32 = 56;
const SIDE: u32 = 2048;
const MIPS: u32 = 12;
const RGBA_BYTES: usize = 4;
const COLOR_BYTES: u64 = 0x156_0000;
const DCC_BYTES: u64 = 0x1_8000;
const DCC_MIP_RANGES: [(u64, u64); 6] = [
    (0x8000, 0x10000),
    (0x4000, 0x4000),
    (0x3000, 0x1000),
    (0x2000, 0x1000),
    (0x1000, 0x1000),
    (0, 0x1000),
];
const TSHARP_BYTES: usize = 8 * size_of::<u32>();
const GUARD_BYTES: usize = 64 * 1024;
const GUARD_WORD: u32 = 0x7983_b51a;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// Guest SRT byte address, low dword first.
    pub user_data: [u32; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MipView {
    pub level: u32,
    pub side: u32,
    /// Physical storage. Mips 5–11 share this range and use disjoint texel offsets.
    pub data: Range<u64>,
    pub metadata: Option<Range<u64>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    pub color_allocation: Range<u64>,
    pub metadata_allocation: Range<u64>,
    pub source: MipView,
    /// Ascending mip levels.
    pub outputs: Vec<MipView>,
}

pub struct MipOutput {
    pub view: MipView,
    pub rgba8: Vec<u8>,
}

#[derive(Clone, Copy)]
enum Program {
    Four,
    Three,
    Two,
}

impl Program {
    fn check(shader: &[u8]) -> Result<Self, String> {
        let (program, digest) = match shader.len() {
            FOUR_BYTES => (Self::Four, FOUR_SHA256),
            THREE_BYTES => (Self::Three, THREE_SHA256),
            TWO_BYTES => (Self::Two, TWO_SHA256),
            _ => return Err("unsupported downsample shader size".into()),
        };
        if Sha256::digest(shader).as_slice() != digest {
            return Err("downsample shader differs from the audited capture".into());
        }
        Ok(program)
    }

    fn outputs(self) -> u32 {
        match self {
            Self::Four => 4,
            Self::Three => 3,
            Self::Two => 2,
        }
    }

    fn resources(self) -> (u32, u32, usize) {
        match self {
            Self::Four => (0x402c_01c5, 22, 3),
            Self::Three => (0x402c_0184, 20, 3),
            Self::Two => (0x402c_0142, 12, 0),
        }
    }
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address.checked_add(bytes).filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!("invalid downsample range {address:#x}+{bytes:#x}")),
    }
}

fn overlaps(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..(index + 1) * 4].try_into().unwrap())
}

fn address(words: [u32; 2]) -> u64 {
    u64::from(words[0]) | u64::from(words[1]) << 32
}

fn descriptor(srt: &[u8], slot: usize) -> TSharp {
    let start = slot * TSHARP_BYTES;
    TSharp(std::array::from_fn(|i| word(&srt[start..], i)))
}

fn checked_view(
    view: TSharp,
    expected_mip: u32,
    output: bool,
    color: u64,
    metadata: u64,
) -> Result<(), String> {
    let words = view.0;
    let metadata_base = u64::from(words[7]) << 16 | u64::from(words[6] >> 24) << 8;
    if view.base_field() != color
        || words[1] & !0xff != 0xc380_0000
        || words[2] != 0x01ff_c1ff
        || words[3] != (0x91b0_0fac | expected_mip << 16 | expected_mip << 12)
        || words[4..6] != [0, 0x0070_00b0]
        || words[6] & 0xff_ffff != (0x006b_0000 | u32::from(output) << 20)
        || metadata_base != metadata
    {
        return Err(format!(
            "downsample mip {expected_mip} has an unexpected RGBA8/DCC view"
        ));
    }
    Ok(())
}

fn plan(
    request: &Request,
    program: Program,
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Views, String> {
    let (rsrc1, _, _) = program.resources();
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [rsrc1, RSRC2, RSRC3]
    {
        return Err("unsupported downsample compute registers".into());
    }
    let descriptor_bytes = (program.outputs() as usize + 1) * TSHARP_BYTES;
    let srt_bytes = descriptor_bytes + 8;
    if srt.access != Access::ReadOnly
        || srt.guest_va != address(request.user_data)
        || srt.bytes.len() != srt_bytes
        || constants.access != Access::ReadOnly
        || constants.bytes.len() != CONSTANTS_BYTES
        || constants.guest_va
            != address([
                word(srt.bytes, descriptor_bytes / 4),
                word(srt.bytes, descriptor_bytes / 4 + 1),
            ])
    {
        return Err("downsample requires the exact read-only SRT and constants".into());
    }
    let root = range(srt.guest_va, srt_bytes as u64, 8)?;
    let constants_range = range(constants.guest_va, CONSTANTS_BYTES as u64, 16)?;
    let source = descriptor(srt.bytes, 0);
    let mip = source.base_level();
    if !matches!(
        (program, mip),
        (Program::Four, 0 | 1 | 3 | 7) | (Program::Three, 4) | (Program::Two, 5)
    ) {
        return Err("downsample source mip is outside the captured chain".into());
    }
    let source_side = SIDE >> mip;
    let first_side = source_side / 2;
    let groups = first_side / THREADS[0];
    let scale = (1.0 / first_side as f32).to_bits();
    let expected_constants = [scale, scale, (mip as f32).to_bits(), 0];
    let actual_constants: [u32; 4] = std::array::from_fn(|i| word(constants.bytes, i));
    if request.groups != [groups, groups, 1] || actual_constants != expected_constants {
        return Err("downsample launch or sample coordinates do not cover the output mips".into());
    }

    let color = range(source.base_field(), COLOR_BYTES, GUARD_BYTES as u64)?;
    let metadata_base = u64::from(source.0[7]) << 16 | u64::from(source.0[6] >> 24) << 8;
    let metadata = range(metadata_base, DCC_BYTES, 4096)?;
    let allocations = [&root, &constants_range, &color, &metadata];
    for (i, lhs) in allocations.iter().enumerate() {
        if allocations[i + 1..].iter().any(|rhs| overlaps(lhs, rhs)) {
            return Err("downsample SRT, constants, color or DCC allocations overlap".into());
        }
    }
    checked_view(source, mip, false, color.start, metadata.start)?;
    for slot in 1..=program.outputs() {
        let output_mip = mip + program.outputs() - slot + 1;
        checked_view(
            descriptor(srt.bytes, slot as usize),
            output_mip,
            true,
            color.start,
            metadata.start,
        )?;
    }

    let format = tile::format(RGBA8_UNORM).ok_or("missing RGBA8_UNORM tile format")?;
    let layout = tile::Layout::new(&source.surface(format, MIPS, 1)?)?;
    if layout.total_size != COLOR_BYTES || layout.first_tail_level != 5 {
        return Err("downsample physical layout differs from the captured chain".into());
    }
    let mip_view = |level: u32| {
        let mip = &layout.mips[level as usize];
        let start = color.start + mip.offset;
        MipView {
            level,
            side: mip.width,
            data: start..start + mip.size,
            metadata: DCC_MIP_RANGES
                .get(level as usize)
                .map(|&(offset, bytes)| metadata.start + offset..metadata.start + offset + bytes),
        }
    };
    let source = mip_view(mip);
    let outputs = (mip + 1..=mip + program.outputs()).map(mip_view).collect();
    Ok(Views {
        color_allocation: color,
        metadata_allocation: metadata,
        source,
        outputs,
    })
}

/// Validates exact launch, descriptor ordering, and constants. Returns physical
/// mip data/metadata ranges while retaining the mip identity of shared tails.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Views, String> {
    plan(request, Program::check(shader)?, srt, constants)
}

struct NativeImage<'d> {
    buffer: Buffer<'d>,
    layout: tile::Layout,
    desc: [u32; 8],
}

fn pixels(layout: &tile::Layout) -> impl Iterator<Item = usize> + '_ {
    let side = layout.surface.width;
    (0..side).flat_map(move |y| {
        (0..side).map(move |x| (GUARD_BYTES + layout.offset(0, x, y, 0) as usize) / 4)
    })
}

impl<'d> NativeImage<'d> {
    fn new(device: &'d Device, side: u32) -> Result<Self, String> {
        let format = tile::format(RGBA8_UNORM).ok_or("missing RGBA8_UNORM tile format")?;
        let layout = tile::Layout::new(&tile::Surface::new_2d(
            tile::S_64KB,
            format,
            side,
            side,
            1,
            1,
        ))?;
        let size = layout.total_size + 2 * GUARD_BYTES as u64;
        let mut buffer = device.alloc(size, DOMAIN_GTT)?;
        range(buffer.va, size, GUARD_BYTES as u64)?;
        let base = buffer.va + GUARD_BYTES as u64;
        let last = side - 1;
        let desc = [
            (base >> 8) as u32,
            (base >> 40) as u32 | RGBA8_UNORM << 20 | (last & 3) << 30,
            1 << 31 | last << 14 | last >> 2,
            9 << 28 | tile::S_64KB << 20 | 0xfac,
            0,
            4 << 20,
            0,
            0,
        ];
        buffer.try_dwords()?.fill(GUARD_WORD);
        Ok(Self {
            buffer,
            layout,
            desc,
        })
    }

    fn stage(&mut self, rgba: impl Iterator<Item = [u8; 4]>) -> Result<(), String> {
        let memory = self.buffer.try_dwords()?;
        for (at, pixel) in pixels(&self.layout).zip(rgba) {
            memory[at] = u32::from_le_bytes(pixel);
        }
        Ok(())
    }

    fn verify(
        &mut self,
        mut accept: impl FnMut(usize, [u8; 4]) -> bool,
    ) -> Result<Vec<u8>, String> {
        let memory = self.buffer.try_dwords()?;
        let mut expected = vec![GUARD_WORD; memory.len()];
        let side = self.layout.surface.width as usize;
        let mut rgba8 = Vec::with_capacity(side * side * RGBA_BYTES);
        for (index, at) in pixels(&self.layout).enumerate() {
            let value = memory[at].to_le_bytes();
            if !accept(index, value) {
                return Err(format!(
                    "native downsample yielded an unexpected pixel {index} at side {side}"
                ));
            }
            expected[at] = memory[at];
            rgba8.extend(value);
        }
        if memory != expected {
            return Err("native downsample modified image padding or a guard".into());
        }
        Ok(rgba8)
    }
}

fn box_sums(rgba: &[u8], source: usize, side: usize) -> Vec<[u32; 4]> {
    let factor = source / side;
    let mut sums = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let mut sum = [0u32; 4];
            for row in y * factor..(y + 1) * factor {
                let start = (row * source + x * factor) * RGBA_BYTES;
                for pixel in rgba[start..start + factor * RGBA_BYTES].chunks_exact(RGBA_BYTES) {
                    for channel in 0..RGBA_BYTES {
                        sum[channel] += u32::from(pixel[channel]);
                    }
                }
            }
            sums.push(sum);
        }
    }
    sums
}

fn lower(shader: &[u8], program: Program) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    let (_, vgprs, mads) = program.resources();
    if lowered.mads != mads || lowered.vgprs != vgprs {
        return Err("unexpected downsample shader lowering".into());
    }
    Ok(lowered)
}

/// Executes one measured stage. The source span is tight RGBA8 tagged with
/// `Views::source.data.start` and resolved at this stage of the guest queue.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
    source: GuestSpan<'_>,
) -> Result<Vec<MipOutput>, String> {
    let program = Program::check(shader)?;
    let views = plan(request, program, srt, constants)?;
    let source_side = views.source.side as usize;
    if source.access != Access::ReadOnly
        || source.guest_va != views.source.data.start
        || source.bytes.len() != source_side * source_side * RGBA_BYTES
    {
        return Err("downsample requires the complete ordered source mip".into());
    }
    let lowered = lower(shader, program)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut input = NativeImage::new(device, views.source.side)?;
    input.stage(
        source
            .bytes
            .chunks_exact(4)
            .map(|pixel| pixel.try_into().unwrap()),
    )?;
    let mut outputs = Vec::with_capacity(views.outputs.len());
    for view in &views.outputs {
        let side = view.side as usize;
        let samples = ((source_side / side) * (source_side / side)) as u32;
        let sums = box_sums(source.bytes, source_side, side);
        let mut image = NativeImage::new(device, view.side)?;
        image.stage(
            sums.iter()
                .map(|sum| sum.map(|value| ((value / samples) as u8).wrapping_add(128))),
        )?;
        outputs.push((image, sums, samples));
    }

    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    let mut native_constants = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, 4096, 8)?;
    range(native_constants.va, 4096, 16)?;
    let scale = word(constants.bytes, 0);
    native_constants.try_dwords()?[..4].copy_from_slice(&[scale, scale, 0, 0]);
    let root_words = root.try_dwords()?;
    root_words[..8].copy_from_slice(&input.desc);
    for (index, (image, _, _)) in outputs.iter().rev().enumerate() {
        root_words[(index + 1) * 8..(index + 2) * 8].copy_from_slice(&image.desc);
    }
    let pointer = (outputs.len() + 1) * 8;
    root_words[pointer..pointer + 2].copy_from_slice(&[
        native_constants.va as u32,
        (native_constants.va >> 32) as u32,
    ]);
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut bos = vec![&ib, &code, &root, &native_constants, &input.buffer];
    bos.extend(outputs.iter().map(|(image, _, _)| &image.buffer));
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bos, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native downsample did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }

    input.verify(|index, pixel| pixel == source.bytes[index * 4..(index + 1) * 4])?;
    let mut result = Vec::with_capacity(outputs.len());
    for (view, (mut image, sums, samples)) in views.outputs.into_iter().zip(outputs) {
        let rgba8 = image.verify(|index, pixel| {
            // The inline linear sampler averages each 2×2 source footprint;
            // DPP and permlane reductions then average larger footprints.
            // Accept either adjacent quantization of the ideal UNORM average.
            pixel.iter().zip(sums[index]).all(|(&actual, sum)| {
                (sum / samples..=sum.div_ceil(samples)).contains(&u32::from(actual))
            })
        })?;
        result.push(MipOutput { view, rgba8 });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0xfbd0_3600_00;
    const META: u64 = 0xfbd1_8c00_00;
    const ROOT: u64 = 0x104b_f5f4_08;

    fn fixture(program: Program, mip: u32) -> (Request, Vec<u8>, [u8; CONSTANTS_BYTES]) {
        let side = SIDE >> (mip + 1);
        let groups = side / THREADS[0];
        let request = Request {
            groups: [groups, groups, 1],
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: program.resources().0,
            rsrc2: RSRC2,
            rsrc3: RSRC3,
            user_data: [ROOT as u32, (ROOT >> 32) as u32],
        };
        let descriptor = |level: u32, output: bool| -> [u32; 8] {
            [
                (BASE >> 8) as u32,
                0xc380_0000,
                0x01ff_c1ff,
                0x91b0_0fac | level << 12 | level << 16,
                0,
                0x0070_00b0,
                0x006b_0000 | u32::from(output) << 20,
                (META >> 16) as u32,
            ]
        };
        let mut words = descriptor(mip, false).to_vec();
        for level in (mip + 1..=mip + program.outputs()).rev() {
            words.extend(descriptor(level, true));
        }
        let constants_va = ROOT + (words.len() * 4 + 8) as u64;
        words.extend([constants_va as u32, (constants_va >> 32) as u32]);
        let scale = (1.0 / side as f32).to_bits();
        let mut constants = [0; CONSTANTS_BYTES];
        for (dst, input) in
            constants
                .chunks_exact_mut(4)
                .zip([scale, scale, (mip as f32).to_bits(), 0])
        {
            dst.copy_from_slice(&input.to_le_bytes());
        }
        (
            request,
            words.into_iter().flat_map(u32::to_le_bytes).collect(),
            constants,
        )
    }

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn check_fixture(
        request: &Request,
        program: Program,
        srt: &[u8],
        constants: &[u8],
    ) -> Result<Views, String> {
        let start = address(request.user_data);
        plan(
            request,
            program,
            span(start, srt),
            span(start + srt.len() as u64, constants),
        )
    }

    #[test]
    fn distinguishes_disjoint_mips_and_aliases_for_the_shared_tail() {
        let mut physical = Vec::new();
        for (program, mip) in [(Program::Four, 0), (Program::Three, 4), (Program::Four, 7)] {
            let (request, srt, constants) = fixture(program, mip);
            let views = check_fixture(&request, program, &srt, &constants).unwrap();
            assert_eq!(views.source.level, mip);
            assert_eq!(views.color_allocation, BASE..META);
            assert_eq!(views.metadata_allocation, META..META + 0x18000);
            if let Some(prev) = physical.last() {
                assert_eq!(prev, &views.source);
            } else {
                physical.push(views.source);
            }
            physical.extend(views.outputs);
        }
        for (view, (offset, bytes)) in physical[..5].iter().zip([
            (0x56_0000, 0x100_0000),
            (0x16_0000, 0x40_0000),
            (0x6_0000, 0x10_0000),
            (0x2_0000, 0x4_0000),
            (0x1_0000, 0x1_0000),
        ]) {
            assert_eq!(view.data, BASE + offset..BASE + offset + bytes);
            assert!(view.metadata.is_some());
        }
        for (level, view) in physical[5..].iter().enumerate() {
            assert_eq!(view.level, level as u32 + 5);
            assert_eq!(view.data, BASE..BASE + 0x10000);
            assert_eq!(view.metadata, (level == 0).then_some(META..META + 0x1000));
        }
    }

    #[test]
    fn mip_one_chain_covers_every_remaining_level() {
        let mut previous = 1;
        let mut previous_view = None;
        for (program, mip) in [(Program::Four, 1), (Program::Two, 5), (Program::Four, 7)] {
            let (request, srt, constants) = fixture(program, mip);
            let views = check_fixture(&request, program, &srt, &constants).unwrap();
            assert_eq!(views.source.level, previous);
            if let Some(expected) = &previous_view {
                assert_eq!(&views.source, expected);
            }
            for output in views.outputs {
                previous += 1;
                assert_eq!(output.level, previous);
                assert_eq!(output.side, SIDE >> previous);
                previous_view = Some(output);
            }
        }
        assert_eq!(previous, 11);

        let (request, mut srt, constants) = fixture(Program::Two, 5);
        assert_eq!(request.groups, [4, 4, 1]);
        assert_eq!(srt.len(), 104);
        assert_eq!(
            std::array::from_fn::<_, 4, _>(|index| word(&constants, index)),
            [0x3d00_0000, 0x3d00_0000, 0x40a0_0000, 0],
        );
        for offset in [0, 32, 64] {
            srt[offset + 13] ^= 0x10;
            assert!(check_fixture(&request, Program::Two, &srt, &constants).is_err());
            srt[offset + 13] ^= 0x10;
        }
        for mip in [4, 6] {
            let (request, srt, constants) = fixture(Program::Two, mip);
            assert!(check_fixture(&request, Program::Two, &srt, &constants).is_err());
        }
    }

    #[test]
    fn rejects_changed_mip_targets_coordinates_and_constants_bindings() {
        let (request, mut srt, mut constants) = fixture(Program::Four, 0);
        let mut wrong_size = request;
        wrong_size.groups[0] -= 1;
        assert!(check_fixture(&wrong_size, Program::Four, &srt, &constants).is_err());
        constants[0] ^= 1;
        assert!(check_fixture(&request, Program::Four, &srt, &constants).is_err());
        constants[0] ^= 1;
        for at in [3 * 4 + 1, 32 + 3 * 4 + 1, 32 + 6 * 4 + 2, 160] {
            srt[at] ^= 0x10;
            assert!(check_fixture(&request, Program::Four, &srt, &constants).is_err());
            srt[at] ^= 0x10;
        }
        assert!(check_fixture(&request, Program::Four, &srt, &constants).is_ok());
    }

    #[test]
    fn reference_uses_full_unquantized_source_footprints() {
        let source: Vec<_> = (0u8..16).flat_map(|i| [i, 20, 255 - i, 15 - i]).collect();
        let half = box_sums(&source, 4, 2);
        assert_eq!(
            half,
            [
                [10, 80, 1010, 50],
                [18, 80, 1002, 42],
                [42, 80, 978, 18],
                [50, 80, 970, 10],
            ]
        );
        assert_eq!(box_sums(&source, 4, 1), [[120, 320, 3960, 120]]);
    }

    fn shader_file(program: Program) -> &'static str {
        match program {
            Program::Four => "CS_fd9d1fd6aebd2d24.bin",
            Program::Three => "CS_5a17c866fda5cdd2.bin",
            Program::Two => "CS_a47953c871233a95.bin",
        }
    }

    fn capture_folder(
        root: &std::path::Path,
        suffix: &str,
        program: Program,
    ) -> std::path::PathBuf {
        root.read_dir()
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .ends_with(suffix)
                    && path.join(shader_file(program)).is_file()
            })
            .unwrap()
    }

    fn measured_hex(manifest: &str, prefix: &str) -> u64 {
        let line = manifest
            .lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap();
        u64::from_str_radix(
            line.split_whitespace()
                .next()
                .unwrap()
                .trim_start_matches("0x"),
            16,
        )
        .unwrap()
    }

    fn captured_request(manifest: &str) -> Request {
        let hex = |prefix| measured_hex(manifest, prefix);
        let mut launch = manifest
            .lines()
            .next()
            .unwrap()
            .split_once(" groups ")
            .unwrap()
            .1
            .split_whitespace();
        Request {
            groups: std::array::from_fn(|_| launch.next().unwrap().parse().unwrap()),
            threads: ["X", "Y", "Z"]
                .map(|axis| measured_hex(manifest, &format!("COMPUTE_NUM_THREAD_{axis} ")) as u32),
            initiator: u32::from_str_radix(launch.nth(1).unwrap().trim_start_matches("0x"), 16)
                .unwrap(),
            rsrc1: hex("COMPUTE_PGM_RSRC1 ") as u32,
            rsrc2: hex("COMPUTE_PGM_RSRC2 ") as u32,
            rsrc3: hex("COMPUTE_PGM_RSRC3 ") as u32,
            user_data: [
                hex("COMPUTE_USER_DATA_0 ") as u32,
                hex("COMPUTE_USER_DATA_1 ") as u32,
            ],
        }
    }

    fn check_capture(root: &std::path::Path, suffix: &str, program: Program) -> Views {
        let folder = capture_folder(root, suffix, program);
        let shader = std::fs::read(folder.join(shader_file(program))).unwrap();
        let srt = std::fs::read(folder.join("cs-srt.bin")).unwrap();
        let constant_file = "cs-constant-0000-0010.bin";
        let constants = std::fs::read(folder.join(constant_file)).unwrap();
        let manifest = std::fs::read_to_string(folder.join("manifest.txt")).unwrap();
        let request = captured_request(&manifest);
        let srt_va = measured_hex(&manifest, "cs-srt.bin VA ");
        let constants_va = measured_hex(&manifest, &format!("{constant_file} VA "));
        let views = validate(
            &request,
            &shader,
            span(srt_va, &srt),
            span(constants_va, &constants),
        )
        .unwrap();
        lower(&shader, program).unwrap();
        views
    }

    #[test]
    #[ignore = "requires the private measured downsample shader, SRT and scalar captures"]
    fn measured_dispatches_validate_and_lower() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_DOWNSAMPLE_CAPTURE").unwrap());
        for (suffix, program, mip) in [
            ("-05d7", Program::Four, 0),
            ("-0603", Program::Three, 4),
            ("-062f", Program::Four, 7),
        ] {
            assert_eq!(check_capture(&root, suffix, program).source.level, mip);
        }
    }

    #[test]
    #[ignore = "requires the private 256-square downsample captures"]
    fn measured_mip_three_dispatch_and_its_tail_consumer_validate_and_lower() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_SMALL_DOWNSAMPLE_CAPTURE").unwrap(),
        );
        let first = check_capture(&root, "-0343", Program::Four);
        let second = check_capture(&root, "-036a", Program::Four);
        assert_eq!(first.source.level, 3);
        assert_eq!(first.source.side, 256);
        assert_eq!(first.source.data, 0xfb_d6b9_0000..0xfb_d6bd_0000);
        assert_eq!(first.source.metadata, Some(0xfb_d80d_2000..0xfb_d80d_3000));
        assert_eq!(first.outputs.last(), Some(&second.source));

        let outputs: Vec<_> = first.outputs.into_iter().chain(second.outputs).collect();
        assert!(outputs.iter().map(|mip| mip.level).eq(4..12));
        let tail = 0xfb_d6b7_0000..0xfb_d6b8_0000;
        assert!(outputs[1..].iter().all(|mip| mip.data == tail));
        assert_eq!(outputs[1].metadata, Some(0xfb_d80d_0000..0xfb_d80d_1000));
        assert!(outputs[2..].iter().all(|mip| mip.metadata.is_none()));
    }

    #[test]
    #[ignore = "requires the private mip-one chain shader and resource captures"]
    fn captured_mip_one_and_two_output_launches_validate_and_lower() {
        let root = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_MIP_ONE_DOWNSAMPLE_CAPTURE").unwrap(),
        );
        let first = check_capture(&root, "-2319", Program::Four);
        let last = check_capture(&root, "-2371", Program::Four);
        assert_eq!(first.source.level, 1);
        assert_eq!(first.source.side, 1024);
        assert_eq!(first.source.data, BASE + 0x16_0000..BASE + 0x56_0000);
        assert_eq!(first.outputs.last().unwrap().level, 5);
        assert_eq!(last.source.level, 7);

        let folder = capture_folder(&root, "-2345", Program::Two);
        let program = Program::Two;
        let shader = std::fs::read(folder.join(shader_file(program))).unwrap();
        let manifest = std::fs::read_to_string(folder.join("manifest.txt")).unwrap();
        let request = captured_request(&manifest);
        // This capture retained the actual shader and launch. The SRT and
        // constants here are authored from the two measured adjacent views.
        let (_, mut srt, constants) = fixture(program, 5);
        let srt_va = address(request.user_data);
        let constants_va = srt_va + srt.len() as u64;
        let pointer = srt.len() - size_of::<u64>();
        srt[pointer..].copy_from_slice(&constants_va.to_le_bytes());
        let middle = validate(
            &request,
            &shader,
            span(srt_va, &srt),
            span(constants_va, &constants),
        )
        .unwrap();
        lower(&shader, program).unwrap();
        assert_eq!(middle.outputs[0].level, 6);
        assert_eq!(first.outputs.last(), Some(&middle.source));
        assert_eq!(middle.outputs.last(), Some(&last.source));
    }
}
