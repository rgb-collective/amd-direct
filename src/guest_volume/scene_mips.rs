//! Native replay of the measured 2D RGBA16F scene-mip shaders.

use super::{
    INITIATOR, Output, Request, address, checked_range, dwords, exact_span, native, overlap,
};
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::{gfx, isa::rdna2, tile};
use sha2::{Digest, Sha256};
use std::ops::Range;

const THREADS: [u32; 3] = [8, 8, 1];
const SHA_HORIZONTAL: [u8; 32] = [
    0x2f, 0xed, 0xd1, 0x59, 0x15, 0x39, 0xd3, 0x2c, 0xf7, 0x52, 0x19, 0xe1, 0x9a, 0x25, 0xf0, 0x9c,
    0xbf, 0x09, 0x7e, 0x30, 0x92, 0x51, 0x87, 0xf0, 0x8c, 0x6e, 0x6b, 0x25, 0x5c, 0x27, 0x05, 0x57,
];
const SHA_VERTICAL: [u8; 32] = [
    0x1d, 0xb8, 0xa6, 0xa6, 0xb4, 0xdd, 0x4e, 0xc4, 0xfd, 0x3d, 0x6a, 0x80, 0x5a, 0xfd, 0x18, 0xd6,
    0xfc, 0x4e, 0x9c, 0xaa, 0xd2, 0x69, 0x10, 0x6c, 0xab, 0x59, 0x12, 0x9c, 0xbd, 0xd0, 0xa9, 0xa7,
];
const SHA_REDUCE: [u8; 32] = [
    0x9f, 0x08, 0x54, 0x25, 0x54, 0xad, 0xf6, 0xe6, 0x5b, 0xff, 0x44, 0x24, 0x80, 0x27, 0x24, 0x18,
    0x56, 0xcb, 0xe6, 0xa2, 0xcc, 0xa2, 0x63, 0xdc, 0xc2, 0x6a, 0xf7, 0x9a, 0xb8, 0xb1, 0xa8, 0x53,
];
const SHA_EXPAND: [u8; 32] = [
    0x47, 0x64, 0x74, 0x4f, 0x9f, 0xcd, 0x61, 0x93, 0xeb, 0xe0, 0x5a, 0x6c, 0xcf, 0x46, 0x96, 0x1c,
    0x4c, 0xdb, 0x58, 0xdb, 0x15, 0xe7, 0xf0, 0x8e, 0xc2, 0xaf, 0x28, 0x5d, 0x16, 0xf0, 0x3f, 0x51,
];
const SHARED_SCALAR_POINTER: u64 = 0xb60;
const GUARD_BYTES: usize = 64 * 1024;
const POISON: u8 = 0xa5;
const TEXEL_BYTES: usize = 8;
const LOCAL_ROOT_BYTES: u64 = 0x40;
const REDUCE_ROOT_BYTES: u64 = 0xa0;
const SHARED_STAGE_OFFSET: u64 = 0x100;
const SCALAR_STAGE_OFFSET: u64 = 0x1000;

/// Ranges describe exact accessible bytes. The caller supplies the input mip's ordered generation.
#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub input: Range<u64>,
    /// Ordered by mip number when the shader writes several levels.
    pub outputs: Vec<Range<u64>>,
    pub input_view: MipView,
    pub output_views: Vec<MipView>,
    /// If present, read this qword, then read `scalar_bytes` at its value plus `scalar_offset`.
    pub scalar_pointer: Option<Range<u64>>,
    pub scalar_offset: u64,
    pub scalar_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipView {
    pub srt_offset: u32,
    pub allocation: u64,
    pub level: u32,
    pub side: u32,
    pub format: u32,
}

#[derive(Clone, Copy)]
enum Program {
    Horizontal,
    Vertical,
    Reduce,
    Expand { level: u32 },
}

impl Program {
    fn check(request: &Request, shader: &[u8]) -> Result<Self, String> {
        if request.threads != THREADS || request.initiator != INITIATOR || request.rsrc3 != 0 {
            return Err("scene mip dispatch differs from its 8×8 wave64 launch".into());
        }
        let digest: [u8; 32] = Sha256::digest(shader).into();
        let kind = match (
            shader.len(),
            digest,
            request.rsrc1,
            request.rsrc2,
            request.groups,
        ) {
            (256, SHA_HORIZONTAL, 0x402c_0083, 0x0988, [48, 48, 1]) => Self::Horizontal,
            (256, SHA_VERTICAL, 0x402c_0083, 0x0988, [48, 48, 1]) => Self::Vertical,
            (768, SHA_REDUCE, 0x402c_00c5, 0x0001_0988, [48, 48, 1]) => Self::Reduce,
            (736, SHA_EXPAND, 0x402c_008a, 0x098c, [12, 12, 1])
                if request.user_data[4..6] == [96, 96] =>
            {
                Self::Expand { level: 2 }
            }
            (736, SHA_EXPAND, 0x402c_008a, 0x098c, [24, 24, 1])
                if request.user_data[4..6] == [192, 192] =>
            {
                Self::Expand { level: 1 }
            }
            _ => return Err("unknown scene mip shader, launch, or extent words".into()),
        };
        Ok(kind)
    }

    fn scalar(self) -> (u64, &'static [u32]) {
        match self {
            Self::Horizontal | Self::Vertical => (0x43c, &[0x4000_0000, 0x3aaa_aaab]),
            Self::Reduce => (0x53c, &[0x3b2a_aaab]),
            Self::Expand { .. } => (0, &[]),
        }
    }
}

struct Binding {
    offset: usize,
    allocation: u64,
    physical: Range<u64>,
    level: u32,
    side: u32,
    raw: TSharp,
}

fn dimensions(side: u32) -> u32 {
    (side - 1) >> 2 | ((side - 1) << 14)
}

impl Binding {
    fn check(root: &[u8], offset: usize, side: u32, level: u32, max: u32) -> Result<Self, String> {
        let raw = TSharp(dwords(&root[offset..offset + 32]));
        // Check all control bits. This profile has no metadata, array slices or pipe XOR.
        if raw.0[1] & !0xff != 0xc470_0000
            || raw.0[2..]
                != [
                    dimensions(side),
                    0x9010_0fac | (level << 16) | (level << 12),
                    0,
                    0x0070_0000 | (max << 4),
                    0,
                    0,
                ]
        {
            return Err(format!(
                "scene mip T# at local +{offset:#x} differs from the measured view"
            ));
        }
        let format = tile::format(71).ok_or("RGBA16F format is unavailable")?;
        let surface = raw.surface(format, max + 1, 1)?;
        let layout = tile::Layout::new(&surface)?;
        let mip = &layout.mips[level as usize];
        let side = side >> level;
        if !tile::same_on_every_gfx10(surface.mode)
            || mip.in_tail
            || mip.pitch != side
            || mip.rows_padded != side
            || mip.size != u64::from(side) * u64::from(side) * TEXEL_BYTES as u64
        {
            return Err("scene mip requires a complete disjoint S_256B plane".into());
        }
        let allocation = raw.base_field();
        checked_range(allocation, layout.total_size, u64::from(layout.base_align))?;
        let physical = checked_range(
            allocation + mip.offset,
            mip.size,
            u64::from(layout.base_align),
        )?;
        Ok(Self {
            offset,
            allocation,
            physical,
            level,
            side,
            raw,
        })
    }

    fn view(&self) -> MipView {
        MipView {
            srt_offset: self.offset as u32,
            allocation: self.allocation,
            level: self.level,
            side: self.side,
            format: self.raw.format(),
        }
    }

    fn native_descriptor(&self, address: u64) -> [u32; 8] {
        // Each shader uses a single visible level per T#. Its 2D coordinates address the
        // selected extent directly (for normalized samples, the S# clamps to that extent).
        let mut words = self.raw.retargeted(address, tile::S_256B).0;
        words[2] = dimensions(self.side) | (1 << 31);
        words[3] &= !0x000f_f000; // BASE_LEVEL and LAST_LEVEL become zero.
        words[5] = 0x0040_0000; // Desktop PERF_MOD, with MAX_MIP zero.
        words
    }
}

struct Plan {
    program: Program,
    input: Binding,
    outputs: Vec<Binding>,
    root: Range<u64>,
    views: Views,
}

fn plan(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Plan, String> {
    let program = Program::check(request, shader)?;
    let root = checked_range(
        address(request.user_data[2], request.user_data[3]),
        if matches!(program, Program::Reduce) {
            REDUCE_ROOT_BYTES
        } else {
            LOCAL_ROOT_BYTES
        },
        8,
    )?;
    exact_span(srt, &root)?;
    let view = |offset, side, level, max| Binding::check(srt.bytes, offset, side, level, max);
    let (input, outputs) = match program {
        Program::Horizontal => (view(0, 768, 0, 0)?, vec![view(0x20, 384, 0, 0)?]),
        Program::Vertical => (view(0, 384, 0, 0)?, vec![view(0x20, 384, 0, 4)?]),
        Program::Reduce => (
            view(0, 384, 0, 4)?,
            vec![
                view(0x20, 384, 1, 4)?,
                view(0x80, 384, 2, 4)?,
                view(0x40, 384, 3, 4)?,
                view(0x60, 384, 4, 4)?,
            ],
        ),
        Program::Expand { level } => (
            view(0, 384, level + 1, 4)?,
            vec![view(0x20, 384, level, 4)?],
        ),
    };
    if matches!(program, Program::Reduce | Program::Expand { .. })
        && outputs
            .iter()
            .any(|output| output.allocation != input.allocation)
    {
        return Err("scene mip chain views differ in their guest allocation base".into());
    }
    let (scalar_offset, scalar_words) = program.scalar();
    let scalar_pointer = if scalar_words.is_empty() {
        None
    } else {
        let shared = checked_range(
            address(request.user_data[0], request.user_data[1]),
            SHARED_SCALAR_POINTER + 8,
            8,
        )?;
        Some(shared.start + SHARED_SCALAR_POINTER..shared.end)
    };
    for (index, output) in outputs.iter().enumerate() {
        if overlap(&output.physical, &root)
            || overlap(&output.physical, &input.physical)
            || scalar_pointer
                .as_ref()
                .is_some_and(|range| overlap(&output.physical, range))
            || outputs[..index]
                .iter()
                .any(|other| overlap(&output.physical, &other.physical))
        {
            return Err(
                "scene mip output overlaps an active descriptor, input or other output".into(),
            );
        }
    }
    let views = Views {
        input: input.physical.clone(),
        outputs: outputs
            .iter()
            .map(|output| output.physical.clone())
            .collect(),
        input_view: input.view(),
        output_views: outputs.iter().map(Binding::view).collect(),
        scalar_pointer,
        scalar_offset,
        scalar_bytes: (scalar_words.len() * 4) as u64,
    };
    Ok(Plan {
        program,
        input,
        outputs,
        root,
        views,
    })
}

fn check_scalars(
    plan: &Plan,
    pointer: Option<GuestSpan<'_>>,
    scalar: Option<GuestSpan<'_>>,
) -> Result<(), String> {
    match (&plan.views.scalar_pointer, pointer, scalar) {
        (None, None, None) => Ok(()),
        (Some(pointer_range), Some(pointer), Some(scalar)) => {
            exact_span(pointer, pointer_range)?;
            let base = u64::from_le_bytes(pointer.bytes.try_into().unwrap());
            let record =
                checked_range(base, plan.views.scalar_offset + plan.views.scalar_bytes, 4)?;
            let range = record.start + plan.views.scalar_offset..record.end;
            exact_span(scalar, &range)?;
            if plan
                .views
                .outputs
                .iter()
                .any(|output| overlap(output, &range))
            {
                return Err("scene mip scalar aliases the output plane".into());
            }
            if !scalar
                .bytes
                .chunks_exact(4)
                .zip(plan.program.scalar().1)
                .all(|(bytes, expected)| bytes == expected.to_le_bytes())
            {
                return Err("scene mip filter scalars differ from the measured finite taps".into());
            }
            Ok(())
        }
        _ => Err("scene mip scalar snapshots do not match the shader's reads".into()),
    }
}

/// Resolves the measured resource layout before acquiring ordered backing.
pub fn describe(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Views, String> {
    Ok(plan(request, shader, srt)?.views)
}

/// Validates the exact two-stage scalar binding, if it is read by this program.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    pointer: Option<GuestSpan<'_>>,
    scalar: Option<GuestSpan<'_>>,
) -> Result<Views, String> {
    let plan = plan(request, shader, srt)?;
    check_scalars(&plan, pointer, scalar)?;
    Ok(plan.views)
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<u32> = shader
        .chunks_exact(4)
        .map(|bytes| dwords::<1>(bytes)[0])
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    if lowered.pc_relocs != 0 || lowered.image_sample_adjustments != 0 || lowered.vgprs > 48 {
        return Err("scene mip shader lowered outside its verified native resource limits".into());
    }
    Ok(lowered)
}

struct NativePlane<'d> {
    buffer: Buffer<'d>,
    bytes: usize,
}

impl<'d> NativePlane<'d> {
    fn bind(
        device: &'d Device,
        binding: &Binding,
        root: &mut [u8],
        source: Option<&[u8]>,
    ) -> Result<Self, String> {
        let bytes = (binding.physical.end - binding.physical.start) as usize;
        let mut buffer = device.alloc((2 * GUARD_BYTES + bytes) as u64, DOMAIN_GTT)?;
        checked_range(buffer.va, buffer.size, 256)?;
        let descriptor = binding.native_descriptor(buffer.va + GUARD_BYTES as u64);
        let mapped = buffer.try_bytes()?;
        mapped.fill(POISON);
        if let Some(source) = source {
            mapped[GUARD_BYTES..GUARD_BYTES + bytes].copy_from_slice(source);
        }
        for (slot, word) in root[binding.offset..binding.offset + 32]
            .chunks_exact_mut(4)
            .zip(descriptor)
        {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        Ok(Self { buffer, bytes })
    }

    fn checked_bytes(&mut self) -> Result<&[u8], String> {
        let mapped = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.bytes;
        if mapped[..GUARD_BYTES]
            .iter()
            .chain(&mapped[end..])
            .any(|&byte| byte != POISON)
        {
            return Err("native scene mip shader modified allocation guards".into());
        }
        Ok(&mapped[GUARD_BYTES..end])
    }
}

/// Executes one native dispatch with private resources. All outputs are returned only after the
/// fence, immutable input check, sealing of each output plane and verification of all guards.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    pointer: Option<GuestSpan<'_>>,
    scalar: Option<GuestSpan<'_>>,
    input: GuestSpan<'_>,
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt)?;
    check_scalars(&plan, pointer, scalar)?;
    exact_span(input, &plan.views.input)?;
    let shader = lower(shader)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let mut root = device.alloc(0x2000, DOMAIN_GTT)?;
    let base = root.va;
    checked_range(base, root.size, 8)?;
    let memory = root.try_bytes()?;
    memory.fill(0);
    let local = &mut memory[..(plan.root.end - plan.root.start) as usize];
    // The complete measured local root consists only of these T# records.
    let mut native_input = NativePlane::bind(device, &plan.input, local, Some(input.bytes))?;
    let mut native_outputs = plan
        .outputs
        .iter()
        .map(|binding| NativePlane::bind(device, binding, local, None))
        .collect::<Result<Vec<_>, _>>()?;
    let shared = if let Some(scalar) = scalar {
        let pointer_offset = (SHARED_STAGE_OFFSET + SHARED_SCALAR_POINTER) as usize;
        memory[pointer_offset..pointer_offset + 8]
            .copy_from_slice(&(base + SCALAR_STAGE_OFFSET).to_le_bytes());
        let scalar_offset = (SCALAR_STAGE_OFFSET + plan.views.scalar_offset) as usize;
        memory[scalar_offset..scalar_offset + scalar.bytes.len()].copy_from_slice(scalar.bytes);
        base + SHARED_STAGE_OFFSET
    } else {
        0
    };
    let mut users = vec![
        shared as u32,
        (shared >> 32) as u32,
        base as u32,
        (base >> 32) as u32,
    ];
    if matches!(plan.program, Program::Expand { .. }) {
        users.extend_from_slice(&request.user_data[4..6]);
    }
    let mut references = vec![&root, &native_input.buffer];
    references.extend(native_outputs.iter().map(|plane| &plane.buffer));
    let mut native_request = *request;
    if matches!(plan.program, Program::Reduce) {
        // The guest launches at the mip-0 extent. Every workgroup outside mip 1's
        // 192² extent makes only out-of-view writes: the later mip coordinates are
        // shifted by 1, 2 and 3, respectively. All reductions are workgroup-local.
        // Submit just the region which can produce texels in the checked views.
        let groups = plan.outputs[0].side / THREADS[0];
        native_request.groups = [groups, groups, 1];
    }
    native::submit(device, &native_request, &shader, users, &references)?;

    if native_input.checked_bytes()? != input.bytes {
        return Err("native scene mip shader changed its sampled plane".into());
    }
    native_outputs
        .iter_mut()
        .zip(&plan.views.outputs)
        .map(|(plane, range)| {
            let bytes = plane.checked_bytes()?;
            // Every admitted shader explicitly writes positive-zero alpha, including the
            // sparse-lane reductions. A poison test on alpha establishes full plane coverage.
            if bytes
                .chunks_exact(TEXEL_BYTES)
                .any(|texel| texel[6..] != [0, 0])
            {
                return Err(
                    "native scene mip did not write zero alpha to every output texel".into(),
                );
            }
            Ok(Output {
                guest_va: range.start,
                guest_bytes: bytes.to_vec(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(base: u64, level: u32) -> [u8; 32] {
        let mut raw = [0; 32];
        for (slot, word) in raw.chunks_exact_mut(4).zip([
            (base >> 8) as u32,
            0xc470_0000 | (base >> 40) as u32,
            dimensions(384),
            0x9010_0fac | (level << 16) | (level << 12),
            0,
            0x0070_0040,
            0,
            0,
        ]) {
            slot.copy_from_slice(&word.to_le_bytes());
        }
        raw
    }

    #[test]
    fn all_chain_planes_match_standalone_texture_elements() {
        let base = 0x0010_e079_2000;
        let format = tile::format(71).unwrap();
        let chain = tile::Layout::new(&tile::Surface::new_2d(tile::S_256B, format, 384, 384, 1, 5))
            .unwrap();
        assert_eq!(chain.total_size, 0x17fa00);
        let expected = [
            (0x5fa00, 0x120000),
            (0x17a00, 0x48000),
            (0x5a00, 0x12000),
            (0x1200, 0x4800),
            (0, 0x1200),
        ];
        for (level, (offset, len)) in expected.into_iter().enumerate() {
            let level = level as u32;
            let raw = descriptor(base, level);
            let binding = Binding::check(&raw, 0, 384, level, 4).unwrap();
            assert_eq!(binding.physical, base + offset..base + offset + len);
            let native = TSharp(binding.native_descriptor(0x20_0000_0000));
            assert_eq!(
                (native.base_level(), native.last_level(), native.max_mip()),
                (0, 0, 0)
            );
            assert_eq!([native.width(), native.height()], [384 >> level; 2]);
            let isolated_mip = tile::Layout::new(&native.surface(format, 1, 1).unwrap()).unwrap();
            assert_eq!(isolated_mip.total_size, len);
            for y in 0..binding.side {
                for x in 0..binding.side {
                    assert_eq!(
                        chain.offset(level, x, y, 0),
                        offset + isolated_mip.offset(0, x, y, 0)
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_changed_control_and_null_address() {
        let mut raw = descriptor(0x0010_e079_2000, 2);
        assert!(Binding::check(&raw, 0, 384, 1, 4).is_err());
        assert!(Binding::check(&raw, 0, 384, 2, 0).is_err());
        raw[24] = 1;
        assert!(Binding::check(&raw, 0, 384, 2, 4).is_err());
        assert!(Binding::check(&descriptor(0x0010_e079_2000, 2), 0, 768, 2, 4).is_err());
        assert!(Binding::check(&descriptor(0, 2), 0, 384, 2, 4).is_err());
    }
}
