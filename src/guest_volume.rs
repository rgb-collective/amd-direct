//! Native staging for the captured world-initialization volume shaders on GFX1036.
//!
//! The two copy profiles and simple seed profiles write complete, thickness-aligned
//! single-mip S_4KB volumes. Guest resource addresses are validated before rebinding
//! to fenced private native linear images.

use crate::amdgpu::Device;
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::tile::{self, Layout};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub mod boundary;
pub mod cluster;
mod complex;
mod correction;
mod filter;
pub mod index;
mod native;
mod propagation;
pub mod recombine;
pub mod record;
pub mod reduction;
mod relaxation;
pub mod resonance_upload;
pub mod scene;
pub mod scene_mips;
pub mod scene_records;
pub mod shape_force;
pub mod terrain;

pub use complex::{execute_complex, validate_complex};
pub use correction::{
    CORRECTION_DWORDS, CORRECTION_RSRC, CORRECTION_SRT_BYTES, execute_correction,
    validate_correction,
};
pub use filter::{
    FILTER_DWORDS, FILTER_MIXED_DWORDS, FILTER_OUTPUT_BYTES, FILTER_RSRC, FILTER_SRT_BYTES,
    FilterViews, execute_filter, validate_filter,
};
pub use propagation::{
    PROPAGATION_DWORDS, PROPAGATION_MIXED_DWORDS, PROPAGATION_RSRC, PROPAGATION_SRT_BYTES,
    PropagationViews, execute_propagation, validate_propagation,
};
pub use relaxation::{
    RELAXATION_DWORDS, RELAXATION_RSRC, RELAXATION_SRT_BYTES, execute_relaxation,
    validate_relaxation,
};

pub const SEED_DWORDS: usize = 368;
pub const COPY_DWORDS: usize = 36;
pub const SEED_SRT_BYTES: usize = 0xb0;
pub const COPY_SRT_BYTES: usize = 0x80;
pub const THREADS: [u32; 3] = [4; 3];
pub const INITIATOR: u32 = 0x41;
pub const SEED_RSRC: [u32; 3] = [0x402c_0205, 0x1390, 0];
pub const COPY_RSRC: [u32; 3] = [0x402c_00c2, 0x1388, 0];

const SEED_SHA256: [u8; 32] = [
    0xbf, 0x1d, 0x01, 0x32, 0xf9, 0x43, 0x95, 0x45, 0x22, 0x44, 0xdf, 0x6a, 0xbf, 0x79, 0x57, 0x20,
    0xa5, 0x65, 0x90, 0x51, 0x4e, 0xde, 0xe1, 0x87, 0x8c, 0xfd, 0x8e, 0xa7, 0x94, 0x6c, 0xca, 0xf7,
];
const COPY_SHA256: [u8; 32] = [
    0xbd, 0xd8, 0x16, 0x6f, 0x4f, 0x84, 0x53, 0x12, 0x30, 0x3d, 0x9e, 0x27, 0x51, 0xd9, 0x33, 0x73,
    0xec, 0x57, 0x94, 0xb9, 0x27, 0x4b, 0x2f, 0xaa, 0x69, 0xb6, 0xff, 0xd4, 0xd2, 0x25, 0xff, 0x1c,
];
const SEED_BINDINGS: [(usize, u32); 5] =
    [(0x10, 71), (0x30, 13), (0x50, 71), (0x70, 71), (0x90, 20)];
const SEED_SCALAR_OFFSET: usize = 0x38;
const SEED_SCALAR_WORDS: usize = 0x3c;
const ADDRESS_HI: u32 = 0xffff;
const VA_LIMIT: u64 = 1 << 48;

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Exact workgroup dimensions. The caller verifies zero effective dispatch starts.
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 8],
}

#[derive(Clone, Debug)]
pub struct ImageView {
    pub srt_offset: usize,
    pub guest_range: Range<u64>,
    pub extent: [u32; 3],
    pub format: u32,
    raw: TSharp,
    guest: Layout,
    linear: Layout,
}

#[derive(Debug)]
pub struct Views {
    /// Reachable range of the local seed V#. Simple seeds read one dword at +0x38.
    pub scalar: Option<Range<u64>>,
    pub inputs: Vec<ImageView>,
    pub outputs: Vec<ImageView>,
}

pub struct Output {
    pub guest_va: u64,
    pub guest_bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Program {
    Seed { flags: u32 },
    Copy,
}

struct Plan {
    program: Program,
    views: Views,
}

fn checked_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(bytes)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("volume range exceeds the 48-bit GPU address space")?;
    if address == 0 || bytes == 0 || !address.is_multiple_of(alignment) {
        return Err("volume range has an invalid address, size, or alignment".into());
    }
    Ok(address..end)
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn dwords<const N: usize>(data: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn exact_span(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err(format!(
            "volume needs exact ordered read-only backing for {:#x}..{:#x}",
            range.start, range.end
        ));
    }
    Ok(())
}

impl ImageView {
    fn from_srt(srt: &[u8], offset: usize, depth: u32, number: u32) -> Result<Self, String> {
        let raw = TSharp(dwords(&srt[offset..offset + 32]));
        let [
            lo,
            hi,
            width_height,
            controls,
            depth_field,
            mip,
            extra,
            metadata,
        ] = raw.0;
        let selectors = if number == 71 { 0xfac } else { 0x204 };
        if [
            hi & !0xff,
            width_height,
            controls,
            depth_field,
            mip,
            extra,
            metadata,
        ] != [
            0xc000_0000 | number << 20,
            0x000f_c00f,
            0xa050_0000 | selectors,
            depth - 1,
            0x0070_0000,
            0,
            0,
        ] {
            return Err(format!(
                "volume T# at SRT+{offset:#x} differs from its captured 64×64×{depth} mip0 texture"
            ));
        }

        let format = tile::format(number).ok_or("unknown captured volume texture format")?;
        let surface = raw.surface(format, 1, 1)?;
        let guest = Layout::new(&surface)?;
        let linear = Layout::new(&surface.with_mode(tile::LINEAR))?;
        let packed = 64 * 64 * u64::from(depth) * u64::from(format.bytes);
        if guest.total_size != packed
            || linear.mips[0].depth != depth
            || linear.mips[0].pitch * format.bytes != (64 * format.bytes).next_multiple_of(256)
            || linear.total_size != linear.slice_size * u64::from(depth)
        {
            return Err(
                "volume layout differs from the checked full-write single-mip geometry".into(),
            );
        }
        let guest_range = checked_range(
            address(lo, hi & 0xff) << 8,
            guest.total_size,
            u64::from(guest.base_align),
        )?;
        Ok(Self {
            srt_offset: offset,
            guest_range,
            extent: [64, 64, depth],
            format: number,
            raw,
            guest,
            linear,
        })
    }
}

fn checked_program(request: &Request, shader: &[u8]) -> Result<Program, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || !matches!(request.groups, [16, 16, 8 | 16])
    {
        return Err("volume dispatch differs from the captured 4×4×4 launch".into());
    }
    let digest = Sha256::digest(shader);
    let registers = [request.rsrc1, request.rsrc2, request.rsrc3];
    match shader.len() {
        size if size == SEED_DWORDS * 4
            && digest.as_slice() == SEED_SHA256
            && registers == SEED_RSRC =>
        {
            let flags = request.user_data[7];
            if !matches!((request.groups[2], flags), (8, 0..=3) | (16, 13 | 15)) {
                return Err(
                    "volume seed flags differ from its captured 32- or 64-slice launch".into(),
                );
            }
            Ok(Program::Seed { flags })
        }
        size if size == COPY_DWORDS * 4
            && digest.as_slice() == COPY_SHA256
            && registers == COPY_RSRC =>
        {
            Ok(Program::Copy)
        }
        _ => Err("volume shader or resource state differs from the captured programs".into()),
    }
}

fn plan(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Plan, String> {
    let program = checked_program(request, shader)?;
    plan_resources(request, program, srt)
}

fn null_descriptor(srt: &[u8], offset: usize) -> Result<(), String> {
    if srt[offset..offset + 32].iter().any(|&byte| byte != 0) {
        return Err(format!(
            "volume inactive descriptor at SRT+{offset:#x} must be null"
        ));
    }
    Ok(())
}

fn seed_scalar(srt: &[u8], flags: u32) -> Result<Range<u64>, String> {
    let [lo, hi, count, flags_word] = dwords(srt);
    if hi & !ADDRESS_HI != 0x0060_0000 || count != 1 || flags_word != 0x5204 {
        return Err("volume seed scalar V# differs from the captured stride96 singleton".into());
    }
    let base = address(lo, hi & ADDRESS_HI);
    checked_range(base, 96, 4)?;
    if flags & 1 == 0 {
        checked_range(base + SEED_SCALAR_OFFSET as u64, 4, 4)
    } else {
        checked_range(base, SEED_SCALAR_WORDS as u64, 4)
    }
}

fn plan_resources(request: &Request, program: Program, srt: GuestSpan<'_>) -> Result<Plan, String> {
    let (root_index, root_bytes) = match program {
        Program::Seed { .. } => (4, SEED_SRT_BYTES),
        Program::Copy => (2, COPY_SRT_BYTES),
    };
    let user = request.user_data;
    let root = checked_range(
        address(user[root_index], user[root_index + 1]),
        root_bytes as u64,
        8,
    )?;
    exact_span(srt, &root)?;
    let depth = request.groups[2] * THREADS[2];
    let (scalar, inputs, outputs) = match program {
        Program::Seed { flags } => {
            let active = 3 | flags & 4 | (flags & 2) << 2 | (flags & 8) << 1;
            let mut outputs = Vec::new();
            for (i, (offset, format)) in SEED_BINDINGS.into_iter().enumerate() {
                if active & (1 << i) != 0 {
                    outputs.push(ImageView::from_srt(srt.bytes, offset, depth, format)?);
                } else {
                    null_descriptor(srt.bytes, offset)?;
                }
            }
            (Some(seed_scalar(srt.bytes, flags)?), Vec::new(), outputs)
        }
        Program::Copy => {
            let mut inputs = vec![ImageView::from_srt(srt.bytes, 0, depth, 71)?];
            let mut outputs = vec![ImageView::from_srt(srt.bytes, 0x40, depth, 71)?];
            if depth == 64 {
                inputs.push(ImageView::from_srt(srt.bytes, 0x20, depth, 71)?);
                outputs.push(ImageView::from_srt(srt.bytes, 0x60, depth, 71)?);
            } else {
                null_descriptor(srt.bytes, 0x20)?;
                null_descriptor(srt.bytes, 0x60)?;
            }
            (None, inputs, outputs)
        }
    };
    let mut ranges = vec![&root];
    ranges.extend(scalar.iter());
    ranges.extend(inputs.iter().map(|view| &view.guest_range));
    ranges.extend(outputs.iter().map(|view| &view.guest_range));
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("volume dispatch aliases its own captured resources".into());
        }
    }
    Ok(Plan {
        program,
        views: Views {
            scalar,
            inputs,
            outputs,
        },
    })
}

/// Verifies the launch, SRT, and physical images without reading or writing backing data.
/// The caller checks order and provenance of every returned range. Complex seed validation
/// here covers only its local scalar and output layout, pending the remaining input checks.
pub fn validate(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Views, String> {
    Ok(plan(request, shader, srt)?.views)
}

fn lower(program: Program, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|bytes| dwords::<1>(bytes)[0])
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    let (vgprs, mads, branches) = match program {
        Program::Seed { .. } => (25, 52, 11),
        Program::Copy => (10, 0, 1),
    };
    if [lowered.vgprs as usize, lowered.mads, lowered.branches] != [vgprs, mads, branches]
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("volume lowering differs from the verified GFX10.3 instructions".into());
    }
    Ok(lowered)
}

/// Executes one complete measured copy or simple seed. Ordered slices cover whole
/// inputs from the matching returned views. Output images are complete overwrites.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalar: Option<GuestSpan<'_>>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt)?;
    if matches!(plan.program, Program::Seed { flags } if flags & 1 != 0) {
        return Err("complex volume seed needs its checked sampled resources".into());
    }
    match (plan.views.scalar.as_ref(), scalar) {
        (Some(range), Some(span)) => exact_span(span, range)?,
        (None, None) => {}
        _ => return Err("volume seed scalar binding count differs from preflight".into()),
    }
    if plan.views.inputs.len() != inputs.len() {
        return Err("volume input counts differ from preflight".into());
    }
    for (view, span) in plan.views.inputs.iter().zip(inputs) {
        exact_span(*span, &view.guest_range)?;
    }
    let lowered = lower(plan.program, shader)?;
    native::execute(device, request, &lowered, &plan, srt, scalar, inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: u64 = 0x14_0000;
    const SCALAR: u64 = 0x15_0000;
    const BASE: u64 = 0x1000_0000;
    const SPACING: u64 = 0x40_0000;

    fn encoded(words: &[u32], destination: &mut [u8]) {
        for (word, bytes) in words.iter().zip(destination.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
    }

    fn texture(base: u64, format: u32, depth: u32, destination: &mut [u8]) {
        let selectors = if format == 71 { 0xfac } else { 0x204 };
        let words = [
            (base >> 8) as u32,
            0xc000_0000 | format << 20 | (base >> 40) as u32,
            0x000f_c00f,
            0xa050_0000 | selectors,
            depth - 1,
            0x0070_0000,
            0,
            0,
        ];
        encoded(&words, destination);
    }

    fn span(bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: ROOT,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn request(program: Program, depth: u32) -> Request {
        let (rsrc, user_data) = match program {
            Program::Seed { flags } => (SEED_RSRC, [0, 0, 0, 0, ROOT as u32, 0, 0, flags]),
            Program::Copy => (COPY_RSRC, [0, 0, ROOT as u32, 0, 0, 0, 0, 0]),
        };
        Request {
            groups: [16, 16, depth / 4],
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: rsrc[0],
            rsrc2: rsrc[1],
            rsrc3: rsrc[2],
            user_data,
        }
    }

    #[test]
    fn exact_seed_modes_plan_full_and_disjoint_output_allocations() {
        for (flags, depth, expected) in [
            (0, 32, &[(0x10, 0x10_0000), (0x30, 0x04_0000)][..]),
            (1, 32, &[(0x10, 0x10_0000), (0x30, 0x04_0000)]),
            (
                2,
                32,
                &[(0x10, 0x10_0000), (0x30, 0x04_0000), (0x70, 0x10_0000)],
            ),
            (
                3,
                32,
                &[(0x10, 0x10_0000), (0x30, 0x04_0000), (0x70, 0x10_0000)],
            ),
            (
                13,
                64,
                &[
                    (0x10, 0x20_0000),
                    (0x30, 0x08_0000),
                    (0x50, 0x20_0000),
                    (0x90, 0x10_0000),
                ],
            ),
            (
                15,
                64,
                &[
                    (0x10, 0x20_0000),
                    (0x30, 0x08_0000),
                    (0x50, 0x20_0000),
                    (0x70, 0x20_0000),
                    (0x90, 0x10_0000),
                ],
            ),
        ] {
            let mut srt = [0; SEED_SRT_BYTES];
            encoded(&[SCALAR as u32, 0x0060_0000, 1, 0x5204], &mut srt);
            for (index, (offset, format)) in SEED_BINDINGS.into_iter().enumerate() {
                if expected.iter().any(|&(slot, _)| slot == offset) {
                    texture(
                        BASE + index as u64 * SPACING,
                        format,
                        depth,
                        &mut srt[offset..],
                    );
                }
            }
            let program = Program::Seed { flags };
            let request = request(program, depth);
            let mut invalid = srt;
            invalid[0x10 + 24] ^= 1;
            assert!(plan_resources(&request, program, span(&invalid)).is_err());
            let plan = plan_resources(&request, program, span(&srt)).unwrap();
            let windows: Vec<_> = plan
                .views
                .outputs
                .iter()
                .map(|view| {
                    (
                        view.srt_offset,
                        view.guest_range.end - view.guest_range.start,
                    )
                })
                .collect();
            assert_eq!(windows, expected);
            let scalar = if flags & 1 == 0 {
                SCALAR + 0x38..SCALAR + 0x3c
            } else {
                SCALAR..SCALAR + 0x3c
            };
            assert_eq!(plan.views.scalar, Some(scalar));
        }
    }

    #[test]
    fn copy_requires_both_second_pair_views_or_both_null() {
        for (depth, roles) in [
            (32, &[(0, BASE), (0x40, BASE + 2 * SPACING)][..]),
            (
                64,
                &[
                    (0, BASE),
                    (0x20, BASE + SPACING),
                    (0x40, BASE + 2 * SPACING),
                    (0x60, BASE + 3 * SPACING),
                ],
            ),
        ] {
            let mut srt = [0; COPY_SRT_BYTES];
            let program = Program::Copy;
            let request = request(program, depth);
            for &(slot, address) in roles {
                texture(address, 71, depth, &mut srt[slot..]);
            }
            let plan = plan_resources(&request, program, span(&srt)).unwrap();
            assert_eq!(plan.views.inputs.len(), roles.len() / 2);
            assert_eq!(plan.views.outputs.len(), roles.len() / 2);
            assert!(plan.views.scalar.is_none());
            let mut invalid = srt;
            invalid[0x20] ^= 1;
            assert!(plan_resources(&request, program, span(&invalid)).is_err());
            texture(BASE, 71, depth, &mut srt[0x40..]);
            assert!(plan_resources(&request, program, span(&srt)).is_err());
        }
    }
}
