//! Native propagation of the measured world-initialization volumes.

use super::{
    ADDRESS_HI, INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, complex,
    dwords, exact_span, native, null_descriptor, overlap,
};
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, tile};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const PROPAGATION_DWORDS: usize = 840;
pub const PROPAGATION_MIXED_DWORDS: usize = 1028;
pub const PROPAGATION_SRT_BYTES: usize = 0x110;
pub const PROPAGATION_RSRC: [u32; 3] = [0x402c_02c9, 0x138c, 0];

const SHA256: [u8; 32] = [
    0x36, 0xce, 0x50, 0xef, 0xe0, 0x7f, 0x53, 0x5f, 0x81, 0xa6, 0x09, 0xa5, 0x6b, 0xcb, 0xc6, 0x1c,
    0x98, 0x50, 0xe2, 0x27, 0xad, 0x6f, 0x6c, 0x38, 0x3e, 0x32, 0x51, 0xe2, 0x1d, 0x91, 0x66, 0xb2,
];
const MIXED_SHA256: [u8; 32] = [
    0x95, 0xea, 0xa1, 0x4e, 0x68, 0x1e, 0x39, 0x53, 0x96, 0xa8, 0x9d, 0x6f, 0xfc, 0x8c, 0xca, 0x39,
    0x1c, 0x06, 0x4c, 0x3a, 0xd4, 0x52, 0x8c, 0x91, 0x74, 0x8a, 0xc5, 0x6d, 0x99, 0x6c, 0xff, 0x78,
];
const MIXED_RSRC: [u32; 3] = [0x402c_0249, 0x138c, 0];
const LOCAL_BYTES: usize = 0x138;
const COMMON_BYTES: usize = 0x11c;
const AUXILIARY: u32 = 1 << 30;
const NOISE_SLOT: usize = 0x90;
const NOISE_BYTES: usize = 0xc000;

#[derive(Debug)]
pub struct PropagationViews {
    /// Checked immutable parameter record.
    pub scalar: Range<u64>,
    /// Entire immutable 32³ R8 S_4KB allocation with all six mip levels.
    pub sampled_mips: Range<u64>,
    /// Producer-ordered volume inputs in offset order within the captured SRT.
    pub inputs: Vec<ImageView>,
    pub outputs: Vec<ImageView>,
}

pub(super) struct Noise {
    descriptor: TSharp,
    bytes: Vec<u8>,
}

pub(super) enum Shared {
    Constants {
        descriptor: [u32; 4],
        data: [u8; COMMON_BYTES],
    },
    Sampled(complex::SampledClosure),
}

struct Plan {
    program: Program,
    views: PropagationViews,
    local_descriptor: [u32; 4],
    locals: [u8; LOCAL_BYTES],
    noise: Noise,
    shared: Shared,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    SameDepth,
    MixedDepth,
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    dwords::<1>(&bytes[offset..offset + 4])[0]
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(word(bytes, offset))
}

pub(super) fn check_mixed_source(local: &[u8]) -> Result<(), String> {
    if dwords::<3>(&local[0x30..]) != [64, 64, 32]
        || [0x24, 0x28, 0x2c]
            .into_iter()
            .any(|offset| !float(local, offset).is_finite())
        || [0x3c, 0x40, 0x44, 0x4c].into_iter().any(|offset| {
            let value = float(local, offset);
            !value.is_finite() || value <= 0.0
        })
    {
        return Err("mixed-depth volume has invalid source lattice controls".into());
    }
    Ok(())
}

pub(super) fn address_words(base: u64) -> [u32; 2] {
    [base as u32, (base >> 32) as u32]
}

pub(super) fn put_words(bytes: &mut [u8], words: &[u32]) {
    for (destination, word) in bytes.chunks_exact_mut(4).zip(words) {
        destination.copy_from_slice(&word.to_le_bytes());
    }
}

fn check_shader(request: &Request, shader: &[u8]) -> Result<Program, String> {
    if !matches!(request.groups, [16, 16, 8 | 16])
        || request.threads != THREADS
        || request.initiator != INITIATOR
    {
        return Err("volume propagation differs from the captured shader or launch".into());
    }
    let registers = [request.rsrc1, request.rsrc2, request.rsrc3];
    let digest = Sha256::digest(shader);
    if registers == PROPAGATION_RSRC
        && shader.len() == PROPAGATION_DWORDS * 4
        && digest.as_slice() == SHA256
    {
        return Ok(Program::SameDepth);
    }
    if registers == MIXED_RSRC
        && request.groups[2] == 16
        && shader.len() == PROPAGATION_MIXED_DWORDS * 4
        && digest.as_slice() == MIXED_SHA256
    {
        return Ok(Program::MixedDepth);
    }
    Err("volume propagation differs from the captured shader or launch".into())
}

pub(super) fn buffer_range(
    descriptor: [u32; 4],
    stride: usize,
    count: u32,
) -> Result<Range<u64>, String> {
    let [lo, hi, records, control] = descriptor;
    if hi >> 16 != stride as u32 || records != count || control != 0x5204 {
        return Err("volume propagation V# differs from its captured stride/count".into());
    }
    checked_range(
        address(lo, hi & ADDRESS_HI),
        stride as u64 * u64::from(count),
        4,
    )
}

fn controls(local: &[u8; LOCAL_BYTES], depth: u32, program: Program) -> Result<bool, String> {
    let profile = [word(local, 4), word(local, 0xd4), word(local, 0x134)];
    let sampled = match (program, depth, profile) {
        (Program::SameDepth, 32, [1, 0, 0]) => false,
        (Program::SameDepth, 32, [0, 0, 0])
        | (Program::SameDepth, 64, [0, AUXILIARY, AUXILIARY])
        | (Program::MixedDepth, 64, [2, AUXILIARY, AUXILIARY]) => true,
        _ => {
            return Err(
                "volume propagation has unsupported gather or packed-volume controls".into(),
            );
        }
    };
    let expected = [64, 64, depth];
    if dwords::<3>(&local[0x90..]) != expected || dwords::<3>(&local[0xf0..]) != expected {
        return Err(
            "volume propagation coordinate dimensions differ from its checked views".into(),
        );
    }
    let valid_float = |offset| float(local, offset).is_finite();
    if ![0, 0xc, 0x10, 0x14].into_iter().all(valid_float)
        || !(0x78..0x90)
            .chain(0x9c..0xd4)
            .chain(0xd8..0xf0)
            .chain(0xfc..0x134)
            .step_by(4)
            .all(valid_float)
        || [0x9c, 0xa0, 0xa4, 0xa8, 0xb8, 0x10c]
            .into_iter()
            .any(|offset| float(local, offset) <= 0.0)
    {
        return Err("volume propagation has non-finite or invalid lattice controls".into());
    }
    if program == Program::MixedDepth {
        check_mixed_source(local)?;
        if float(local, 0x108) <= 0.0 {
            return Err("mixed-depth propagation has invalid destination scale".into());
        }
    }
    Ok(sampled)
}

pub(super) fn noise_view(bytes: &[u8]) -> Result<(TSharp, Range<u64>), String> {
    let descriptor = TSharp(dwords(bytes));
    let mut fields: [u32; 7] = descriptor.0[1..].try_into().unwrap();
    fields[0] &= !0xff;
    if fields != [0xc010_0000, 0x0007_c007, 0xa055_0204, 31, 0x0070_0050, 0, 0] {
        return Err("volume propagation R8 sampler differs from the captured 32³ mip view".into());
    }
    let format = tile::format(1).ok_or("missing GFX10 R8_UNORM format")?;
    let layout = tile::Layout::new(&descriptor.surface(format, 6, 1)?)?;
    if layout.total_size != NOISE_BYTES as u64 || layout.base_align != 4096 {
        return Err(
            "volume propagation R8 mip chain differs from its measured S_4KB layout".into(),
        );
    }
    let range = checked_range(descriptor.base_field(), layout.total_size, 4096)?;
    Ok((descriptor, range))
}

fn read_span(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    range: &Range<u64>,
    data: &mut [u8],
    label: &str,
) -> Result<(), String> {
    (read)(range.start, data)
        .map_err(|error| format!("volume propagation {label} at {:#x}: {error}", range.start))
}

pub(super) fn common(
    request: &Request,
    outputs: &[ImageView],
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<([u32; 4], [u8; COMMON_BYTES]), String> {
    let common = address(request.user_data[2], request.user_data[3]);
    let range = checked_range(common, 16, 8)?;
    let mut bytes = [0; 16];
    if outputs
        .iter()
        .any(|output| overlap(&range, &output.guest_range))
    {
        return Err("volume propagation common descriptor aliases an output".into());
    }
    read_span(read, &range, &mut bytes, "common V#")?;
    let descriptor = dwords(&bytes);
    let records = buffer_range(descriptor, 0x2a8, 2)?;
    let window = records.start..records.start + COMMON_BYTES as u64;
    if outputs
        .iter()
        .any(|output| overlap(&window, &output.guest_range))
    {
        return Err("volume propagation common constants alias an output".into());
    }
    let mut values = [0; COMMON_BYTES];
    read_span(read, &window, &mut values, "common scalar record")?;
    if (8..=0x20)
        .step_by(4)
        .chain([0x118])
        .any(|offset| !float(&values, offset).is_finite())
    {
        return Err("volume propagation shared coefficients must be finite".into());
    }
    Ok((descriptor, values))
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let program = check_shader(request, shader)?;
    let user = request.user_data;
    let root = checked_range(address(user[4], user[5]), PROPAGATION_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let local_descriptor = dwords(srt.bytes);
    let scalar = buffer_range(local_descriptor, LOCAL_BYTES, 1)?;
    let mut locals = [0; LOCAL_BYTES];
    read_span(&mut read, &scalar, &mut locals, "local scalar record")?;

    let depth = request.groups[2] * THREADS[2];
    let sampled = controls(&locals, depth, program)?;
    // Only the 64-slice profile sets the auxiliary input and output bits.
    let packed = depth == 64;
    let mut inputs = Vec::with_capacity(4);
    if program == Program::MixedDepth {
        inputs.push(ImageView::from_srt(srt.bytes, 0x10, 32, 71)?);
    } else {
        null_descriptor(srt.bytes, 0x10)?;
    }
    if packed {
        inputs.push(ImageView::from_srt(srt.bytes, 0x30, depth, 20)?);
    } else {
        null_descriptor(srt.bytes, 0x30)?;
    }
    inputs.push(ImageView::from_srt(srt.bytes, 0x50, depth, 71)?);
    inputs.push(ImageView::from_srt(srt.bytes, 0x70, depth, 13)?);
    let mut outputs = vec![
        ImageView::from_srt(srt.bytes, 0xb0, depth, 71)?,
        ImageView::from_srt(srt.bytes, 0xd0, depth, 13)?,
    ];
    if packed {
        outputs.push(ImageView::from_srt(srt.bytes, 0xf0, depth, 20)?);
    } else {
        null_descriptor(srt.bytes, 0xf0)?;
    }

    let (descriptor, sampled_mips) = noise_view(&srt.bytes[NOISE_SLOT..])?;
    let mut ranges = vec![&root, &scalar, &sampled_mips];
    ranges.extend(inputs.iter().chain(&outputs).map(|view| &view.guest_range));
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("volume propagation aliases its checked resource windows".into());
        }
    }
    let noise = Noise::snapshot(descriptor, &sampled_mips, &mut read)?;
    let (descriptor, data) = common(request, &outputs, &mut read)?;
    let shared = if sampled {
        Shared::Sampled(complex::capture_sampled(
            request,
            &outputs,
            [0x78, 0x7c, 0x80].map(|offset| float(&locals, offset)),
            float(&locals, 0xa8),
            read,
        )?)
    } else {
        Shared::Constants { descriptor, data }
    };
    Ok(Plan {
        program,
        views: PropagationViews {
            scalar,
            sampled_mips,
            inputs,
            outputs,
        },
        locals,
        local_descriptor,
        noise,
        shared,
    })
}

/// Validates an exact propagation launch and snapshots its immutable resource closure.
/// The caller checks the returned producer-ordered input and output mappings.
pub fn validate_propagation(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<PropagationViews, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

pub(super) fn stage<'d>(
    device: &'d Device,
    bytes: &[u8],
    alignment: u64,
) -> Result<Buffer<'d>, String> {
    let mut buffer = device.alloc(bytes.len() as u64, DOMAIN_GTT)?;
    checked_range(buffer.va, buffer.size, alignment)?;
    buffer.try_bytes()?[..bytes.len()].copy_from_slice(bytes);
    Ok(buffer)
}

pub(super) fn rebase_vsharp(mut descriptor: [u32; 4], base: u64) -> [u32; 4] {
    descriptor[0] = base as u32;
    descriptor[1] = (descriptor[1] & !ADDRESS_HI) | (base >> 32) as u32;
    descriptor
}

impl Noise {
    pub(super) fn snapshot(
        descriptor: TSharp,
        range: &Range<u64>,
        read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut bytes = vec![0; NOISE_BYTES];
        read_span(read, range, &mut bytes, "R8 sampled mip chain")?;
        Ok(Self { descriptor, bytes })
    }

    pub(super) fn bind<'d>(&self, device: &'d Device) -> Result<(Buffer<'d>, [u32; 8]), String> {
        let buffer = stage(device, &self.bytes, 4096)?;
        // S_4KB is pipe-independent. Preserve every level and keep GFX10.3 SRV depth semantics.
        let mut raw = self.descriptor.retargeted(buffer.va, tile::S_4KB).0;
        raw[2] |= 1 << 31;
        raw[5] = (raw[5] & 0xf0) | 4 << 20;
        Ok((buffer, raw))
    }
}

fn lower(shader: &[u8], program: Program) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let native = rdna2::lower(&words)?;
    rdna2::verify(&words, &native)?;
    let expected = match program {
        Program::SameDepth => (1112, 39, 91, 16),
        Program::MixedDepth => (1364, 41, 109, 24),
    };
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
    ) != expected
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
    {
        return Err("volume propagation GFX10.3 lowering differs from the verified program".into());
    }
    Ok(native)
}

pub(super) enum CommonBindings<'d> {
    Constants { root: Buffer<'d>, data: Buffer<'d> },
    Sampled(complex::SampledBindings<'d>),
}

impl<'d> CommonBindings<'d> {
    pub(super) fn bind(device: &'d Device, shared: Shared) -> Result<Self, String> {
        match shared {
            Shared::Constants { descriptor, data } => {
                let mut memory = [0; 0x2a8 * 2];
                memory[..data.len()].copy_from_slice(&data);
                let data = stage(device, &memory, 4)?;
                let mut root = [0; 16];
                put_words(&mut root, &rebase_vsharp(descriptor, data.va));
                let root = stage(device, &root, 8)?;
                Ok(Self::Constants { root, data })
            }
            Shared::Sampled(sampled) => sampled.mount(device).map(Self::Sampled),
        }
    }

    pub(super) fn roots(&self) -> [u64; 2] {
        match self {
            Self::Constants { root, .. } => [0, root.va],
            Self::Sampled(sampled) => sampled.roots(),
        }
    }

    pub(super) fn buffers(&self) -> Vec<&Buffer<'d>> {
        match self {
            Self::Constants { root, data } => vec![root, data],
            Self::Sampled(sampled) => sampled.buffers(),
        }
    }
}

/// Runs one exact propagation dispatch on Raphael. Ordered inputs must match the
/// preflight views in descriptor order. Returns complete physical guest outputs.
pub fn execute_propagation(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ordered_inputs: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, read)?;
    if ordered_inputs.len() != plan.views.inputs.len() {
        return Err("volume propagation ordered inputs differ from the validated count".into());
    }
    for (span, image) in ordered_inputs.iter().zip(&plan.views.inputs) {
        exact_span(*span, &image.guest_range)?;
    }
    let shader = lower(shader, plan.program)?;
    gfx::raphael_ring(device, IpType::Compute)?;

    let common = CommonBindings::bind(device, plan.shared)?;
    let (noise, descriptor) = plan.noise.bind(device)?;
    let local = stage(device, &plan.locals, 4)?;
    let mut root = [0; PROPAGATION_SRT_BYTES];
    root.copy_from_slice(srt.bytes);
    put_words(
        &mut root[..16],
        &rebase_vsharp(plan.local_descriptor, local.va),
    );
    put_words(&mut root[NOISE_SLOT..NOISE_SLOT + 32], &descriptor);
    let inputs = if plan.program == Program::MixedDepth {
        native::bind_tiled_inputs(device, &plan.views.inputs, &mut root, ordered_inputs)?
    } else {
        native::bind_images(device, &plan.views.inputs, &mut root, Some(ordered_inputs))?
    };
    let mut outputs = native::bind_images(device, &plan.views.outputs, &mut root, None)?;
    let root = stage(device, &root, 8)?;
    let [global, shared] = common.roots();
    let user = [global, shared, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    let mut buffers = common.buffers();
    buffers.extend([&root, &local, &noise]);
    buffers.extend(inputs.iter().chain(&outputs).map(|image| &image.buffer));
    native::submit(device, request, &shader, user, &buffers)?;
    native::download_outputs(&mut outputs, &plan.views.outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r8_noise_chain_addresses_match_prospero_and_raphael_addrlib() {
        let raw = [
            0x0612_08a0,
            0xc010_0008,
            0x0007_c007,
            0xa055_0204,
            31,
            0x0070_0050,
            0,
            0,
        ];
        let mut srt = [0; PROPAGATION_SRT_BYTES];
        put_words(&mut srt[NOISE_SLOT..NOISE_SLOT + 32], &raw);
        let (view, range) = noise_view(&srt[NOISE_SLOT..]).unwrap();
        assert_eq!(range, 0x806_1208_a000..0x806_1209_6000);
        let surface = view.surface(tile::format(1).unwrap(), 6, 1).unwrap();
        let layout = tile::Layout::new(&surface).unwrap();
        assert_eq!((layout.slice_size, layout.first_tail_level), (0x6000, 2));
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut count = 0;
        for index in 0..surface.levels {
            let (width, height, depth) = surface.level_texels(index);
            for z in 0..depth {
                for y in 0..height {
                    for x in 0..width {
                        for byte in layout.offset(index, x, y, z).to_le_bytes() {
                            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                        }
                        count += 1;
                    }
                }
            }
        }
        assert_eq!((count, hash), (37_449, 9_111_010_260_803_216_866));
        srt[NOISE_SLOT + 20] ^= 1;
        assert!(noise_view(&srt[NOISE_SLOT..]).is_err());
    }

    #[test]
    fn propagation_control_flags_and_integer_load_bounds_follow_launch_depth() {
        let mut local = [0; LOCAL_BYTES];
        for offset in [0x9c, 0xa0, 0xa4, 0xa8, 0xb8, 0x10c] {
            put_words(&mut local[offset..], &[1.0f32.to_bits()]);
        }
        for (depth, branch, flags) in [(32, 1u32, 0u32), (32, 0, 0), (64, 0, AUXILIARY)] {
            for offset in [0x90, 0xf0] {
                put_words(&mut local[offset..], &[64, 64, depth]);
            }
            put_words(&mut local[4..], &[branch]);
            for offset in [0xd4, 0x134] {
                put_words(&mut local[offset..], &[flags]);
            }
            assert_eq!(
                controls(&local, depth, Program::SameDepth).unwrap(),
                branch == 0
            );
            local[0xf8] ^= 1;
            assert!(controls(&local, depth, Program::SameDepth).is_err());
            local[0xf8] ^= 1;
            local[0xd4 + 3] ^= 0x40;
            assert!(controls(&local, depth, Program::SameDepth).is_err());
        }
    }
}
