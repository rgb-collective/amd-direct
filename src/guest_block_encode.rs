//! Native execution of the measured color-to-block compute program.
//!
//! The source is an ordered, resolved RGBA8 mip. The guest DCC descriptor
//! identifies its producer but is never bound on the native GPU. The destination
//! is one mip of raw compression blocks in the guest chain or a single-block scratch image.

use crate::amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub mod atlas_bc1;

pub const GROUPS: [u32; 3] = [64, 64, 1];
pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC: [u32; 3] = [0x402c_00ef, 0x984, 0];
pub const SHADER_BYTES: usize = 18_816;
pub const BC7_RSRC: [u32; 3] = [0x402c_00e6, 0x984, 0];
pub const BC7_SHADER_BYTES: usize = 9_216;
pub const BC1_RSRC: [u32; 3] = [0x402c_00a9, 0x984, 0];
pub const BC1_SHADER_BYTES: usize = 22_912;
pub const BC1_SRT_BYTES: usize = 0x68;
pub const SRT_BYTES: usize = 72;
pub const SOURCE_MIP_BYTES: usize = 2048 * 2048 * 4;
pub const BLOCK_MIP_BYTES: usize = 512 * 512 * 16;
pub const OUTPUT_ALLOCATION_BYTES: usize = 5_592_832;
pub const SMALL_OUTPUT_ALLOCATION_BYTES: usize = 87_808;
pub const MIP_COUNT: u32 = 12;

const SHADER_SHA256: [u8; 32] = [
    0x90, 0xdb, 0xce, 0x77, 0x43, 0x3c, 0x7e, 0x98, 0x14, 0xde, 0x9e, 0xb4, 0x43, 0x32, 0x3d, 0xd0,
    0xf0, 0x89, 0x1b, 0x3c, 0x23, 0xe8, 0xa2, 0x21, 0xc7, 0x80, 0x7d, 0xf7, 0xf3, 0xa7, 0x03, 0x1c,
];
const BC7_SHADER_SHA256: [u8; 32] = [
    0x35, 0x5b, 0xb7, 0xb7, 0x96, 0x0d, 0x0e, 0x46, 0x68, 0xba, 0xee, 0x82, 0x08, 0x26, 0xf9, 0xfd,
    0x08, 0xdc, 0xe6, 0x0c, 0x8c, 0x8a, 0x10, 0x07, 0xd6, 0xd8, 0xe9, 0x9c, 0xd6, 0x7a, 0xe2, 0x6b,
];
const BC1_SHADER_SHA256: [u8; 32] = [
    0x61, 0x84, 0x1d, 0x01, 0x72, 0xc6, 0x3d, 0xd6, 0xaa, 0x89, 0x93, 0x4b, 0x7d, 0x68, 0x17, 0x14,
    0xb2, 0x84, 0x77, 0xed, 0xfc, 0xf4, 0x9c, 0xc8, 0xed, 0x4a, 0x0d, 0x41, 0x76, 0xf2, 0x32, 0x81,
];
const SOURCE_SIDE: u32 = 2048;
const BLOCK_SIDE: u32 = 512;
const RGBA8_UNORM: u32 = 56;
const RGBA8_SRGB: u32 = 130;
const RG32_UINT: u32 = 62;
const RGBA32_UINT: u32 = 75;
const SOURCE_ALLOCATION_BYTES: usize = 0x156_0000;
const SOURCE_METADATA_BYTES: usize = 0x1_8000;
const LAST_CHAIN_MIP: u32 = 9;
const MEDIUM_CHAIN_FIRST_MIP: u32 = 1;
const MEDIUM_OUTPUT_ALLOCATION_BYTES: usize = 0x155700;
const SMALL_CHAIN_FIRST_MIP: u32 = 3;
const BC1_SMALL_OUTPUT_ALLOCATION_BYTES: usize = 0xad00;
const SCRATCH_BYTES: usize = 256;
const UNIT_SCALE: [u8; 4] = 0x3f80_0000u32.to_le_bytes();
const GUARD_BYTES: usize = 64 * 1024;
const GUARD_BYTE: u8 = 0xd7;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    Bc1,
    Bc3,
    Bc7,
}

impl Codec {
    fn rsrc(self) -> [u32; 3] {
        match self {
            Self::Bc1 => BC1_RSRC,
            Self::Bc3 => RSRC,
            Self::Bc7 => BC7_RSRC,
        }
    }

    fn srt_bytes(self) -> usize {
        match self {
            Self::Bc1 => BC1_SRT_BYTES,
            Self::Bc3 | Self::Bc7 => SRT_BYTES,
        }
    }

    fn output_format(self) -> u32 {
        match self {
            Self::Bc1 => RG32_UINT,
            Self::Bc3 | Self::Bc7 => RGBA32_UINT,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc: [u32; 3],
    pub user_data: [u32; 2],
}

pub struct Inputs<'a> {
    pub srt: GuestSpan<'a>,
    /// Four-byte snapshots at the selected scalar root and at that root plus eight.
    /// The root pointer is the final qword of the SRT.
    pub constants: [GuestSpan<'a>; 2],
    /// Tight RGBA8 bytes produced by the preceding ordered color work.
    /// The address identifies the start of the source mip in the guest allocation.
    pub resolved_source_mip: GuestSpan<'a>,
    /// Original uncompressed guest output allocation, including its other mips and padding.
    pub output_before: GuestSpan<'a>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub source: Range<u64>,
    /// Physical range containing the selected mip. Mip-tail levels may share it.
    pub source_mip: Range<u64>,
    pub source_metadata: Range<u64>,
    pub source_level: u32,
    pub source_side: u32,
    pub output: Range<u64>,
    pub output_mip: Range<u64>,
    pub output_level: u32,
    pub output_side: u32,
}

pub struct Output {
    pub views: Views,
    /// Raw row-major blocks in the measured output view's element size.
    pub blocks: Vec<u8>,
    /// Full guest allocation with only the blocks of the selected mip replaced.
    pub guest_bytes: Vec<u8>,
}

struct Plan {
    views: Views,
    guest_output: tile::Layout,
    dispatch_side: u32,
    source_format: u32,
}

fn read_descriptor(bytes: &[u8]) -> TSharp {
    TSharp(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
    }))
}

fn range(address: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(bytes as u64)
        .filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!(
            "block encoder address {address:#x}+{bytes:#x} is invalid"
        )),
    }
}

fn span(
    snapshot: GuestSpan<'_>,
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    if snapshot.access != Access::ReadOnly
        || snapshot.guest_va != address
        || snapshot.bytes.len() != bytes
    {
        return Err(format!(
            "block encoder requires a read-only {bytes:#x}-byte snapshot at {address:#x}"
        ));
    }
    range(address, bytes, alignment)
}

fn mip_range(
    t: TSharp,
    expected_format: u32,
    allocation: &Range<u64>,
) -> Result<(tile::Layout, Range<u64>), String> {
    let format = tile::format(expected_format).ok_or("missing block encoder image format")?;
    let surface = t.surface(format, t.max_mip() + 1, 1)?;
    let layout = tile::Layout::new(&surface)?;
    let mip = &layout.mips[t.base_level() as usize];
    if layout.total_size != allocation.end - allocation.start
        || mip.offset + mip.size > layout.total_size
    {
        return Err("block encoder guest image layout differs from the measured allocation".into());
    }
    let start = allocation.start + mip.offset;
    let end = start + mip.size;
    Ok((layout, start..end))
}

fn layout_plan(
    request: &Request,
    srt: GuestSpan<'_>,
    constants: [GuestSpan<'_>; 2],
    codec: Codec,
) -> Result<Plan, String> {
    if request.threads != THREADS || request.initiator != INITIATOR || request.rsrc != codec.rsrc()
    {
        return Err("block encoder requires the captured 8×8 wave64 launch".into());
    }
    let [lo, hi] = request.user_data;
    let srt_bytes = codec.srt_bytes();
    let root = span(srt, u64::from(lo) | u64::from(hi) << 32, srt_bytes, 8)?;
    let bytes = srt.bytes;
    let constant_va = u64::from_le_bytes(bytes[srt_bytes - 8..].try_into().unwrap());
    let first = span(constants[0], constant_va, 4, 8)?;
    let second_va = constant_va
        .checked_add(8)
        .ok_or("block encoder scalar address overflows")?;
    let second = span(constants[1], second_va, 4, 4)?;
    // The BC1 program loads the first two T#s and the scalar pointer at 0x60.
    // The guest's third descriptor at 0x40 is outside both scalar loads.
    let input = read_descriptor(&bytes[..0x20]);
    let output = read_descriptor(&bytes[0x20..0x40]);
    let source_level = input.base_level();
    let compact_unorm = input.format() == RGBA8_UNORM
        && matches!(
            (source_level, output.width()),
            (SMALL_CHAIN_FIRST_MIP..=LAST_CHAIN_MIP, 64) | (10..=11, 1)
        );
    let input_format = if codec == Codec::Bc1 || compact_unorm {
        RGBA8_UNORM
    } else {
        RGBA8_SRGB
    };
    let [_, in1, in2, in3, in4, in5, in6, in7] = input.0;
    if source_level >= MIP_COUNT
        || in1 & !0xff != 0xc000_0000 | input_format << 20
        || [in2, in3, in4, in5, in6]
            != [
                0x01ff_c1ff,
                0x91b0_0fac | (source_level << 12) | (source_level << 16),
                0,
                0x0070_00b0,
                0x006b_0000,
            ]
    {
        return Err("block encoder requires the measured RGBA8 DCC single-mip view".into());
    }
    let source_side = SOURCE_SIDE >> source_level;
    let output_side = (BLOCK_SIDE >> source_level).max(1);
    let groups = output_side.div_ceil(THREADS[0]);
    if request.groups != [groups, groups, 1] {
        return Err("block encoder workgroups do not cover the exact selected mip".into());
    }
    let reciprocal = ((1.0_f32 / source_side as f32).to_bits()).to_le_bytes();
    // The encoder's zero mode bypasses gamma encoding for linear UNORM samples.
    let scalar = if input_format == RGBA8_UNORM {
        [0; 4]
    } else {
        UNIT_SCALE
    };
    if constants[0].bytes != reciprocal || constants[1].bytes != scalar {
        return Err(
            "block encoder requires the selected mip's reciprocal size and measured scalar".into(),
        );
    }

    let [_, out1, out2, out3, out4, out5, out6, out7] = output.0;
    let output_format = codec.output_format();
    let (small_bytes, selectors) = match codec {
        Codec::Bc1 => (BC1_SMALL_OUTPUT_ALLOCATION_BYTES, 0x22c),
        Codec::Bc3 | Codec::Bc7 => (SMALL_OUTPUT_ALLOCATION_BYTES, 0xfac),
    };
    let (output_level, output_bytes, expected_w2, expected_w5) =
        match (source_level, output.width()) {
            (0..=LAST_CHAIN_MIP, 512) if codec == Codec::Bc3 => (
                source_level,
                OUTPUT_ALLOCATION_BYTES,
                0x007f_c07f,
                0x0070_0090,
            ),
            (MEDIUM_CHAIN_FIRST_MIP..=LAST_CHAIN_MIP, 256) if codec == Codec::Bc3 => (
                source_level - MEDIUM_CHAIN_FIRST_MIP,
                MEDIUM_OUTPUT_ALLOCATION_BYTES,
                0x003f_c03f,
                0x0070_0080,
            ),
            (SMALL_CHAIN_FIRST_MIP..=LAST_CHAIN_MIP, 64) => (
                source_level - SMALL_CHAIN_FIRST_MIP,
                small_bytes,
                0x000f_c00f,
                0x0070_0060,
            ),
            (10..=11, 1) => (0, SCRATCH_BYTES, 0, 0x0070_0000),
            _ => {
                return Err(
                    "block encoder source mip and scratch chain extent do not match".into(),
                );
            }
        };
    let expected_w1 = ((output.width() - 1) & 3) << 30 | output_format << 20;
    if out1 & !0xff != expected_w1
        || [out2, out3, out4, out5, out6, out7]
            != [
                expected_w2,
                0x9010_0000 | (output_level << 12) | (output_level << 16) | selectors,
                0,
                expected_w5,
                0,
                0,
            ]
    {
        return Err("block encoder requires the measured uncompressed UINT output mip".into());
    }

    let source = range(input.base_field(), SOURCE_ALLOCATION_BYTES, 64 * 1024)?;
    let source_metadata = range(u64::from(in7) << 16, SOURCE_METADATA_BYTES, 64 * 1024)?;
    let output_range = range(output.base_field(), output_bytes, 256)?;
    let (_, source_mip) = mip_range(input, input_format, &source)?;
    let (guest_output, output_mip) = mip_range(output, output_format, &output_range)?;
    let ranges = [
        &root,
        &first,
        &second,
        &source,
        &source_metadata,
        &output_range,
    ];
    for (i, lhs) in ranges.iter().enumerate() {
        if ranges[i + 1..]
            .iter()
            .any(|rhs| lhs.start < rhs.end && rhs.start < lhs.end)
        {
            return Err("block encoder table, data, or metadata ranges overlap".into());
        }
    }
    Ok(Plan {
        views: Views {
            source,
            source_mip,
            source_metadata,
            source_level,
            source_side,
            output: output_range,
            output_mip,
            output_level,
            output_side,
        },
        guest_output,
        dispatch_side: groups * THREADS[0],
        source_format: input_format,
    })
}

fn plan(request: &Request, inputs: &Inputs<'_>, codec: Codec) -> Result<Plan, String> {
    let plan = layout_plan(request, inputs.srt, inputs.constants, codec)?;
    let views = &plan.views;
    let source_side = views.source_side as usize;
    span(
        inputs.resolved_source_mip,
        views.source_mip.start,
        source_side * source_side * 4,
        64 * 1024,
    )?;
    span(
        inputs.output_before,
        views.output.start,
        (views.output.end - views.output.start) as usize,
        256,
    )?;
    Ok(plan)
}

fn validate_shader(shader: &[u8]) -> Result<Codec, String> {
    let (codec, expected) = match shader.len() {
        BC1_SHADER_BYTES => (Codec::Bc1, BC1_SHADER_SHA256),
        SHADER_BYTES => (Codec::Bc3, SHADER_SHA256),
        BC7_SHADER_BYTES => (Codec::Bc7, BC7_SHADER_SHA256),
        _ => return Err("block encoder shader length differs from the measured captures".into()),
    };
    if Sha256::digest(shader).as_slice() != expected {
        return Err("block encoder shader differs from the measured capture".into());
    }
    Ok(codec)
}

/// Validates both guest texture views, the launch, and all source provenance windows without a GPU.
pub fn validate(request: &Request, shader: &[u8], inputs: &Inputs<'_>) -> Result<Views, String> {
    let codec = validate_shader(shader)?;
    Ok(plan(request, inputs, codec)?.views)
}

/// Validates the exact launch and table metadata before earlier writes have
/// produced the resolved source pixels or the original output snapshot.
pub fn validate_layout(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: [GuestSpan<'_>; 2],
) -> Result<Views, String> {
    let codec = validate_shader(shader)?;
    Ok(layout_plan(request, srt, constants, codec)?.views)
}

fn native_layout(side: u32, format: u32) -> Result<tile::Layout, String> {
    let format = tile::format(format).ok_or("missing native block encoder image format")?;
    let surface = tile::Surface::new_2d(tile::S_64KB, format, side, side, 1, 1);
    let layout = tile::Layout::new(&surface)?;
    if layout.mips[0].in_tail || layout.total_size > SOURCE_MIP_BYTES as u64 {
        return Err("unexpected native block encoder image layout".into());
    }
    Ok(layout)
}

fn native_descriptor(base: u64, side: u32, format: u32, bytes: usize) -> Result<[u32; 8], String> {
    range(base, bytes + 2 * GUARD_BYTES, GUARD_BYTES as u64)?;
    let base = base + GUARD_BYTES as u64;
    let last = side - 1;
    Ok([
        (base >> 8) as u32,
        (base >> 40) as u32 | format << 20 | (last & 3) << 30,
        1 << 31 | last << 14 | last >> 2,
        9 << 28 | tile::S_64KB << 20 | if format == RG32_UINT { 0x22c } else { 0xfac },
        0,
        4 << 20,
        0,
        0,
    ])
}

fn offsets(layout: &tile::Layout, level: u32) -> impl Iterator<Item = usize> + '_ {
    let mip = &layout.mips[level as usize];
    (0..mip.rows)
        .flat_map(move |y| (0..mip.cols).map(move |x| layout.offset(level, x, y, 0) as usize))
}

fn tiled_write(layout: &tile::Layout, level: u32, packed: &[u8], allocation: &mut [u8]) {
    let stride = layout.surface.bytes as usize;
    for (offset, value) in offsets(layout, level).zip(packed.chunks_exact(stride)) {
        allocation[offset..offset + stride].copy_from_slice(value);
    }
}

fn verify_guard(image: &[u8]) -> Result<&[u8], String> {
    let (before, image) = image.split_at(GUARD_BYTES);
    let (texels, after) = image.split_at(image.len() - GUARD_BYTES);
    if before.iter().chain(after).any(|&byte| byte != GUARD_BYTE) {
        return Err("native block encoder modified an image guard".into());
    }
    Ok(texels)
}

fn verify_padding(layout: &tile::Layout, native: &[u8]) -> Result<(), String> {
    let stride = layout.surface.bytes as usize;
    let mip = &layout.mips[0];
    if native.len() == mip.cols as usize * mip.rows as usize * stride {
        return Ok(());
    }
    let mut in_view = vec![false; native.len() / stride];
    for at in offsets(layout, 0) {
        in_view[at / stride] = true;
    }
    if native
        .chunks_exact(stride)
        .zip(in_view)
        .any(|(bytes, in_view)| !in_view && bytes.iter().any(|&b| b != GUARD_BYTE))
    {
        return Err("native block encoder modified image padding".into());
    }
    Ok(())
}

fn read_blocks(
    layout: &tile::Layout,
    level: u32,
    side: u32,
    native: &[u8],
    codec: Codec,
) -> Result<Vec<u8>, String> {
    let cols = layout.mips[level as usize].cols as usize;
    let side = side as usize;
    let stride = layout.surface.bytes as usize;
    let expected_stride = if codec == Codec::Bc1 { 8 } else { 16 };
    if stride != expected_stride {
        return Err("native block encoder layout has the wrong element size".into());
    }
    let mut blocks = Vec::with_capacity(side * side * stride);
    for (i, at) in offsets(layout, level).enumerate() {
        let block = &native[at..at + stride];
        let valid = match codec {
            // Every BC1 bit pattern is defined. The marker detects a missed store.
            Codec::Bc1 => block != [GUARD_BYTE; 8],
            // Equal BC3 alpha endpoints imply zero alpha indices in this shader.
            Codec::Bc3 => block != [GUARD_BYTE; 16],
            // The measured BC7 shader always writes the mode-six unary prefix.
            Codec::Bc7 => block[0] & 0x7f == 0x40,
        };
        if !valid {
            return Err(format!(
                "native {codec:?} block encoder wrote no valid block at {i}"
            ));
        }
        if i / cols < side && i % cols < side {
            blocks.extend_from_slice(block);
        }
    }
    Ok(blocks)
}

fn lower_shader(shader: &[u8], codec: Codec) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    let expected = match codec {
        Codec::Bc1 => (169, 274, 92, 26_048),
        Codec::Bc3 => (193, 274, 91, 21_952),
        Codec::Bc7 => (157, 453, 69, 14_144),
    };
    if (
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
        lowered.code.len() * 4,
    ) != expected
        || lowered.image_sample_adjustments != 0
    {
        return Err("block encoder lowering differs from the verified program".into());
    }
    Ok(lowered)
}

/// Runs the exact captured color-to-block shader on the Raphael compute ring and returns fenced
/// readback. Guest memory publication remains with the caller.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    request: &Request,
    shader: &[u8],
    inputs: &Inputs<'_>,
) -> Result<Output, String> {
    let codec = validate_shader(shader)?;
    let plan = plan(request, inputs, codec)?;
    let lowered = lower_shader(shader, codec)?;
    let input_layout = native_layout(plan.views.source_side, plan.source_format)?;
    // The only use of the output view is the final store. Back every invocation
    // with space and publish just the guest view, including for sub-8×8 mips.
    let output_format = codec.output_format();
    let output_layout = native_layout(plan.dispatch_side, output_format)?;
    let input_bytes = input_layout.total_size as usize;
    let output_bytes = output_layout.total_size as usize;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut source = device.alloc((input_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let mut dest = device.alloc((output_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    let mut code = device.alloc((lowered.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    let native_input = native_descriptor(
        source.va,
        plan.views.source_side,
        plan.source_format,
        input_bytes,
    )?;
    let native_output =
        native_descriptor(dest.va, plan.dispatch_side, output_format, output_bytes)?;
    let srt_bytes = codec.srt_bytes();
    let native_constants = root.va + srt_bytes as u64;
    range(root.va, srt_bytes + 12, 8)?;

    let source_mapped = source.try_bytes()?;
    source_mapped.fill(GUARD_BYTE);
    let pixels = inputs.resolved_source_mip.bytes;
    tiled_write(&input_layout, 0, pixels, &mut source_mapped[GUARD_BYTES..]);
    dest.try_bytes()?.fill(GUARD_BYTE);

    let root_words = root.try_dwords()?;
    root_words[..8].copy_from_slice(&native_input);
    root_words[8..16].copy_from_slice(&native_output);
    let constant_word = srt_bytes / size_of::<u32>();
    root_words[constant_word - 2..constant_word]
        .copy_from_slice(&[native_constants as u32, (native_constants >> 32) as u32]);
    for (i, snapshot) in inputs.constants.iter().enumerate() {
        root_words[constant_word + 2 * i] = u32::from_le_bytes(snapshot.bytes.try_into().unwrap());
    }
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (request.rsrc[0] & !0x3ff) | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc[1],
        rsrc3: request.rsrc[2],
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &source, &dest],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "block encoder did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }

    let source_mapped = verify_guard(source.try_bytes()?)?;
    verify_padding(&input_layout, source_mapped)?;
    if offsets(&input_layout, 0)
        .zip(pixels.chunks_exact(4))
        .any(|(at, texel)| source_mapped[at..at + 4] != *texel)
    {
        return Err("native block encoder modified its read-only texture".into());
    }
    let output_mapped = verify_guard(dest.try_bytes()?)?;
    verify_padding(&output_layout, output_mapped)?;
    let blocks = read_blocks(
        &output_layout,
        0,
        plan.views.output_side,
        output_mapped,
        codec,
    )?;
    let mut guest_bytes = inputs.output_before.bytes.to_vec();
    tiled_write(
        &plan.guest_output,
        plan.views.output_level,
        &blocks,
        &mut guest_bytes,
    );
    Ok(Output {
        views: plan.views,
        blocks,
        guest_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT_VA: u64 = 0x104c_0000;
    const CONSTANTS_VA: u64 = SRT_VA + SRT_BYTES as u64;
    const SOURCE_VA: u64 = 0xfb_d6b7_0000;
    const SOURCE_MIP_VA: u64 = SOURCE_VA + 0x56_0000;
    const DCC_VA: u64 = 0xfb_d80d_0000;
    const OUTPUT_VA: u64 = 0xfb_c8d8_0000;
    const RECIPROCAL_SIDE: [u8; 4] = 0x3a00_0000u32.to_le_bytes();
    const REQUEST: Request = Request {
        groups: GROUPS,
        threads: THREADS,
        initiator: INITIATOR,
        rsrc: RSRC,
        user_data: [SRT_VA as u32, (SRT_VA >> 32) as u32],
    };

    fn snapshot(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn srt() -> Vec<u8> {
        [
            (SOURCE_VA >> 8) as u32,
            (SOURCE_VA >> 40) as u32 | 0xc820_0000,
            0x01ff_c1ff,
            0x91b0_0fac,
            0,
            0x0070_00b0,
            0x006b_0000,
            (DCC_VA >> 16) as u32,
            (OUTPUT_VA >> 8) as u32,
            (OUTPUT_VA >> 40) as u32 | 0xc4b0_0000,
            0x007f_c07f,
            0x9010_0fac,
            0,
            0x0070_0090,
            0,
            0,
            CONSTANTS_VA as u32,
            (CONSTANTS_VA >> 32) as u32,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    fn inputs<'a>(root: &'a [u8], pixels: &'a [u8], blocks: &'a [u8]) -> Inputs<'a> {
        Inputs {
            srt: snapshot(SRT_VA, root),
            constants: [
                snapshot(CONSTANTS_VA, &RECIPROCAL_SIDE),
                snapshot(CONSTANTS_VA + 8, &UNIT_SCALE),
            ],
            resolved_source_mip: snapshot(SOURCE_MIP_VA, pixels),
            output_before: snapshot(OUTPUT_VA, blocks),
        }
    }

    #[test]
    fn rejects_mismatched_level_zero_launch_and_captures() {
        let pixels = vec![0; SOURCE_MIP_BYTES];
        let blocks = vec![0; OUTPUT_ALLOCATION_BYTES];
        let root = srt();
        let mut inputs = inputs(&root, &pixels, &blocks);
        let views = plan(&REQUEST, &inputs, Codec::Bc3).unwrap().views;
        assert_eq!(
            views.source_mip,
            SOURCE_MIP_VA..SOURCE_MIP_VA + SOURCE_MIP_BYTES as u64
        );
        assert_eq!(views.source_metadata, DCC_VA..DCC_VA + 0x1_8000);
        assert_eq!(
            views.output_mip.end - views.output_mip.start,
            BLOCK_MIP_BYTES as u64
        );
        assert!(validate(&REQUEST, &[0; SHADER_BYTES], &inputs).is_err());
        assert!(
            plan(
                &Request {
                    groups: [32, 32, 1],
                    ..REQUEST
                },
                &inputs,
                Codec::Bc3,
            )
            .is_err()
        );
        let wrong_reciprocal = 0x3a80_0000u32.to_le_bytes();
        inputs.constants[0] = snapshot(CONSTANTS_VA, &wrong_reciprocal);
        assert!(plan(&REQUEST, &inputs, Codec::Bc3).is_err());
        inputs.constants[0] = snapshot(CONSTANTS_VA, &RECIPROCAL_SIDE);
        inputs.resolved_source_mip = snapshot(SOURCE_VA, &pixels);
        assert!(plan(&REQUEST, &inputs, Codec::Bc3).is_err());
        inputs.resolved_source_mip = snapshot(SOURCE_MIP_VA, &pixels);
        inputs.output_before = snapshot(OUTPUT_VA, &blocks[..BLOCK_MIP_BYTES]);
        assert!(plan(&REQUEST, &inputs, Codec::Bc3).is_err());
    }

    #[test]
    fn descriptor_staging_and_writeback_preserve_mip_chain_padding() {
        let root = srt();
        let pixels = vec![0; SOURCE_MIP_BYTES];
        let mut guest = vec![GUARD_BYTE; OUTPUT_ALLOCATION_BYTES];
        let plan = plan(&REQUEST, &inputs(&root, &pixels, &guest), Codec::Bc3).unwrap();
        let layout = native_layout(BLOCK_SIDE, RGBA32_UINT).unwrap();
        let base = 0x450_0000;
        let output =
            TSharp(native_descriptor(base, BLOCK_SIDE, RGBA32_UINT, BLOCK_MIP_BYTES).unwrap());
        assert_eq!(output.base_field(), base + GUARD_BYTES as u64);
        assert_eq!([output.width(), output.height()], [512; 2]);
        assert_eq!(output.tile_mode(), tile::S_64KB);
        assert_eq!(
            [output.base_level(), output.last_level(), output.max_mip()],
            [0; 3]
        );
        assert!(!output.compression_en());

        let mut staged = vec![GUARD_BYTE; BLOCK_MIP_BYTES + 2 * GUARD_BYTES];
        assert!(
            read_blocks(
                &layout,
                0,
                BLOCK_SIDE,
                verify_guard(&staged).unwrap(),
                Codec::Bc3
            )
            .is_err()
        );
        let blocks: Vec<_> = (0..512u32 * 512)
            .flat_map(|i| [i.to_le_bytes(); 4].into_iter().flatten())
            .collect();
        tiled_write(&layout, 0, &blocks, &mut staged[GUARD_BYTES..]);
        assert_eq!(
            read_blocks(
                &layout,
                0,
                BLOCK_SIDE,
                verify_guard(&staged).unwrap(),
                Codec::Bc3
            )
            .unwrap(),
            blocks
        );
        staged[0] = 0;
        assert!(verify_guard(&staged).is_err());

        tiled_write(&plan.guest_output, 0, &blocks, &mut guest);
        let start = (plan.views.output_mip.start - OUTPUT_VA) as usize;
        assert!(
            guest[..start]
                .iter()
                .chain(&guest[start + BLOCK_MIP_BYTES..])
                .all(|&b| b == GUARD_BYTE)
        );
        assert_eq!(
            read_blocks(&plan.guest_output, 0, BLOCK_SIDE, &guest, Codec::Bc3).unwrap(),
            blocks
        );
    }

    #[test]
    fn smaller_guest_view_copies_only_logical_blocks_from_the_full_wave() {
        let layout = native_layout(8, RGBA32_UINT).unwrap();
        let size = layout.total_size as usize;
        let mut staged = vec![GUARD_BYTE; size];
        let per_lane = (0u8..64).flat_map(|i| [i; 16]).collect::<Vec<_>>();
        tiled_write(&layout, 0, &per_lane, &mut staged);
        verify_padding(&layout, &staged).unwrap();
        let logical = read_blocks(&layout, 0, 2, &staged, Codec::Bc3).unwrap();
        assert_eq!(
            logical,
            [0, 1, 8, 9]
                .into_iter()
                .flat_map(|i| [i; 16])
                .collect::<Vec<_>>()
        );
        let padding = layout.offset(0, 8, 0, 0) as usize;
        staged[padding] = 0;
        assert!(verify_padding(&layout, &staged).is_err());
    }

    // Mode 6 stores two RGBA endpoints with a shared low bit per endpoint.
    // The first selector omits its top bit. See Microsoft's BC7 mode reference.
    fn decode_mode6(block: &[u8]) -> [[u8; 4]; 16] {
        let packed = u128::from_le_bytes(block.try_into().unwrap());
        let field =
            |offset: usize, width: usize| (packed >> offset & ((1u128 << width) - 1)) as u32;
        assert_eq!(field(0, 7), 0x40);
        let first: [u32; 4] = std::array::from_fn(|i| (field(7 + 14 * i, 7) << 1) | field(63, 1));
        let last: [u32; 4] = std::array::from_fn(|i| (field(14 + 14 * i, 7) << 1) | field(64, 1));
        let weights = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
        std::array::from_fn(|i| {
            let index = if i == 0 {
                field(65, 3)
            } else {
                field(64 + 4 * i, 4)
            };
            let weight = weights[index as usize];
            std::array::from_fn(|c| ((first[c] * (64 - weight) + last[c] * weight + 32) >> 6) as u8)
        })
    }

    #[test]
    fn bc7_requires_mode6_and_decodes_the_authored_anchor() {
        let layout = native_layout(8, RGBA32_UINT).unwrap();
        let mut staged = vec![GUARD_BYTE; layout.total_size as usize];
        let block = [
            0x40, 0xc0, 0x1f, 0xf0, 0x07, 0xfc, 0x01, 0x7f, 0xf1, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff,
        ];
        let texels = decode_mode6(&block);
        assert_eq!(texels[0], [0; 4]);
        assert_eq!(texels[1..], [[255; 4]; 15]);
        let blocks = block.repeat(64);
        tiled_write(&layout, 0, &blocks, &mut staged);
        assert_eq!(
            read_blocks(&layout, 0, 8, &staged, Codec::Bc7).unwrap(),
            blocks
        );
        staged[layout.offset(0, 7, 7, 0) as usize] = 0x20;
        assert!(read_blocks(&layout, 0, 1, &staged, Codec::Bc7).is_err());
    }

    fn decode_bc1(block: [u8; 8]) -> [[u8; 4]; 16] {
        let first = u16::from_le_bytes(block[..2].try_into().unwrap());
        let second = u16::from_le_bytes(block[2..4].try_into().unwrap());
        let selectors = u32::from_le_bytes(block[4..].try_into().unwrap());
        let expand = |color: u16| {
            let [red, green, blue] = [color >> 11, (color >> 5) & 63, color & 31].map(|v| v as u8);
            [
                (red << 3) | (red >> 2),
                (green << 2) | (green >> 4),
                (blue << 3) | (blue >> 2),
                255,
            ]
        };
        let a = expand(first);
        let b = expand(second);
        let mix = |aw, bw, divisor| {
            std::array::from_fn(|i| ((u16::from(a[i]) * aw + u16::from(b[i]) * bw) / divisor) as u8)
        };
        let palette = if first > second {
            [a, b, mix(2, 1, 3), mix(1, 2, 3)]
        } else {
            [a, b, mix(1, 1, 2), [0; 4]]
        };
        std::array::from_fn(|i| palette[(selectors >> (2 * i) & 3) as usize])
    }

    #[test]
    fn bc1_preserves_eight_byte_blocks_and_both_endpoint_modes() {
        let opaque = [0x00, 0xf8, 0x1f, 0x00, 0xe4, 0xe4, 0xe4, 0xe4];
        let alpha = [0x1f, 0x00, 0x00, 0xf8, 0xe4, 0xe4, 0xe4, 0xe4];
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        for row in decode_bc1(opaque).chunks_exact(4) {
            assert_eq!(row, [red, blue, [170, 0, 85, 255], [85, 0, 170, 255]]);
        }
        for row in decode_bc1(alpha).chunks_exact(4) {
            assert_eq!(row, [blue, red, [127, 0, 127, 255], [0; 4]]);
        }

        let layout = native_layout(8, RG32_UINT).unwrap();
        let size = layout.total_size as usize;
        let descriptor = TSharp(native_descriptor(0x12_3400_0000, 8, RG32_UINT, size).unwrap());
        assert_eq!(
            (descriptor.format(), descriptor.dst_sel()),
            (RG32_UINT, 0x22c)
        );
        let mut staged = vec![GUARD_BYTE; size];
        let blocks = [opaque, alpha].concat().repeat(32);
        tiled_write(&layout, 0, &blocks, &mut staged);
        verify_padding(&layout, &staged).unwrap();
        assert_eq!(
            read_blocks(&layout, 0, 8, &staged, Codec::Bc1).unwrap(),
            blocks
        );
        assert_eq!(
            read_blocks(&layout, 0, 2, &staged, Codec::Bc1).unwrap(),
            [opaque, alpha, opaque, alpha].concat()
        );
        let offset = layout.offset(0, 7, 7, 0) as usize;
        staged[offset..offset + 8].fill(GUARD_BYTE);
        assert!(read_blocks(&layout, 0, 1, &staged, Codec::Bc1).is_err());
    }

    #[test]
    #[ignore = "requires the private measured BC1 shader blob"]
    fn lowers_measured_bc1_shader() {
        let shader = std::fs::read(std::env::var_os("AMD_DIRECT_BC1_SHADER").unwrap()).unwrap();
        let codec = validate_shader(&shader).unwrap();
        assert_eq!(codec, Codec::Bc1);
        assert_eq!(codec.srt_bytes(), 0x68);
        assert_eq!(codec.rsrc(), [0x402c_00a9, 0x984, 0]);
        assert_eq!(lower_shader(&shader, codec).unwrap().vgprs, 169);
    }

    #[test]
    fn measured_small_chain_rebases_output_levels_by_three() {
        let mut root = srt();
        root[0xc..0x10].copy_from_slice(&0x91b3_3facu32.to_le_bytes());
        root[0x28..0x2c].copy_from_slice(&0x000f_c00fu32.to_le_bytes());
        root[0x34..0x38].copy_from_slice(&0x0070_0060u32.to_le_bytes());
        let scale = 0x3b80_0000u32.to_le_bytes();
        let constants = [
            snapshot(CONSTANTS_VA, &scale),
            snapshot(CONSTANTS_VA + 8, &UNIT_SCALE),
        ];
        let request = Request {
            groups: [8, 8, 1],
            ..REQUEST
        };
        let views = layout_plan(&request, snapshot(SRT_VA, &root), constants, Codec::Bc3)
            .unwrap()
            .views;
        assert_eq!([views.source_level, views.source_side], [3, 256]);
        assert_eq!([views.output_level, views.output_side], [0, 64]);
        assert_eq!(
            views.output,
            OUTPUT_VA..OUTPUT_VA + SMALL_OUTPUT_ALLOCATION_BYTES as u64
        );
        assert_eq!(views.output_mip, OUTPUT_VA + 0x5700..OUTPUT_VA + 0x15700);
        root[0x2c..0x30].copy_from_slice(&0x9011_1facu32.to_le_bytes());
        assert!(layout_plan(&request, snapshot(SRT_VA, &root), constants, Codec::Bc3).is_err());
    }

    #[test]
    fn bc3_unorm_preserves_linear_texels_in_the_measured_chain() {
        let mut root = srt();
        root[0x04..0x08].copy_from_slice(&0xc380_0000u32.to_le_bytes());
        root[0x0c..0x10].copy_from_slice(&0x91b3_3facu32.to_le_bytes());
        root[0x28..0x2c].copy_from_slice(&0x000f_c00fu32.to_le_bytes());
        root[0x34..0x38].copy_from_slice(&0x0070_0060u32.to_le_bytes());
        let reciprocal = (1.0f32 / 256.0).to_le_bytes();
        let scalars = [
            snapshot(CONSTANTS_VA, &reciprocal),
            snapshot(CONSTANTS_VA + 8, &[0; 4]),
        ];
        let request = Request {
            groups: [8, 8, 1],
            ..REQUEST
        };
        let plan = layout_plan(&request, snapshot(SRT_VA, &root), scalars, Codec::Bc3).unwrap();
        assert_eq!(plan.source_format, RGBA8_UNORM);
        let layout = native_layout(plan.views.source_side, plan.source_format).unwrap();
        let native = TSharp(
            native_descriptor(
                0x45_0000,
                plan.views.source_side,
                plan.source_format,
                layout.total_size as usize,
            )
            .unwrap(),
        );
        assert_eq!(native.format(), RGBA8_UNORM);
        assert!(!native.compression_en());

        let wrong_scalar = [scalars[0], snapshot(CONSTANTS_VA + 8, &UNIT_SCALE)];
        assert!(layout_plan(&request, snapshot(SRT_VA, &root), wrong_scalar, Codec::Bc3).is_err());
        root[0x28..0x2c].copy_from_slice(&0x007f_c07fu32.to_le_bytes());
        root[0x2c..0x30].copy_from_slice(&0x9013_3facu32.to_le_bytes());
        root[0x34..0x38].copy_from_slice(&0x0070_0090u32.to_le_bytes());
        assert!(layout_plan(&request, snapshot(SRT_VA, &root), scalars, Codec::Bc3).is_err());
        root[0x04..0x08].copy_from_slice(&0xc820_0000u32.to_le_bytes());
        assert!(layout_plan(&request, snapshot(SRT_VA, &root), wrong_scalar, Codec::Bc3).is_ok());
    }

    #[test]
    fn bc3_unorm_last_mip_uses_one_block_of_scratch() {
        let mut root = srt();
        root[0x04..0x08].copy_from_slice(&0xc380_0000u32.to_le_bytes());
        root[0x0c..0x10].copy_from_slice(&0x91bb_bfacu32.to_le_bytes());
        root[0x24..0x28].copy_from_slice(&0x04b0_0000u32.to_le_bytes());
        root[0x28..0x2c].fill(0);
        root[0x34..0x38].copy_from_slice(&0x0070_0000u32.to_le_bytes());
        let srt = snapshot(SRT_VA, &root);
        let scale = snapshot(CONSTANTS_VA, &UNIT_SCALE);
        let mode = snapshot(CONSTANTS_VA + 8, &[0; 4]);
        let request = Request {
            groups: [1; 3],
            ..REQUEST
        };
        let plan = layout_plan(&request, srt, [scale, mode], Codec::Bc3).unwrap();
        assert_eq!(plan.source_format, RGBA8_UNORM);
        assert_eq!((plan.views.source_level, plan.views.source_side), (11, 1));
        assert_eq!((plan.views.output_level, plan.views.output_side), (0, 1));
        assert_eq!(plan.views.output_mip, OUTPUT_VA..OUTPUT_VA + 256);
        assert_eq!(plan.dispatch_side, 8);
        let source = native_layout(plan.views.source_side, plan.source_format).unwrap();
        assert_eq!((source.mips[0].cols, source.mips[0].rows), (1, 1));

        let gamma = snapshot(CONSTANTS_VA + 8, &UNIT_SCALE);
        assert!(layout_plan(&request, srt, [scale, gamma], Codec::Bc3).is_err());
    }

    #[test]
    fn bc7_unorm_requires_the_compact_chain_and_zero_mode() {
        let mut root = srt();
        root[0x04..0x08].copy_from_slice(&0xc380_0000u32.to_le_bytes());
        root[0x0c..0x10].copy_from_slice(&0x91b3_3facu32.to_le_bytes());
        let request = Request {
            groups: [8, 8, 1],
            rsrc: BC7_RSRC,
            ..REQUEST
        };
        let reciprocal = (1.0f32 / 256.0).to_le_bytes();
        let scale = snapshot(CONSTANTS_VA, &reciprocal);
        let linear = snapshot(CONSTANTS_VA + 8, &[0; 4]);
        let gamma = snapshot(CONSTANTS_VA + 8, &UNIT_SCALE);
        assert!(
            layout_plan(
                &request,
                snapshot(SRT_VA, &root),
                [scale, linear],
                Codec::Bc7
            )
            .is_err()
        );

        root[0x28..0x2c].copy_from_slice(&0x000f_c00fu32.to_le_bytes());
        root[0x34..0x38].copy_from_slice(&0x0070_0060u32.to_le_bytes());
        let root = snapshot(SRT_VA, &root);
        let plan = layout_plan(&request, root, [scale, linear], Codec::Bc7).unwrap();
        assert_eq!(plan.source_format, RGBA8_UNORM);
        assert_eq!((plan.views.source_level, plan.views.output_level), (3, 0));
        assert_eq!(plan.views.output_side, 64);
        assert!(layout_plan(&request, root, [scale, gamma], Codec::Bc7).is_err());
    }

    struct Capture {
        request: Request,
        shader: Vec<u8>,
        root: Vec<u8>,
        constants: [Vec<u8>; 2],
    }

    impl Capture {
        fn layout_inputs(&self) -> (GuestSpan<'_>, [GuestSpan<'_>; 2]) {
            let [lo, hi] = self.request.user_data;
            let pointer = u64::from_le_bytes(self.root[self.root.len() - 8..].try_into().unwrap());
            (
                snapshot(u64::from(lo) | u64::from(hi) << 32, &self.root),
                [
                    snapshot(pointer, &self.constants[0]),
                    snapshot(pointer + 8, &self.constants[1]),
                ],
            )
        }
    }

    fn read_capture(dir: &std::path::Path, file: &str) -> Capture {
        use std::fs;
        let manifest = fs::read_to_string(dir.join("manifest.txt")).unwrap();
        let reg = |name: &str| {
            let word = manifest
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .unwrap_or_else(|| panic!("missing {name} in {}", dir.display()))
                .trim()
                .strip_prefix("0x")
                .unwrap();
            u32::from_str_radix(word, 16).unwrap()
        };
        let (_, dispatch) = manifest
            .lines()
            .next()
            .unwrap()
            .split_once(" groups ")
            .unwrap();
        let dispatch = dispatch.split_whitespace().collect::<Vec<_>>();
        let groups = [dispatch[0], dispatch[1], dispatch[2]].map(|word| word.parse().unwrap());
        let initiator = u32::from_str_radix(dispatch[4].trim_start_matches("0x"), 16).unwrap();
        let read = |name| fs::read(dir.join(name)).unwrap();
        Capture {
            request: Request {
                groups,
                threads: [
                    "COMPUTE_NUM_THREAD_X",
                    "COMPUTE_NUM_THREAD_Y",
                    "COMPUTE_NUM_THREAD_Z",
                ]
                .map(reg),
                initiator,
                rsrc: [
                    "COMPUTE_PGM_RSRC1",
                    "COMPUTE_PGM_RSRC2",
                    "COMPUTE_PGM_RSRC3",
                ]
                .map(reg),
                user_data: ["COMPUTE_USER_DATA_0 ", "COMPUTE_USER_DATA_1 "].map(reg),
            },
            shader: read(file),
            root: read("cs-srt.bin"),
            constants: [
                read("cs-constant-0000-0004.bin"),
                read("cs-constant-0008-000c.bin"),
            ],
        }
    }

    fn measured_captures(codec: Codec, source_format: Option<u32>) -> Vec<Capture> {
        let file = match codec {
            Codec::Bc1 => "CS_21214b48a86d7fd2.bin",
            Codec::Bc3 => "CS_ef21131753d5b2f4.bin",
            Codec::Bc7 => "CS_0287b208c41374f8.bin",
        };
        let parent = std::env::var_os("AMD_DIRECT_BLOCK_ENCODE_CAPTURE").unwrap();
        let mut entries = std::fs::read_dir(parent)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.join(file).is_file())
            .collect::<Vec<_>>();
        entries.sort();
        let captures = entries
            .iter()
            .map(|dir| read_capture(dir, file))
            .filter(|capture| {
                source_format
                    .is_none_or(|format| read_descriptor(&capture.root[..0x20]).format() == format)
            })
            .collect::<Vec<_>>();
        assert!(
            captures.len() == 9
                || (codec == Codec::Bc3 && captures.len() == 12)
                || (codec == Codec::Bc7
                    && source_format == Some(RGBA8_UNORM)
                    && captures.len() == 8),
            "expected a measured capture chain"
        );
        captures
    }

    #[test]
    #[ignore = "requires the private measured mip-one BC3 encode snapshots"]
    fn validates_captured_medium_block_chain() {
        let root =
            std::path::PathBuf::from(std::env::var_os("AMD_DIRECT_MEDIUM_BLOCK_CAPTURE").unwrap());
        for (index, packet) in ["239d", "23fb", "2459"].into_iter().enumerate() {
            let path = root.join(format!("compute-{}-00104b140080-{packet}", 145 + index * 2));
            let capture = read_capture(&path, "CS_ef21131753d5b2f4.bin");
            let level = index as u32 + 1;
            let (srt, constants) = capture.layout_inputs();
            let views = validate_layout(&capture.request, &capture.shader, srt, constants).unwrap();
            assert_eq!((views.source_level, views.output_level), (level, level - 1));
            assert_eq!(views.source_side, 2048 >> level);
            assert_eq!(views.output_side, 512 >> level);
            assert_eq!(views.output, 0xfbc1e10000..0xfbc1f65700);
            let source = vec![0; (views.source_side * views.source_side * 4) as usize];
            let output_before = vec![0; MEDIUM_OUTPUT_ALLOCATION_BYTES];
            let inputs = Inputs {
                srt,
                constants,
                resolved_source_mip: snapshot(views.source_mip.start, &source),
                output_before: snapshot(views.output.start, &output_before),
            };
            assert_eq!(
                validate(&capture.request, &capture.shader, &inputs).unwrap(),
                views
            );
            let mut wrong_root = capture.root.clone();
            wrong_root[0x2d] ^= 0x10;
            assert!(
                validate_layout(
                    &capture.request,
                    &capture.shader,
                    snapshot(srt.guest_va, &wrong_root),
                    constants
                )
                .is_err()
            );
        }
    }

    #[test]
    #[ignore = "requires a complete private measured block-encode chain"]
    fn validates_all_actual_mip_views() {
        validate_actual_chain(Codec::Bc3, None);
    }

    #[test]
    #[ignore = "requires the private measured BC1 encode chain"]
    fn validates_actual_bc1_mip_views() {
        validate_actual_chain(Codec::Bc1, None);
    }

    #[test]
    #[ignore = "requires the private measured BC7 encode chain"]
    fn validates_actual_bc7_mip_views() {
        validate_actual_chain(Codec::Bc7, Some(RGBA8_SRGB));
    }

    #[test]
    #[ignore = "requires the private measured BC7 UNORM encode snapshots"]
    fn validates_actual_bc7_unorm_mip_views() {
        validate_actual_chain(Codec::Bc7, Some(RGBA8_UNORM));
    }

    fn validate_actual_chain(codec: Codec, source_format: Option<u32>) {
        let captures = measured_captures(codec, source_format);
        let first_level = read_descriptor(&captures[0].root[..0x20]).base_level();
        lower_shader(&captures[0].shader, codec).unwrap();
        for (mip, capture) in (first_level..).zip(captures) {
            let (srt, constants) = capture.layout_inputs();
            let views = validate_layout(&capture.request, &capture.shader, srt, constants).unwrap();
            assert_eq!([views.source_level, views.source_side], [mip, 2048 >> mip]);
            assert_eq!(views.output_side, (512 >> mip).max(1));
            let output_level = if mip > LAST_CHAIN_MIP {
                0
            } else {
                mip - first_level
            };
            assert_eq!(views.output_level, output_level);
            if codec == Codec::Bc1 {
                let expected_bytes = if mip <= LAST_CHAIN_MIP {
                    BC1_SMALL_OUTPUT_ALLOCATION_BYTES
                } else {
                    SCRATCH_BYTES
                };
                assert_eq!(views.output.end - views.output.start, expected_bytes as u64);
                let wrong_scalar = [constants[0], snapshot(constants[1].guest_va, &UNIT_SCALE)];
                assert!(
                    validate_layout(&capture.request, &capture.shader, srt, wrong_scalar).is_err()
                );
            }
            let pixels = vec![0; views.source_side as usize * views.source_side as usize * 4];
            let before = vec![0; (views.output.end - views.output.start) as usize];
            let inputs = Inputs {
                srt,
                constants,
                resolved_source_mip: snapshot(views.source_mip.start, &pixels),
                output_before: snapshot(views.output.start, &before),
            };
            assert_eq!(
                validate(&capture.request, &capture.shader, &inputs).unwrap(),
                views
            );
        }
    }

    #[test]
    #[ignore = "requires the private measured captures and an idle GFX1036 render node"]
    fn native_authored_mips_encode_bc3() {
        native_authored_chain(Codec::Bc3, None);
    }

    #[test]
    #[ignore = "requires the private measured BC7 captures and an idle GFX1036 render node"]
    fn native_authored_mips_encode_bc7() {
        native_authored_chain(Codec::Bc7, Some(RGBA8_SRGB));
    }

    #[test]
    #[ignore = "requires the private measured BC7 UNORM captures and an idle GFX1036 render node"]
    fn native_authored_mips_encode_bc7_unorm() {
        native_authored_chain(Codec::Bc7, Some(RGBA8_UNORM));
    }

    fn native_authored_chain(codec: Codec, source_format: Option<u32>) {
        let path = std::env::var("AMD_DIRECT_RENDER_NODE").unwrap();
        let device = Device::open(&path).unwrap();
        let context = device.context().unwrap();
        let mut palette = vec![
            ([0, 0, 0, 0], 0x0000u16),
            ([255, 0, 0, 13], 0xf800),
            ([0, 255, 0, 127], 0x07e0),
            ([0, 0, 255, 244], 0x001f),
            ([255, 255, 255, 255], 0xffff),
        ];
        if codec == Codec::Bc7 && source_format == Some(RGBA8_UNORM) {
            // Intermediate RGB values distinguish a linear result from an sRGB conversion.
            palette.extend([([32, 91, 157, 211], 0), ([221, 149, 74, 35], 0)]);
            palette.rotate_right(1);
        }
        for capture in measured_captures(codec, source_format) {
            let (srt, constants) = capture.layout_inputs();
            let views = validate_layout(&capture.request, &capture.shader, srt, constants).unwrap();
            let selected =
                |x: u32, y: u32| palette[(x + 3 * y + views.source_level) as usize % palette.len()];
            let pixels = (0..views.source_side)
                .flat_map(|y| (0..views.source_side).flat_map(move |x| selected(x / 4, y / 4).0))
                .collect::<Vec<_>>();
            let before = vec![0x6a; (views.output.end - views.output.start) as usize];
            let inputs = Inputs {
                srt,
                constants,
                resolved_source_mip: snapshot(views.source_mip.start, &pixels),
                output_before: snapshot(views.output.start, &before),
            };
            let output = execute(
                &device,
                &context,
                &capture.request,
                &capture.shader,
                &inputs,
            )
            .unwrap();
            let side = views.output_side as usize;
            for (index, block) in output.blocks.chunks_exact(16).enumerate() {
                let (rgba, rgb565) = selected((index % side) as u32, (index / side) as u32);
                match codec {
                    Codec::Bc1 => unreachable!("the authored native fixtures cover BC3 and BC7"),
                    Codec::Bc3 => {
                        let mut expected = [0; 16];
                        expected[..2].fill(rgba[3]);
                        expected[8..10].copy_from_slice(&rgb565.to_le_bytes());
                        expected[10..12].copy_from_slice(&rgb565.to_le_bytes());
                        assert_eq!(block, expected, "mip {}, block {index}", views.source_level);
                    }
                    Codec::Bc7 => {
                        for actual in decode_mode6(block) {
                            assert!(
                                actual
                                    .into_iter()
                                    .zip(rgba)
                                    .all(|(a, e)| a.abs_diff(e) <= 2),
                                "mip {}, block {index}: expected {rgba:?}, decoded {actual:?}",
                                views.source_level
                            );
                        }
                    }
                }
            }
            let plan = plan(&capture.request, &inputs, codec).unwrap();
            let mut expected_guest = before;
            tiled_write(
                &plan.guest_output,
                views.output_level,
                &output.blocks,
                &mut expected_guest,
            );
            assert_eq!(output.guest_bytes, expected_guest);
            eprintln!(
                "validated mip {} with {} blocks",
                views.source_level,
                side * side
            );
        }
    }
}
