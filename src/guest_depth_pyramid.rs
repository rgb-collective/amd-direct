//! Ordered first-level depth pyramid generation on Raphael GFX1036.
//!
//! The captured program reads a linear global mip and a logically expanded depth surface.
//! Its four output views are committed as disjoint spans of the guest's standard tile layout.

use crate::{
    amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_resources::{Access, GuestSpan},
    guest_texture::TSharp,
    isa::rdna2,
    pm4, tile,
};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

mod followup;
mod projection;
pub use followup::{FollowupViews, execute_followup, validate_followup};
pub use projection::{PROJECTION_SHADER_BYTES, execute_projection, validate_projection};

pub const CFC1_SHADER_BYTES: usize = 452 * size_of::<u32>();
pub const CFC1_NATIVE_VGPRS: u32 = 28;
const CFC1_SHA256: [u8; 32] = [
    0xb0, 0x63, 0xbe, 0x5e, 0x51, 0xab, 0xbf, 0x56, 0x73, 0x28, 0x73, 0x36, 0x25, 0xf3, 0xc5, 0x4b,
    0xbf, 0xc4, 0x7b, 0x50, 0xe7, 0xd8, 0xc1, 0x3e, 0xfc, 0x86, 0xca, 0xe9, 0x5e, 0xe2, 0xf6, 0xb2,
];

/// Checks and lowers the exact cfc1 program, preserving its depth reads, point samples, and
/// wave64 reductions. The caller validates launch and ordered resources.
pub fn lower_cfc1(code: &[u8]) -> Result<rdna2::Lowered, String> {
    if code.len() != CFC1_SHADER_BYTES || Sha256::digest(code).as_slice() != CFC1_SHA256 {
        return Err("depth-pyramid cfc1 shader differs from the audited capture".into());
    }
    let words: Vec<_> = code
        .chunks_exact(size_of::<u32>())
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let native = rdna2::lower(&words)?;
    rdna2::verify(&words, &native)?;
    if native.vgprs > CFC1_NATIVE_VGPRS || native.code.len() * size_of::<u32>() > 4096 {
        return Err("depth-pyramid cfc1 lowering exceeds its native shader allocation".into());
    }
    Ok(native)
}

pub const E86D_SHADER_BYTES: usize = 100 * size_of::<u32>();
pub const SHADER_3792_BYTES: usize = 68 * size_of::<u32>();
const FOLLOWUP_NATIVE_VGPRS: u32 = 8;
const E86D_SHA256: [u8; 32] = [
    0xea, 0xdd, 0x94, 0x53, 0xcd, 0xbe, 0x7a, 0x29, 0xf4, 0x84, 0x88, 0xb4, 0x17, 0x81, 0x51, 0x8b,
    0x02, 0x84, 0x39, 0x25, 0x29, 0xbe, 0xcc, 0x0d, 0x6f, 0x31, 0x0d, 0x7e, 0xd8, 0xe8, 0x70, 0x66,
];
const SHADER_3792_SHA256: [u8; 32] = [
    0x96, 0xf1, 0x26, 0x1b, 0x80, 0xba, 0xb4, 0x45, 0xb9, 0x1b, 0x91, 0x3f, 0x5a, 0x2f, 0x02, 0x7b,
    0x5b, 0x4d, 0x1c, 0xb9, 0xef, 0x0f, 0xb9, 0x93, 0x7e, 0x2b, 0xe3, 0x0c, 0x4f, 0x81, 0xc3, 0x4c,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowupProgram {
    E86d,
    Shader3792,
}

/// Coordinate limits from the shader and dispatch. Resource descriptors still need a separate
/// proof of base/last mip, format, extent, storage padding and ordered producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReductionStore {
    pub descriptor_offset: usize,
    /// The zero-based rectangle written by launched lanes, including edge overdispatch.
    pub dispatched_extent: [u32; 2],
    /// The origin-anchored rectangle within the normalized gather domain after this reduction.
    pub normalized_extent: [u32; 2],
}

pub struct LoweredFollowup {
    pub program: FollowupProgram,
    pub shader: rdna2::Lowered,
    pub source_descriptor_offset: usize,
    pub stores: Vec<ReductionStore>,
}

impl FollowupProgram {
    fn bounds(self, request: &Request) -> Result<Vec<ReductionStore>, String> {
        let (groups, scales, reciprocal_extent, count) = match self {
            Self::E86d => ([8, 4, 1], [0x3c80_0000, 0x3d00_0000], [64, 32], 4),
            Self::Shader3792 => ([1, 1, 1], [0x3e80_0000, 0x3f00_0000], [4, 2], 2),
        };
        if request.groups != groups
            || request.threads != THREADS
            || request.initiator != 0x41
            || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00c1, 0x98c, 0]
            || request.user_data[4..6] != scales
        {
            return Err(
                "depth-pyramid follow-up launch differs from the measured wave64 profile".into(),
            );
        }
        range(pointer(&request.user_data[2..]), LOCAL_SRT_BYTES as u64, 8)?;
        let initial = [groups[0] * THREADS[0], groups[1] * THREADS[1]];
        // The fine store uses (gid * 8 + tid); the later stores mask lanes 9, 27, or
        // 63 and shift X/Y by one, two, or three. All origins are zero.
        Ok(OUTPUT_SLOTS[..count]
            .iter()
            .enumerate()
            .map(|(shift, &descriptor_offset)| ReductionStore {
                descriptor_offset,
                dispatched_extent: initial.map(|side| side >> shift),
                normalized_extent: reciprocal_extent.map(|side| side >> shift),
            })
            .collect())
    }
}

/// Verify the two measured depth reductions and derive every image-store coordinate bound.
/// The caller must also prove an effective zero launch start. SGPR 0/1 and registers beyond
/// the six user words are unused. The only shader root is SGPR 2/3, with source T# at +0x10.
pub fn lower_followup(request: &Request, code: &[u8]) -> Result<LoweredFollowup, String> {
    let (program, digest) = match code.len() {
        E86D_SHADER_BYTES => (FollowupProgram::E86d, E86D_SHA256),
        SHADER_3792_BYTES => (FollowupProgram::Shader3792, SHADER_3792_SHA256),
        _ => return Err("depth-pyramid follow-up shader differs from the audited captures".into()),
    };
    if Sha256::digest(code).as_slice() != digest {
        return Err("depth-pyramid follow-up shader differs from the audited captures".into());
    }
    let stores = program.bounds(request)?;
    let words: Vec<_> = code
        .chunks_exact(size_of::<u32>())
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let shader = rdna2::lower(&words)?;
    rdna2::verify(&words, &shader)?;
    if !shader.code.starts_with(&words) || shader.vgprs > FOLLOWUP_NATIVE_VGPRS {
        return Err(
            "depth-pyramid follow-up requires unchanged code and at most eight VGPRs".into(),
        );
    }
    Ok(LoweredFollowup {
        program,
        shader,
        source_descriptor_offset: 0x10,
        stores,
    })
}

pub const GLOBAL_SRT_BYTES: usize = 0x30;
pub const LOCAL_SRT_BYTES: usize = 0xb0;
pub const GLOBAL_CONSTANT_BYTES: usize = 20;
pub const LOCAL_CONSTANT_BYTES: usize = 16;
const GROUPS: [u32; 3] = [128, 64, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const GLOBAL_EXTENT: [u32; 2] = [128, 72];
const DEPTH_EXTENT: [u32; 2] = [2560, 1440];
const OUTPUT_EXTENT: [u32; 2] = [1024, 512];
const GLOBAL_ALLOCATION_BYTES: u64 = 0xd900;
const GLOBAL_MIP_OFFSET: u64 = 0x4900;
const OUTPUT_ALLOCATION_BYTES: u64 = 2_796_800;
const DEPTH_STORAGE_BYTES: u64 = 15_728_640;
const HTILE_BYTES: u64 = 294_912;
const R32_FLOAT: u32 = 22;
const SELECT_R: u32 = 0x204;
const GLOBAL_CONSTANTS: [[u32; 5]; 2] = [
    [128, 72, 0x3e19_999a, 0x461c_4000, 0x3e19_9a31],
    [128, 72, 0x3d4c_cccd, 0x461c_4000, 0x3d4c_cd10],
];
const LOCAL_CONSTANTS: [u32; 4] = [1024, 512, 2560, 1440];
const USER_SCALES: [u32; 4] = [0x3a80_0000, 0x3b00_0000, 0x39cc_cccd, 0x3a36_0b61];
const OUTPUT_SLOTS: [usize; 4] = [0x50, 0x90, 0x30, 0x70];
const GUARD_BYTES: usize = 64 * 1024;
const UNWRITTEN: u32 = 0x7fc0_5bc1;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Guest workgroup dimensions. The caller verifies an effective zero start.
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 8],
}

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub global_srt: GuestSpan<'a>,
    pub local_srt: GuestSpan<'a>,
    pub global_constants: GuestSpan<'a>,
    pub local_constants: GuestSpan<'a>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MipView {
    pub level: u32,
    pub extent: [u32; 2],
    pub data: Range<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    pub global_image: Range<u64>,
    pub global_mip: Range<u64>,
    pub depth: Range<u64>,
    pub depth_metadata: Range<u64>,
    pub output: Range<u64>,
    pub mips: [MipView; 4],
}

pub struct MipOutput {
    pub view: MipView,
    /// Exact standard-layout guest storage for this mip.
    pub tiled_bytes: Vec<u8>,
}

struct Plan {
    views: Views,
    output_layout: tile::Layout,
    lowered: rdna2::Lowered,
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(bytes)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("depth-pyramid address exceeds 48 bits")?;
    if address < 4096 || bytes == 0 || !address.is_multiple_of(alignment) {
        return Err(format!(
            "invalid depth-pyramid range {address:#x}+{bytes:#x}"
        ));
    }
    Ok(address..end)
}

fn read_words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|index| {
        let start = index * 4;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn pointer(words: &[u32]) -> u64 {
    u64::from(words[0]) | u64::from(words[1]) << 32
}

fn span(
    captured: GuestSpan<'_>,
    address: u64,
    size: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    if captured.access != Access::ReadOnly
        || captured.guest_va != address
        || captured.bytes.len() != size
    {
        return Err(format!(
            "depth-pyramid requires ordered snapshot {address:#x}+{size:#x}"
        ));
    }
    range(address, size as u64, alignment)
}

fn constants<const N: usize>(
    root: GuestSpan<'_>,
    captured: GuestSpan<'_>,
    accepted: &[[u32; N]],
) -> Result<Range<u64>, String> {
    let descriptor = read_words::<4>(root.bytes);
    let size = N * 4;
    if descriptor[1] >> 16 != size as u32 || descriptor[2..] != [1, 0x5204] {
        return Err("depth-pyramid scalar V# differs from the captured layout".into());
    }
    let address = pointer(&[descriptor[0], descriptor[1] & 0xffff]);
    let scalars = span(captured, address, size, 4)?;
    if !accepted.contains(&read_words::<N>(captured.bytes)) {
        return Err("depth-pyramid scalar values differ from the measured dispatch".into());
    }
    Ok(scalars)
}

fn image_layout(desc: TSharp, levels: u32) -> Result<tile::Layout, String> {
    let format = tile::format(R32_FLOAT).ok_or("missing GFX10 R32_FLOAT format")?;
    tile::Layout::new(&desc.surface(format, levels, 1)?)
}

fn global_view(words: [u32; 8]) -> Result<(Range<u64>, Range<u64>), String> {
    if words[1] & !0xff != 0xc160_0000
        || words[2..] != [0x0011_c01f, 0x9006_0204, 0, 0x0070_0060, 0, 0]
    {
        return Err(
            "depth-pyramid global input must be the measured seven-mip linear R32_FLOAT view"
                .into(),
        );
    }
    let texture = TSharp(words);
    let layout = image_layout(texture, 7)?;
    let mip = &layout.mips[0];
    if layout.total_size != GLOBAL_ALLOCATION_BYTES
        || mip.offset != GLOBAL_MIP_OFFSET
        || mip.pitch != GLOBAL_EXTENT[0]
        || mip.rows_padded != GLOBAL_EXTENT[1]
    {
        return Err("depth-pyramid global mip0 differs from the measured linear layout".into());
    }
    let allocation = range(
        texture.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    let start = allocation.start + mip.offset;
    Ok((allocation, start..start + mip.size))
}

fn depth_view(words: [u32; 8]) -> Result<(Range<u64>, Range<u64>), String> {
    if words[1] & !0xff != 0xc160_0000
        || words[2..6] != [0x0167_c27f, 0x9180_0204, 0, 0x0070_0000]
        || words[6] & 0x00ff_ffff != 0x0028_0000
    {
        return Err("depth-pyramid local input must be the measured D32 view with HTILE".into());
    }
    let depth = range(TSharp(words).base_field(), DEPTH_STORAGE_BYTES, 0x10000)?;
    let metadata_va = u64::from(words[7]) << 16 | u64::from(words[6] >> 24) << 8;
    let metadata = range(metadata_va, HTILE_BYTES, 4096)?;
    Ok((depth, metadata))
}

fn output_layout(local: &[u8]) -> Result<(Range<u64>, [MipView; 4], tile::Layout), String> {
    let first = TSharp(read_words(&local[OUTPUT_SLOTS[0]..]));
    for (level, &slot) in OUTPUT_SLOTS.iter().enumerate() {
        let words = read_words::<8>(&local[slot..]);
        if TSharp(words).base_field() != first.base_field()
            || words[1] & !0xff != 0xc160_0000
            || words[2..]
                != [
                    0x007f_c0ff,
                    0x9010_0204 | (level as u32 * 0x11000),
                    0,
                    0x0070_0090,
                    0,
                    0,
                ]
        {
            return Err(format!(
                "depth-pyramid output mip {level} differs from the shared R32_FLOAT layout"
            ));
        }
    }
    let layout = image_layout(first, 10)?;
    if layout.total_size != OUTPUT_ALLOCATION_BYTES {
        return Err("depth-pyramid guest output allocation size differs from capture".into());
    }
    let output = range(
        first.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    let mut mips = Vec::with_capacity(4);
    for (level, mip) in layout.mips[..4].iter().enumerate() {
        let [w, h] = OUTPUT_EXTENT.map(|size| size >> level);
        if mip.in_tail
            || (mip.width, mip.height, mip.pitch, mip.rows_padded) != (w, h, w, h)
            || mip.size != u64::from(w) * u64::from(h) * 4
        {
            return Err(format!(
                "depth-pyramid output level {level} is not a complete padded-free mip"
            ));
        }
        let start = output.start + mip.offset;
        mips.push(MipView {
            level: level as u32,
            extent: [w, h],
            data: start..start + mip.size,
        });
    }
    Ok((output, mips.try_into().unwrap(), layout))
}

fn plan(request: &Request, shader: &[u8], inputs: Inputs<'_>) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0105, 0x990, 0]
        || request.user_data[4..] != USER_SCALES
    {
        return Err("depth-pyramid requires the measured wave64 cfc1 launch".into());
    }
    let lowered = lower_cfc1(shader)?;
    let global_srt = span(
        inputs.global_srt,
        pointer(&request.user_data),
        GLOBAL_SRT_BYTES,
        8,
    )?;
    let local_srt = span(
        inputs.local_srt,
        pointer(&request.user_data[2..]),
        LOCAL_SRT_BYTES,
        8,
    )?;
    let global_constants = constants(
        inputs.global_srt,
        inputs.global_constants,
        &GLOBAL_CONSTANTS,
    )?;
    let local_constants = constants(inputs.local_srt, inputs.local_constants, &[LOCAL_CONSTANTS])?;
    let (global_image, global_mip) = global_view(read_words(&inputs.global_srt.bytes[0x10..]))?;
    let (depth, depth_metadata) = depth_view(read_words(&inputs.local_srt.bytes[0x10..]))?;
    let (output, mips, output_layout) = output_layout(inputs.local_srt.bytes)?;
    let ranges = [
        &global_srt,
        &local_srt,
        &global_constants,
        &local_constants,
        &global_image,
        &depth,
        &depth_metadata,
        &output,
    ];
    for (index, left) in ranges.iter().enumerate() {
        if ranges[index + 1..]
            .iter()
            .any(|right| left.start < right.end && right.start < left.end)
        {
            return Err(
                "depth-pyramid descriptors, snapshots, or image allocations overlap".into(),
            );
        }
    }
    let views = Views {
        global_image,
        global_mip,
        depth,
        depth_metadata,
        output,
        mips,
    };
    Ok(Plan {
        views,
        output_layout,
        lowered,
    })
}

/// Preflight exact shader, dispatch and descriptors before any GPU or guest publication.
pub fn validate(request: &Request, shader: &[u8], inputs: Inputs<'_>) -> Result<Views, String> {
    Ok(plan(request, shader, inputs)?.views)
}

struct NativeImage<'d> {
    buffer: Buffer<'d>,
    payload_bytes: usize,
    row_bytes: usize,
    pitch_bytes: usize,
    descriptor: [u32; 8],
}

impl<'d> NativeImage<'d> {
    fn new(
        device: &'d Device,
        [width, height]: [u32; 2],
        source: Option<&[u8]>,
    ) -> Result<Self, String> {
        let format = tile::format(R32_FLOAT).ok_or("missing GFX10 R32_FLOAT format")?;
        let layout = tile::Layout::new(&tile::Surface::new_2d(
            tile::LINEAR,
            format,
            width,
            height,
            1,
            1,
        ))?;
        let row_bytes = width as usize * 4;
        let pitch_bytes = layout.mips[0].pitch as usize * 4;
        let payload_bytes = pitch_bytes * height as usize;
        if layout.total_size != payload_bytes as u64
            || pitch_bytes < row_bytes
            || source.is_some_and(|bytes| bytes.len() != row_bytes * height as usize)
        {
            return Err(
                "depth-pyramid native R32_FLOAT linear row layout differs from its texture".into(),
            );
        }
        let mut buffer = device.alloc((payload_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
        range(buffer.va, buffer.size, GUARD_BYTES as u64)?;
        let base = buffer.va + GUARD_BYTES as u64;
        let w = width - 1;
        let h = height - 1;
        let descriptor = [
            (base >> 8) as u32,
            (base >> 40) as u32 | R32_FLOAT << 20 | (w & 3) << 30,
            1 << 31 | h << 14 | w >> 2,
            9 << 28 | SELECT_R,
            0,
            4 << 20,
            0,
            0,
        ];
        buffer.try_dwords()?.fill(UNWRITTEN);
        if let Some(src) = source {
            let payload = &mut buffer.try_bytes()?[GUARD_BYTES..GUARD_BYTES + payload_bytes];
            for (row, input) in payload
                .chunks_exact_mut(pitch_bytes)
                .zip(src.chunks_exact(row_bytes))
            {
                row[..row_bytes].copy_from_slice(input);
            }
        }
        Ok(Self {
            buffer,
            payload_bytes,
            row_bytes,
            pitch_bytes,
            descriptor,
        })
    }

    fn checked_payload(&mut self) -> Result<&[u8], String> {
        let words = self.buffer.try_dwords()?;
        let end = (GUARD_BYTES + self.payload_bytes) / 4;
        if words[..GUARD_BYTES / 4]
            .iter()
            .chain(&words[end..])
            .any(|&word| word != UNWRITTEN)
        {
            return Err("native depth-pyramid image guard changed".into());
        }
        Ok(&self.buffer.try_bytes()?[GUARD_BYTES..GUARD_BYTES + self.payload_bytes])
    }
    fn checked_rows(&mut self) -> Result<Vec<u8>, String> {
        let [row_bytes, pitch_bytes] = [self.row_bytes, self.pitch_bytes];
        let payload = self.checked_payload()?;
        let mut linear = Vec::with_capacity(payload.len() / pitch_bytes * row_bytes);
        for row in payload.chunks_exact(pitch_bytes) {
            if row[row_bytes..]
                .chunks_exact(4)
                .any(|word| word != UNWRITTEN.to_le_bytes())
            {
                return Err("native depth-pyramid linear row padding changed".into());
            }
            linear.extend_from_slice(&row[..row_bytes]);
        }
        Ok(linear)
    }
}

fn finite_r32(data: &[u8]) -> bool {
    data.chunks_exact(4)
        .all(|word| f32::from_le_bytes(word.try_into().unwrap()).is_finite())
}

fn normalized_depth(data: &[u8]) -> bool {
    data.chunks_exact(4)
        .all(|word| (0.0..=1.0).contains(&f32::from_bits(read_words::<1>(word)[0])))
}

fn patch_constant_binding(root: &mut [u32], address: u64) {
    root[0] = address as u32;
    root[1] = root[1] & !0xffff | (address >> 32) as u32;
}

fn min_reduction(source: &[u8], output: &[u8], [width, height]: [u32; 2]) -> bool {
    let [width, height] = [width as usize, height as usize];
    for y in 0..height {
        for x in 0..width {
            let dst = (y * width + x) * 4;
            let src = (y * width * 4 + x * 2) * 4;
            let offsets = [src, src + 4, src + width * 8, src + width * 8 + 4];
            let expected = offsets
                .into_iter()
                .map(|i| f32::from_le_bytes(source[i..i + 4].try_into().unwrap()))
                .fold(1.0f32, f32::min);
            if f32::from_le_bytes(output[dst..dst + 4].try_into().unwrap()) != expected {
                return false;
            }
        }
    }
    true
}

fn write_mip(layout: &tile::Layout, view: &MipView, input: &[u8], output: &mut [u8]) {
    let mip = &layout.mips[view.level as usize];
    for y in 0..mip.height {
        for x in 0..mip.width {
            let from = (y * mip.width + x) as usize * 4;
            let to = (layout.offset(view.level, x, y, 0) - mip.offset) as usize;
            output[to..to + 4].copy_from_slice(&input[from..from + 4]);
        }
    }
}

/// Run the captured cfc1 shader. Pass the ordered linear global mip and fully resolved logical
/// D32 in tightly packed little-endian rows. The D32 span's address is the original depth base.
/// The caller publishes only the four returned guest mip ranges after successful completion.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    inputs: Inputs<'_>,
    global_r32f: GuestSpan<'_>,
    depth_d32: GuestSpan<'_>,
) -> Result<Vec<MipOutput>, String> {
    let plan = plan(request, shader, inputs)?;
    let global_bytes = (plan.views.global_mip.end - plan.views.global_mip.start) as usize;
    let depth_bytes = (DEPTH_EXTENT[0] * DEPTH_EXTENT[1] * 4) as usize;
    span(global_r32f, plan.views.global_mip.start, global_bytes, 256)?;
    span(depth_d32, plan.views.depth.start, depth_bytes, 0x10000)?;
    // Global R32_FLOAT is projected by the shader and never drives an address or
    // control decision. Only the separately expanded local D32 is normalized already.
    if !finite_r32(global_r32f.bytes) {
        return Err("depth-pyramid requires finite global R32_FLOAT input texels".into());
    }
    if !normalized_depth(depth_d32.bytes) {
        return Err("depth-pyramid requires normalized local D32 input texels".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut global = NativeImage::new(device, GLOBAL_EXTENT, Some(global_r32f.bytes))?;
    let mut depth = NativeImage::new(device, DEPTH_EXTENT, Some(depth_d32.bytes))?;
    let mut outputs = Vec::with_capacity(4);
    for view in &plan.views.mips {
        outputs.push(NativeImage::new(device, view.extent, None)?);
    }
    let mut scalars = device.alloc(4096, DOMAIN_GTT)?;
    let scalar_va = scalars.va;
    range(scalar_va, scalars.size, 16)?;
    let scalar_words = scalars.try_dwords()?;
    scalar_words[..5].copy_from_slice(&read_words::<5>(inputs.global_constants.bytes));
    scalar_words[8..12].copy_from_slice(&read_words::<4>(inputs.local_constants.bytes));

    let mut roots = device.alloc(4096, DOMAIN_GTT)?;
    let root_va = roots.va;
    range(root_va, roots.size, 16)?;
    const LOCAL_ROOT_DWORD: usize = 16;
    let root_words = roots.try_dwords()?;
    root_words[..4].copy_from_slice(&read_words::<4>(inputs.global_srt.bytes));
    root_words[4..12].copy_from_slice(&global.descriptor);
    patch_constant_binding(root_words, scalar_va);
    let local = &mut root_words[LOCAL_ROOT_DWORD..];
    local[..4].copy_from_slice(&read_words::<4>(inputs.local_srt.bytes));
    local[4..12].copy_from_slice(&depth.descriptor);
    patch_constant_binding(local, scalar_va + 32);
    for (&slot, output) in OUTPUT_SLOTS.iter().zip(&outputs) {
        let dword = slot / 4;
        local[dword..dword + 8].copy_from_slice(&output.descriptor);
    }

    let local_va = root_va + (LOCAL_ROOT_DWORD * 4) as u64;
    let mut resident_user_data = request.user_data;
    resident_user_data[..4].copy_from_slice(&[
        root_va as u32,
        (root_va >> 32) as u32,
        local_va as u32,
        (local_va >> 32) as u32,
    ]);
    let mut buffers = vec![&roots, &scalars, &global.buffer, &depth.buffer];
    buffers.extend(outputs.iter().map(|image| &image.buffer));
    submit_depth_dispatch(
        device,
        &ring,
        request,
        &plan.lowered,
        resident_user_data.to_vec(),
        &buffers,
    )?;
    if global.checked_payload()? != global_r32f.bytes || depth.checked_payload()? != depth_d32.bytes
    {
        return Err("native depth-pyramid changed a read-only image".into());
    }
    finish_base_mips(&mut outputs, plan.views.mips, &plan.output_layout)
}

fn finish_base_mips(
    outputs: &mut [NativeImage<'_>],
    mips: [MipView; 4],
    layout: &tile::Layout,
) -> Result<Vec<MipOutput>, String> {
    let linear = outputs
        .iter_mut()
        .map(NativeImage::checked_payload)
        .collect::<Result<Vec<_>, _>>()?;
    let mut result = Vec::with_capacity(4);
    for (index, (view, bytes)) in mips.into_iter().zip(&linear).enumerate() {
        if !normalized_depth(bytes)
            || (index != 0 && !min_reduction(linear[index - 1], bytes, view.extent))
        {
            return Err(format!(
                "native depth-pyramid output mip {index} is incomplete or differs from the minimum reduction"
            ));
        }
        let mut tiled_bytes = vec![0; bytes.len()];
        write_mip(layout, &view, bytes, &mut tiled_bytes);
        result.push(MipOutput { view, tiled_bytes });
    }
    Ok(result)
}

pub(crate) fn submit_depth_dispatch(
    device: &Device,
    ring: &crate::amdgpu::Ring<'_>,
    request: &Request,
    lowered: &rdna2::Lowered,
    user_data: Vec<u32>,
    buffers: &[&Buffer<'_>],
) -> Result<(), String> {
    let context = device.context()?;
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    range(code.va, code.size, 256)?;
    let code_words = code.try_dwords()?;
    code_words.fill(0xbf9f_0000);
    code_words[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data,
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut bos = vec![&ib, &code];
    bos.extend_from_slice(buffers);
    let completion = context.submit_on_and_wait(ring, &ib, stream.dw.len(), &bos, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native depth-pyramid did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn followup_request(program: FollowupProgram) -> Request {
        let (groups, scales) = match program {
            FollowupProgram::E86d => ([8, 4, 1], [0x3c80_0000, 0x3d00_0000]),
            FollowupProgram::Shader3792 => ([1, 1, 1], [0x3e80_0000, 0x3f00_0000]),
        };
        Request {
            groups,
            threads: THREADS,
            initiator: 0x41,
            rsrc1: 0x402c_00c1,
            rsrc2: 0x98c,
            rsrc3: 0,
            user_data: [0, 0, 0x0100_0000, 0, scales[0], scales[1], 0, 0],
        }
    }

    #[test]
    fn followup_store_bounds_match_all_lanes_and_keep_the_normalized_tail_distinct() {
        for program in [FollowupProgram::E86d, FollowupProgram::Shader3792] {
            let mut request = followup_request(program);
            let bounds = program.bounds(&request).unwrap();
            let expected = match program {
                FollowupProgram::E86d => vec![[64, 32], [32, 16], [16, 8], [8, 4]],
                FollowupProgram::Shader3792 => vec![[4, 2], [2, 1]],
            };
            assert_eq!(
                bounds
                    .iter()
                    .map(|store| store.normalized_extent)
                    .collect::<Vec<_>>(),
                expected
            );
            for (shift, store) in bounds.iter().enumerate() {
                let mask = [0, 9, 27, 63][shift];
                let mut observed = std::collections::BTreeSet::new();
                for gy in 0..request.groups[1] {
                    for gx in 0..request.groups[0] {
                        for lane in 0..64 {
                            if lane & mask == 0 {
                                let x = (gx * 8 + lane % 8) >> shift;
                                let y = (gy * 8 + lane / 8) >> shift;
                                assert!(observed.insert((x, y)));
                            }
                        }
                    }
                }
                let [w, h] = store.dispatched_extent;
                let expected: std::collections::BTreeSet<_> =
                    (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).collect();
                assert_eq!(observed, expected);
                assert_eq!(store.descriptor_offset, OUTPUT_SLOTS[shift]);
            }
            request.user_data[4] ^= 1;
            assert!(program.bounds(&request).is_err());
        }
    }

    #[test]
    #[ignore = "requires existing private e86d and 3792 compute captures"]
    fn lowers_both_measured_followups_without_rewriting_their_instructions() {
        for (program, name, variables, branches) in [
            (FollowupProgram::E86d, "AMD_DIRECT_E86D_SHADER", 8, 3),
            (FollowupProgram::Shader3792, "AMD_DIRECT_3792_SHADER", 7, 1),
        ] {
            let mut code = std::fs::read(std::env::var_os(name).expect(name)).unwrap();
            let request = followup_request(program);
            let lowered = lower_followup(&request, &code).unwrap();
            assert_eq!(lowered.program, program);
            assert_eq!(lowered.shader.vgprs, variables);
            assert_eq!(lowered.shader.branches, branches);
            assert_eq!(lowered.shader.mads, 0);
            assert_eq!(lowered.source_descriptor_offset, 0x10);
            code[8] ^= 1;
            assert!(lower_followup(&request, &code).is_err());
        }
    }

    #[test]
    fn cfc1_requires_the_full_exact_binary() {
        let other = [0; CFC1_SHADER_BYTES];
        assert!(lower_cfc1(&other).is_err());
        assert!(lower_cfc1(&other[..other.len() - 4]).is_err());
    }

    #[test]
    fn linear_mip_uses_ceil_extents_and_the_physical_mip_zero_offset() {
        let view = [
            0x0001_0000,
            0xc160_0000,
            0x0011_c01f,
            0x9006_0204,
            0,
            0x0070_0060,
            0,
            0,
        ];
        let (allocation, mip) = global_view(view).unwrap();
        assert_eq!(allocation, 0x100_0000..0x100_d900);
        assert_eq!(mip, 0x100_4900..0x100_d900);
        let mut changed = view;
        changed[3] = 0x9000_0204;
        assert!(global_view(changed).is_err());
    }

    #[test]
    fn global_projection_accepts_finite_r32_outside_the_local_depth_range() {
        let source: Vec<_> = [1.0f32, 1369.5537109375, -1.0, f32::MAX]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert!(finite_r32(&source));
        assert!(!normalized_depth(&source));
        for nonfinite in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!finite_r32(&nonfinite.to_le_bytes()));
        }
    }

    #[test]
    fn minimum_reduction_checks_each_two_by_two_footprint() {
        let input: Vec<_> = [0.75f32, 0.4, 0.25, 0.5, 0.125, 0.2, 0.75, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let output: Vec<_> = [0.125f32, 0.25]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert!(min_reduction(&input, &output, [2, 1]));
        assert!(!min_reduction(&input, &[0; 8], [2, 1]));
        assert!(normalized_depth(&input));
        assert!(!normalized_depth(&UNWRITTEN.to_le_bytes()));
    }

    #[test]
    #[ignore = "requires the existing private cfc1 depth-pyramid shader and SRT capture"]
    fn validates_actual_descriptors_and_returns_only_four_complete_mip_ranges() {
        let folder = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_CFC1_CAPTURE").expect("AMD_DIRECT_CFC1_CAPTURE"),
        );
        let read = |name| std::fs::read(folder.join(name)).unwrap();
        let shader = read("CS_cfc1bfc6538b0b05.bin");
        let global_srt = read("depth-reduce-global-srt.bin");
        let local_srt = read("depth-reduce-local-srt.bin");
        let global_scalars = read("depth-reduce-global-scalars.bin");
        let local_scalars = read("depth-reduce-local-scalars.bin");
        let request = Request {
            groups: GROUPS,
            threads: THREADS,
            initiator: 0x41,
            rsrc1: 0x402c_0105,
            rsrc2: 0x990,
            rsrc3: 0,
            user_data: [
                0x0be5_3e10,
                0x10,
                0x4be6_52c0,
                0x10,
                USER_SCALES[0],
                USER_SCALES[1],
                USER_SCALES[2],
                USER_SCALES[3],
            ],
        };
        fn captured(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
            GuestSpan {
                guest_va,
                bytes,
                access: Access::ReadOnly,
            }
        }
        let inputs = Inputs {
            global_srt: captured(0x100be53e10, &global_srt),
            local_srt: captured(0x104be652c0, &local_srt),
            global_constants: captured(0x10508ec900, &global_scalars),
            local_constants: captured(0x104be65370, &local_scalars),
        };
        let views = validate(&request, &shader, inputs).unwrap();
        assert_eq!(views.global_mip, 0x10652bd300..0x10652c6300);
        assert_eq!(views.depth, 0x105ef60000..0x105fe60000);
        assert_eq!(views.depth_metadata, 0x1060220000..0x1060268000);
        for (mip, offset, bytes) in [
            (0, 0xaad00, 0x200000),
            (1, 0x2ad00, 0x80000),
            (2, 0xad00, 0x20000),
            (3, 0x2d00, 0x8000),
        ] {
            let start = views.output.start + offset;
            assert_eq!(views.mips[mip].data, start..start + bytes);
        }
        let mut bad_srt = local_srt.clone();
        bad_srt[0x70] |= 1;
        assert!(
            validate(
                &request,
                &shader,
                Inputs {
                    local_srt: captured(inputs.local_srt.guest_va, &bad_srt),
                    ..inputs
                }
            )
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires the existing private cfc1 depth-pyramid shader capture"]
    fn lowers_the_actual_cfc1_program_with_the_verified_register_count() {
        let path = std::env::var_os("AMD_DIRECT_CFC1_SHADER").expect("AMD_DIRECT_CFC1_SHADER");
        let mut code = std::fs::read(path).unwrap();
        let native = lower_cfc1(&code).unwrap();
        assert_eq!(native.vgprs, 25);
        assert_eq!(native.mads, 19);
        assert_eq!(native.branches, 39);
        assert_eq!(native.image_sample_adjustments, 0);
        code[8] ^= 1;
        assert!(lower_cfc1(&code).is_err());
    }
}
