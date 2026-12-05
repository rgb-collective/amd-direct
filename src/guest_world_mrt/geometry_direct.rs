//! Checked resources and retail GFX1036 lowering for the direct five-target NGG geometry stage.

use super::{
    PaletteMeshCheck, PaletteRowSelector, WorldPaletteProfile, WorldPaletteRow,
    geometry::{GeometryInput, GeometryPlan, GeometryTexture},
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_resources::MAX_CAPTURE_BYTES,
    guest_texture::TSharp,
    isa::{self, Format, rdna2},
    tile,
};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock};

const DEBUG_BRANCH: usize = 0x190 / 4;
const LIMIT: u64 = 1 << 48;
const POINTS: u32 = 14;
const MAX_PACKED_BYTES: u64 = 256 * 1024;
const RAW: u32 = 0x3000_5004;
const RECORDS: u32 = 0x5204;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DirectGeometryProfile {
    Standard,
    LegacyPalette,
    Palette,
    Gs16d7,
}

struct ShaderProfile {
    guest_dwords: usize,
    guest_sha: [u8; 32],
    debug_displacement: u16,
    native_dwords: usize,
    native_sha: [u8; 32],
    native_stats: (u32, usize, usize),
}

const STANDARD: ShaderProfile = ShaderProfile {
    guest_dwords: 1680,
    guest_sha: [
        0x60, 0xd5, 0x76, 0xb9, 0x4d, 0x52, 0xab, 0xed, 0xf4, 0x6e, 0x33, 0x17, 0xdf, 0x5b, 0x25,
        0x4c, 0x3a, 0xa3, 0x44, 0x58, 0xd8, 0x7b, 0x8f, 0xc2, 0xcc, 0x62, 0xfa, 0xa4, 0x21, 0xf1,
        0x57, 0xd3,
    ],
    debug_displacement: 0x608,
    native_dwords: 2429,
    native_sha: [
        0x3d, 0x58, 0x70, 0xa9, 0xb7, 0xbf, 0x31, 0x47, 0x5a, 0x95, 0xb4, 0x89, 0x7e, 0x89, 0x81,
        0x93, 0x40, 0xab, 0x1b, 0xc5, 0xd1, 0x9e, 0xf3, 0x89, 0x55, 0x5e, 0x5c, 0xb6, 0x55, 0x9b,
        0xb5, 0xf8,
    ],
    native_stats: (69, 278, 30),
};

const LEGACY_PALETTE: ShaderProfile = ShaderProfile {
    guest_dwords: 1056,
    guest_sha: [
        0xae, 0xf9, 0xb4, 0xaa, 0x64, 0x92, 0x6e, 0xeb, 0x25, 0x64, 0x71, 0x99, 0xb7, 0x7a, 0x34,
        0xfd, 0xd8, 0xc9, 0x91, 0x1e, 0x9b, 0x13, 0xd7, 0x23, 0xdc, 0xb7, 0x5e, 0x12, 0x6a, 0xed,
        0x7a, 0xb9,
    ],
    debug_displacement: 0x399,
    native_dwords: 1550,
    native_sha: [
        0x1e, 0x19, 0xa6, 0xd6, 0xa3, 0xc1, 0x15, 0x15, 0x00, 0x23, 0x66, 0x4c, 0x8a, 0x92, 0x7e,
        0xf0, 0xf5, 0x0d, 0xc3, 0x21, 0xb8, 0xe7, 0xf2, 0xb9, 0xc1, 0x8a, 0x15, 0x8f, 0x86, 0x91,
        0x63, 0x1e,
    ],
    native_stats: (64, 186, 26),
};

const PALETTE: ShaderProfile = ShaderProfile {
    guest_dwords: 1020,
    guest_sha: [
        0x11, 0xd7, 0x61, 0x5d, 0xd4, 0x07, 0x4a, 0x32, 0xd1, 0xbd, 0xef, 0xa5, 0x0d, 0xe7, 0xc4,
        0x32, 0xae, 0x48, 0x18, 0x00, 0x15, 0xf8, 0x47, 0x81, 0x26, 0x53, 0x44, 0xe4, 0xb9, 0x1a,
        0xf7, 0x82,
    ],
    debug_displacement: 0x375,
    native_dwords: 1514,
    native_sha: [
        0x5c, 0x34, 0xa2, 0x5c, 0x59, 0xb4, 0xd1, 0x16, 0xaa, 0xdc, 0xe3, 0x29, 0x2f, 0xe0, 0x58,
        0xe3, 0x86, 0x7f, 0x19, 0xac, 0x19, 0x57, 0xe1, 0xf8, 0x96, 0x34, 0x45, 0x0b, 0x0a, 0x95,
        0x64, 0xf9,
    ],
    native_stats: (57, 182, 23),
};

const GS_16D7: ShaderProfile = ShaderProfile {
    guest_dwords: 1020,
    guest_sha: [
        0x0b, 0x59, 0x4e, 0x27, 0xa3, 0x05, 0x1f, 0x6d, 0x34, 0x9d, 0x77, 0xf7, 0xff, 0xc3, 0xb6,
        0x1e, 0x80, 0x1c, 0x01, 0x96, 0x34, 0xff, 0x38, 0xc5, 0x8b, 0xc0, 0x59, 0x49, 0xe3, 0x44,
        0x26, 0xb3,
    ],
    debug_displacement: 0x376,
    native_dwords: 1515,
    native_sha: [
        0x44, 0x03, 0x63, 0x76, 0x4b, 0xe5, 0x9a, 0x5a, 0x3c, 0x7c, 0xe2, 0x7c, 0x47, 0x1e, 0x84,
        0x50, 0xc9, 0x5e, 0x53, 0x36, 0x67, 0x0e, 0xc1, 0x06, 0xb0, 0xd5, 0x2b, 0xd6, 0xe4, 0x4f,
        0x1b, 0x95,
    ],
    native_stats: (61, 182, 23),
};

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    lower_for_profile(text, DirectGeometryProfile::Standard)
}

pub(super) fn lower_for_profile(
    text: &[u32],
    profile: DirectGeometryProfile,
) -> Result<Vec<u32>, String> {
    static STANDARD_NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static LEGACY_PALETTE_NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static PALETTE_NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    static GS_16D7_NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    let (shader, native) = match profile {
        DirectGeometryProfile::Standard => (&STANDARD, &STANDARD_NATIVE),
        DirectGeometryProfile::LegacyPalette => (&LEGACY_PALETTE, &LEGACY_PALETTE_NATIVE),
        DirectGeometryProfile::Palette => (&PALETTE, &PALETTE_NATIVE),
        DirectGeometryProfile::Gs16d7 => (&GS_16D7, &GS_16D7_NATIVE),
    };
    if !matches_shader(text, shader.guest_dwords, shader.guest_sha) {
        return Err("direct world geometry shader differs from the verified program".into());
    }
    native
        .get_or_init(|| {
            let retail_dwords = DEBUG_BRANCH + 1 + usize::from(shader.debug_displacement);
            let prefix = &text[..retail_dwords];
            let (instructions, decode_error) = isa::decode(prefix);
            if let Some(error) = decode_error {
                return Err(format!(
                    "direct world geometry retail decode failed: {error:?}"
                ));
            }
            if prefix.last() != Some(&0xbf81_0000)
                || prefix[DEBUG_BRANCH] != 0xbf97_0000 | u32::from(shader.debug_displacement)
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("direct world geometry debugger boundary differs".into());
            }
            for &(offset, ref inst) in &instructions {
                if offset == DEBUG_BRANCH {
                    continue;
                }
                match (inst.format, inst.op) {
                    (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09) => {
                        let target = (offset as isize + 1) + prefix[offset] as i16 as isize;
                        if target <= offset as isize
                            || instructions
                                .binary_search_by_key(&(target as usize), |(at, _)| *at)
                                .is_err()
                        {
                            return Err(
                                "direct world geometry branch escapes its retail instructions"
                                    .into(),
                            );
                        }
                    }
                    (Format::Sopp, 0x01) if offset + 1 == retail_dwords => {}
                    (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
                    (Format::Sopp, _)
                    | (Format::Sop1, 0x1f..=0x22)
                    | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                        return Err(
                            "direct world geometry has unexpected retail control flow".into()
                        );
                    }
                    _ => {}
                }
            }
            // CDBG_SYS alone enters the system debugger path. The retail prefix
            // retains all ordinary shader operations and never calls the tail.
            let mut retail = prefix.to_vec();
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let lowered = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &lowered)?;
            if (lowered.vgprs, lowered.mads, lowered.branches) != shader.native_stats
                || lowered.pc_relocs != 0
                || lowered.image_sample_adjustments != 0
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, shader.native_dwords, shader.native_sha)
            {
                return Err(
                    "direct world native geometry differs from verified retail lowering".into(),
                );
            }
            Ok(lowered.code)
        })
        .clone()
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes).filter(|&end| end <= LIMIT);
    match end {
        Some(end) if base >= 4096 && bytes != 0 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err(format!(
            "invalid direct world geometry range {base:#x}+{bytes:#x}"
        )),
    }
}

fn at(base: u64, offset: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if !(4096..LIMIT).contains(&base) {
        return Err("invalid direct world geometry root".into());
    }
    range(
        base.checked_add(offset)
            .ok_or("direct world geometry offset overflow")?,
        bytes,
        alignment,
    )
}

struct Reader<F> {
    read: F,
    inputs: Vec<GeometryInput>,
    captured: usize,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn capture(&mut self, range: Range<u64>, role: &str) -> Result<GeometryInput, String> {
        let size = (range.end - range.start) as usize;
        self.captured = self
            .captured
            .checked_add(size)
            .filter(|&sum| sum <= MAX_CAPTURE_BYTES)
            .ok_or("direct world geometry exceeds the input byte budget")?;
        let mut bytes = vec![0; size];
        (self.read)(range.start, &mut bytes)
            .map_err(|err| format!("direct world geometry {role} {range:#x?}: {err}"))?;
        for previous in &self.inputs {
            let lo = range.start.max(previous.guest_va);
            let hi = range
                .end
                .min(previous.guest_va + previous.bytes.len() as u64);
            if lo < hi
                && bytes[(lo - range.start) as usize..(hi - range.start) as usize]
                    != previous.bytes
                        [(lo - previous.guest_va) as usize..(hi - previous.guest_va) as usize]
            {
                return Err(format!(
                    "direct world geometry {role} disagrees with captured input bytes"
                ));
            }
        }
        Ok(GeometryInput {
            guest_va: range.start,
            bytes,
        })
    }

    fn input(&mut self, range: Range<u64>, role: &str) -> Result<&[u8], String> {
        let captured = self.capture(range, role)?;
        self.inputs.push(captured);
        Ok(&self.inputs.last().unwrap().bytes)
    }

    fn descriptor(
        &mut self,
        root: u64,
        offset: u64,
        stride: u32,
        flags: u32,
        role: &str,
    ) -> Result<View, String> {
        View::checked(
            words(self.input(at(root, offset, 16, 4)?, role)?),
            stride,
            flags,
            role,
        )
    }
}

struct View {
    extent: Range<u64>,
    stride: u32,
    count: u32,
}

impl View {
    fn checked(raw: [u32; 4], stride: u32, flags: u32, role: &str) -> Result<Self, String> {
        let [lo, high_stride, count, controls] = raw;
        if high_stride >> 16 != stride || controls != flags {
            return Err(format!(
                "direct world geometry {role} V# does not match its verified layout"
            ));
        }
        let base = address([lo, high_stride & 0xffff]);
        Ok(Self {
            extent: range(base, u64::from(stride) * u64::from(count), 4)?,
            stride,
            count,
        })
    }

    fn window(&self, offset: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > u64::from(u32::MAX) + 1)
        {
            return Err(
                "direct world geometry descriptor byte offset exceeds the shader domain".into(),
            );
        }
        let span = at(self.extent.start, offset, bytes, alignment)?;
        if span.end > self.extent.end {
            return Err(format!(
                "direct world geometry shader window {span:#x?} exceeds its V#"
            ));
        }
        Ok(span)
    }

    fn record(&self, index: u32, bytes: u64) -> Result<Range<u64>, String> {
        if index >= self.count || bytes > u64::from(self.stride) {
            return Err("direct world geometry shader record exceeds its V#".into());
        }
        self.window(u64::from(index) * u64::from(self.stride), bytes, 4)
    }
}

fn checked_vertices<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    mesh: &View,
) -> Result<BTreeSet<u16>, String> {
    let [header, triangle_capacity] = words(memory.input(mesh.window(0, 8, 4)?, "mesh header")?);
    let cluster_count = header & 0x1ffff;
    if cluster_count != POINTS {
        return Err("direct world geometry points must cover the checked cluster table".into());
    }
    let payload = 12 + u64::from(cluster_count) * 16;
    let mut vertices = BTreeSet::new();
    for id in 0..POINTS {
        let [counts, offsets] = words(memory.input(
            mesh.window(12 + u64::from(id) * 16, 8, 4)?,
            "selected cluster header",
        )?);
        let triangles = 1 + ((counts >> 7) & 127);
        let vertex_count = 1 + (counts & 127);
        let first_triangle = (offsets >> 16) | ((counts << 1) & 0x10000);
        let first_vertex = (offsets & 0xffff) | ((counts << 2) & 0x10000);
        if first_triangle + triangles > triangle_capacity {
            return Err("world geometry triangles exceed the checked primitive payload".into());
        }
        let primitives = mesh.window(
            payload + u64::from(first_triangle) * 4,
            u64::from(triangles) * 4,
            4,
        )?;
        let data = memory.input(primitives, "selected cluster triangles")?;
        for triangle in data.chunks_exact(4).map(|data| words::<1>(data)[0]) {
            if [0, 7, 14]
                .into_iter()
                .any(|shift| (triangle >> shift) & 127 >= vertex_count)
            {
                return Err(
                    "world geometry primitive refers to an unallocated cluster vertex".into(),
                );
            }
        }
        let start = payload + u64::from(triangle_capacity) * 4 + u64::from(first_vertex) * 2;
        let end = start + u64::from(vertex_count) * 2;
        if end > 0x8000_0000 {
            return Err("world geometry vertex indices exceed the shader's 31-bit offset".into());
        }
        let aligned = start & !3;
        let data = memory.input(
            mesh.window(aligned, end.next_multiple_of(4) - aligned, 4)?,
            "selected cluster vertices",
        )?;
        vertices.extend(
            data[(start - aligned) as usize..(end - aligned) as usize]
                .chunks_exact(2)
                .map(|entry| u16::from_le_bytes(entry.try_into().unwrap())),
        );
    }
    Ok(vertices)
}

fn packed_stream(word: u32, vertex: u16, width: usize, bytes: &[u8]) -> Result<&[u8], String> {
    let stride = (word >> 3) & 60;
    let start = ((word >> 7) & !3) + u32::from(vertex) * stride;
    if (stride as usize) < width {
        return Err("world geometry packed stream has an invalid stride".into());
    }
    let start = start as usize;
    bytes
        .get(start..start + width)
        .ok_or_else(|| format!("world geometry packed vertex {vertex} exceeds its stream"))
}

fn finite(data: &[u8]) -> bool {
    data.chunks_exact(4)
        .all(|word| f32::from_bits(words::<1>(word)[0]).is_finite())
}

fn check_image_texels(
    packed: &[u8],
    vertices: &BTreeSet<u16>,
    view: TSharp,
    selector: f32,
) -> Result<(), String> {
    let header = words::<32>(packed);
    let attribute = header[1];
    if [
        header[0], attribute, header[2], header[3], header[6], header[8],
    ]
    .map(|word| word & 15)
        != [2, 6, 1, 8, 6, 12]
        || !selector.is_finite()
        || !(0.0..65536.0).contains(&selector)
        || header[27] > 2
        || ![24, 25, 26, 28, 29, 30]
            .into_iter()
            .all(|i| f32::from_bits(header[i]).is_finite())
        || (header[3] & 15 != 2 && !f32::from_bits(header[31]).is_finite())
    {
        return Err("world geometry packed attribute or quantization control differs from the verified shape".into());
    }
    let width = view.width();
    let fragment = width & 7;
    let rows = width >> (8 - fragment);
    if rows == 0 {
        return Err("world geometry material atlas has no selectable rows".into());
    }
    let row_base = (256 >> fragment) * (selector as u32).min(rows - 1);

    for &vertex in vertices {
        for (slot, width) in [(0, 8), (2, 4), (3, 4), (6, 4)] {
            packed_stream(header[slot], vertex, width, packed)?;
        }
        // The RGBA8 UNORM blue channel is converted back to its byte by
        // multiply by 255, add 0.5 and unsigned truncation.
        let blue = packed_stream(attribute, vertex, 4, packed)?[2];
        if row_base + u32::from(blue) >= width {
            return Err("world geometry material sample leaves its checked 1D image".into());
        }
    }
    Ok(())
}

struct Joints {
    palette: BTreeSet<u32>,
    pose: BTreeSet<u32>,
}

fn checked_joint_reads(packed: &[u8], vertices: &BTreeSet<u16>) -> Result<Joints, String> {
    let stream = words::<32>(packed)[8];
    let mut joints = Joints {
        palette: BTreeSet::new(),
        pose: BTreeSet::new(),
    };
    for &vertex in vertices {
        let lanes = words::<4>(packed_stream(stream, vertex, 16, packed)?);
        joints.palette.extend(lanes.map(|word| word & 0xfff));
        let selector = (lanes[3] >> 20) & 15;
        if lanes[3] >> 24 != 0xb2 || !(1..=4).contains(&selector) {
            continue;
        }
        if selector != 1 {
            return Err("direct world geometry B2 pose selector is outside mode one".into());
        }
        for source in &lanes[..3] {
            let row = (source >> 20)
                .checked_sub(1)
                .ok_or("direct world geometry relative pose index underflows")?;
            joints.pose.insert(row);
        }
    }
    Ok(joints)
}

fn capture_skin(
    memory: &mut Reader<impl FnMut(u64, &mut [u8]) -> Result<(), String>>,
    local: u64,
    scene: u64,
    joints: Joints,
) -> Result<(), String> {
    let controls = memory.descriptor(local, 0, 1, RAW, "skin controls")?;
    let palette_bias: [u32; 2] = words(memory.input(
        controls.window(0x30, 8, 4)?,
        "current and previous palette bases",
    )?);
    let [previous] = words(memory.input(controls.window(0x58, 4, 4)?, "previous-frame mode")?);
    if previous != 1 {
        return Err("direct world geometry requires the verified previous-frame mode".into());
    }
    let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "joint palette")?;
    for bias in palette_bias {
        for &joint in &joints.palette {
            let index = bias
                .checked_add(joint)
                .ok_or("direct world palette index overflows")?;
            memory.input(palette.record(index, 48)?, "selected joint matrix")?;
        }
    }

    let auxiliary = address(words(
        memory.input(at(local, 0x78, 8, 8)?, "auxiliary pose pointer")?,
    ));
    let pose: [u32; 19] =
        words(memory.input(range(auxiliary, 0x4c, 4)?, "auxiliary pose controls")?);
    let current = memory.descriptor(local, 0x40, 16, RECORDS, "current pose table")?;
    let previous = memory.descriptor(local, 0x20, 16, RECORDS, "previous pose table")?;
    if pose[0] == u32::MAX
        || pose[1..4] != [u32::MAX; 3]
        || pose[4..8] != [1.0f32.to_bits(), 0, 0, 0]
        || pose[9..12] != [0; 3]
        || pose[12] != pose[8]
        || pose[13..18] != [0; 5]
        || pose[18] != 1.0f32.to_bits()
        || current.extent != previous.extent
        || current.count != 0x28000
    {
        return Err(
            "direct world geometry requires matching mode-one packed pose controls and views"
                .into(),
        );
    }

    // With identical current and prior V#s, both pose paths read the same row.
    // The separate packed-weight selection groups sixteen relative indices per row.
    let mut rows = BTreeSet::new();
    for relative in joints.pose {
        let row = pose[0]
            .checked_add(relative)
            .ok_or("direct world pose index overflows")?;
        let weight = pose[0]
            .checked_add(pose[8])
            .and_then(|bias| bias.checked_add(relative >> 4))
            .ok_or("direct world pose weight index overflows")?;
        rows.extend([row, weight]);
    }
    for row in rows {
        memory.input(
            current.record(row, 16)?,
            "current and previous pose or packed weight",
        )?;
    }
    Ok(())
}

/// Validate the direct draw, including all reachable mesh, pose and material reads.
pub(super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    point_count: u32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<GeometryPlan, String> {
    validate_direct(text, user, point_count, read, None)
}

struct PaletteChecks<'a> {
    profile: WorldPaletteProfile,
    mesh: &'a mut PaletteMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
}

pub(super) fn validate_palette_geometry<'a>(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    profile: WorldPaletteProfile,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mesh: &'a mut PaletteMeshCheck<'a>,
    row: &'a mut PaletteRowSelector<'a>,
) -> Result<GeometryPlan, String> {
    validate_direct(
        text,
        user,
        points,
        read,
        Some(PaletteChecks { profile, mesh, row }),
    )
}

fn validate_direct(
    text: &[u32],
    user: &[u32; 32],
    point_count: u32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mut checks: Option<PaletteChecks<'_>>,
) -> Result<GeometryPlan, String> {
    if user[10] != 0
        || !(1..=128).contains(&point_count)
        || (checks.is_none() && point_count != POINTS)
    {
        return Err(
            "direct world geometry requires a checked point launch without a cull list".into(),
        );
    }
    let code = match checks.as_ref().map(|checks| checks.profile) {
        None => lower(text)?,
        Some(WorldPaletteProfile::Af1a) => {
            lower_for_profile(text, DirectGeometryProfile::LegacyPalette)?
        }
        Some(WorldPaletteProfile::D65a) => lower_for_profile(text, DirectGeometryProfile::Palette)?,
        Some(WorldPaletteProfile::Gs16d7) => lower_for_profile(text, DirectGeometryProfile::Gs16d7)?,
    };
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let draw = address([user[6], user[7]]);
    for (base, size) in [(global, 0x20), (scene, 0x5a0), (local, 0x80)] {
        range(base, size, 8)?;
    }
    let (mesh_slot, scale_slot, model_slot, frame_slot) = if checks.is_some() {
        (0x20, 0x30, 0x40, 0x50)
    } else {
        (0x30, 0x50, 0x60, 0x70)
    };
    let mesh = memory.descriptor(local, mesh_slot, 1, RAW, "direct mesh")?;
    let vertices = if checks.is_none() {
        Some(checked_vertices(&mut memory, &mesh)?)
    } else {
        None
    };
    let draws_scalars = address(words(
        memory.input(range(draw, 8, 8)?, "draw scalar pointer")?,
    ));
    let [fallback, _, uv_mode] =
        words(memory.input(range(draws_scalars, 12, 4)?, "draw selectors")?).map(f32::from_bits);
    if matches!(
        checks.as_ref().map(|checks| checks.profile),
        Some(WorldPaletteProfile::Af1a)
    ) && !finite(memory.input(at(draws_scalars, 0x5c, 4, 4)?, "additional draw scale")?)
    {
        return Err("world palette draw scale is nonfinite".into());
    }
    let model = memory.descriptor(local, model_slot, 1, RAW, "model matrices")?;
    let scale = memory.descriptor(local, scale_slot, 1, RAW, "scale scalars")?;
    let frame = address(words(
        memory.input(at(local, frame_slot, 8, 8)?, "frame pointer")?,
    ));
    if !finite(memory.input(
        model.window(0, 128, 4)?,
        "current and previous model matrices",
    )?) || !finite(memory.input(scale.window(0x44, 8, 4)?, "scale constants")?)
        || !finite(memory.input(
            at(frame, 0x160, 128, 4)?,
            "current and previous frame matrices",
        )?)
    {
        return Err("world geometry transform contains a nonfinite value".into());
    }

    let object = memory.descriptor(local, 0x10, 1, RAW, "entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "entity records")?;
    let mut entity = words::<1>(memory.input(object.window(0x14, 4, 4)?, "entity row index")?)[0];
    if let Some(checks) = &mut checks {
        entity = (checks.row)(entity, WorldPaletteRow::Entity, entities.count)?;
    }
    let [entity_flags, uv_row] =
        words(memory.input(entities.record(entity, 8)?, "selected entity record")?);
    let fallback_view = memory.descriptor(scene, 0x490, 8, RECORDS, "fallback table")?;
    let fallback_index = match &mut checks {
        Some(checks) => (checks.row)(entity_flags, WorldPaletteRow::Fallback, fallback_view.count)?,
        None => entity_flags & 0xffff,
    };
    let fallback_bits = words::<1>(memory.input(
        fallback_view.record(fallback_index, 4)?,
        "selected fallback scalar",
    )?)[0];
    let fallback_row = f32::from_bits(fallback_bits);
    if !fallback_row.is_finite() || !uv_mode.is_finite() || uv_mode >= 4.0 {
        return Err("world geometry entity or UV selector has undefined conversion".into());
    }
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "UV coefficients")?;
    let uv_selection = match &mut checks {
        Some(checks) => {
            let offset = (checks.row)(
                uv_row,
                WorldPaletteRow::Uv {
                    mode_bits: uv_mode.to_bits(),
                },
                uv.count,
            )?;
            (offset != u32::MAX).then_some(u64::from(offset))
        }
        None if uv_mode >= 0.0 => {
            let row = uv.record(uv_row >> 16, 96)?;
            Some(row.start - uv.extent.start + uv_mode as u64 * 12)
        }
        None => None,
    };
    if let Some(offset) = uv_selection {
        if !finite(memory.input(uv.window(offset, 12, 4)?, "current UV selection")?)
            || !finite(memory.input(uv.window(offset + 48, 12, 4)?, "previous UV selection")?)
        {
            return Err("world geometry selected nonfinite UV coefficients".into());
        }
    }

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "material table")?;
    let mut slot = words::<1>(
        memory.input(
            materials.window(
                u64::from(
                    user[11]
                        .checked_add(8)
                        .ok_or("direct world material offset overflows")?,
                ),
                4,
                4,
            )?,
            "material image index",
        )?,
    )[0];
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "global texture table")?;
    if let Some(checks) = &mut checks {
        slot = (checks.row)(slot, WorldPaletteRow::Material, textures.count)?;
    }
    if textures.count != 131_072 || slot >= (1 << 27) {
        return Err("direct world texture table has an unverified capacity or slot".into());
    }
    let descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "material T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("world geometry requires a verified linear RGBA8 sRGB 1D image".into());
    }
    let packed_words = address([user[8], user[9]]);
    let packed_bytes = (packed_words >> 44) << 4;
    if !(128..=MAX_PACKED_BYTES).contains(&packed_bytes) {
        return Err("world geometry packed stream exceeds its bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed = memory.capture(range(packed_va, packed_bytes, 16)?, "packed vertices")?;
    if let Some(checks) = checks {
        let selector = (checks.row)(
            fallback_bits,
            WorldPaletteRow::Atlas {
                fallback_bits: fallback.to_bits(),
            },
            image.width(),
        )?;
        let controls = memory.descriptor(local, 0, 1, RAW, "skin controls")?;
        let bias = memory
            .input(controls.window(0x30, 8, 4)?, "joint palette bases")?
            .try_into()
            .unwrap();
        let previous = memory
            .input(controls.window(0x58, 4, 4)?, "previous-frame mode")?
            .try_into()
            .unwrap();
        let palette = memory.descriptor(scene, 0x50, 48, RECORDS, "joint palette")?;
        let mesh = memory.capture(mesh.extent, "complete mesh for native palette proof")?;
        let rows = (checks.mesh)(
            checks.profile,
            &mesh.bytes,
            &packed.bytes,
            point_count,
            bias,
            previous,
            palette.count,
            image.width(),
            f32::from_bits(selector),
        )?;
        for row in rows {
            if !finite(memory.input(palette.record(row, 48)?, "selected joint matrix")?) {
                return Err("world palette joint matrix contains a nonfinite value".into());
            }
        }
        memory.inputs.push(mesh);
        memory.inputs.push(packed);
    } else {
        let vertices = vertices.as_ref().unwrap();
        let selector = if fallback_row >= 0.0 {
            fallback_row
        } else {
            fallback
        };
        check_image_texels(&packed.bytes, vertices, image, selector)?;
        let joints = checked_joint_reads(&packed.bytes, vertices)?;
        memory.inputs.push(packed);
        capture_skin(&mut memory, local, scene, joints)?;
    }

    let format =
        tile::format(image.format()).ok_or("world geometry material format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    let source = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "material image",
    )?;
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: source.guest_va,
            bytes: source.bytes,
        }),
    })
}
