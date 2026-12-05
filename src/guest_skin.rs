//! Sealed native replay of the captured packed skinning streams.

mod displacement;
mod lit;
mod pose_stream;
mod stream_choices;
mod variants;

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_BYTES: usize = 1704 * 4;
pub const THREADS: [u32; 3] = [32, 1, 1];
pub const INITIATOR: u32 = 0x8041;
pub const RSRC: [u32; 3] = [0x402c_0146, 0x8c, 0];
pub const DISPLACEMENT_SHADER_BYTES: usize = 2940 * 4;
pub const DISPLACEMENT_RSRC: [u32; 3] = [0x402c_01c9, 0x8c, 0];
pub const POSITION_ONLY_SHADER_BYTES: usize = 448 * 4;
pub const POSITION_ONLY_RSRC: [u32; 3] = [0x402c_0103, 0x8c, 0];
const DISPLACEMENT_MAX_GROUPS: u32 = 281;
const PACKED_WEIGHTS_MAX_GROUPS: u32 = 336;
const DIGEST: [u8; 32] = [
    0x83, 0x4d, 0xda, 0x87, 0x30, 0x0f, 0x94, 0x7a, 0x7c, 0xeb, 0x6c, 0x66, 0x9e, 0xf2, 0xe2, 0x99,
    0x27, 0xda, 0x4f, 0x28, 0xbc, 0xce, 0x08, 0x57, 0xa9, 0x9c, 0x3e, 0x5c, 0x6b, 0xaa, 0xf0, 0xd0,
];
const VA_LIMIT: u64 = 1 << 48;
const MAX_GROUPS: u32 = 256;
const MAX_MESH_BYTES: usize = 4 * 1024 * 1024;
const JOB_BYTES: usize = 72;
const PASS_BYTES: usize = 0x280;
const OUT_HEADER_BYTES: usize = 32;
const MATRIX_BYTES: usize = 48;
const MASK_BYTES: usize = 1280;
const FORMATTED: u32 = 0x0000_5204;
const U16_UINT: u32 = 0x0000_b204;
const RAW: u32 = 0x3000_5004;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc: [u32; 3],
    pub user_data: [u32; 6],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    Base,
    PackedWeights,
    Morph,
    DisabledMorphWithWeights,
    Displacement,
    PositionOnly,
    DormantLit,
    SharedInfluences,
    DormantMorphShared,
    PositionDeltaShared,
}

impl Program {
    fn joint_width(self, job: &[u32; 18]) -> usize {
        match self {
            // 21B8 selects four packed DWORD joint records only at stride 16.
            Self::PositionOnly if job[3] as u8 == 16 => 16,
            Self::Base
            | Self::PackedWeights
            | Self::PositionOnly
            | Self::DormantLit
            | Self::SharedInfluences => 4,
            // 3E63 selects both joint widths from the primary stride. Its
            // 4-byte branch extracts four U8 indices from each DWORD.
            Self::DisabledMorphWithWeights if [job[3] as u8, job[5] as u8] == [4, 4] => 4,
            // 2C06 uses the same joint packing rule for this measured pair.
            Self::Displacement if [job[3] as u8, job[5] as u8] == [4, 4] => 4,
            Self::PositionDeltaShared if job[3] as u8 == 4 => 4,
            Self::Morph
            | Self::DisabledMorphWithWeights
            | Self::Displacement
            | Self::DormantMorphShared
            | Self::PositionDeltaShared => 16,
        }
    }

    fn uses_morph_controls(self) -> bool {
        matches!(
            self,
            Self::Morph | Self::DisabledMorphWithWeights | Self::DormantMorphShared
        )
    }

    fn reads_packed_weights(self, joint_width: usize) -> bool {
        matches!(self, Self::PackedWeights | Self::DisabledMorphWithWeights)
            || (self == Self::Displacement && joint_width == 16)
    }

    fn job_pointer_offset(self) -> u64 {
        match self {
            Self::PositionOnly => 0x18,
            _ => 0x70,
        }
    }
}

/// Immutable dispatch closure produced only by [plan].
pub struct Plan {
    request: Request,
    program: Program,
    output: Range<u64>,
    position_bytes: usize,
    job: [u32; 18],
    mesh: Vec<u8>,
    remap: Vec<u8>,
    matrices: Vec<u8>,
    visibility: Option<Visibility>,
    displacement: Option<displacement::Displacement>,
    pose_stream: Option<pose_stream::PoseStream>,
    delta: Option<Vec<u8>>,
    lowered: &'static rdna2::Lowered,
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }

    /// Owned heap capacity of the sealed plan, excluding shared shader code.
    pub fn retained_heap_bytes(&self) -> usize {
        self.mesh.capacity()
            + self.remap.capacity()
            + self.matrices.capacity()
            + self
                .visibility
                .as_ref()
                .map_or(0, |visibility| visibility.hidden.capacity())
            + self.displacement.as_ref().map_or(0, |displacement| {
                displacement.streams.iter().map(Vec::capacity).sum()
            })
            + self
                .pose_stream
                .as_ref()
                .map_or(0, |pose| pose.views.iter().map(Vec::capacity).sum())
            + self.delta.as_ref().map_or(0, Vec::capacity)
    }

    pub fn vertices(&self) -> u32 {
        self.job[14]
    }

    /// Checks the header and all visibility-dependent records against ordered state.
    pub fn verify_output(&self, before: &[u8], after: &[u8]) -> Result<(), String> {
        let size = (self.output.end - self.output.start) as usize;
        if before.len() != size || after.len() != size {
            return Err("skin output verification needs both complete chunk snapshots".into());
        }
        let header = dwords::<8>(after);
        if header != [self.vertices(), 0xdead_beef, 0, 0, 0, 0, 0, 0] {
            return Err("native skin output header differs from the audited shader".into());
        }
        let Some(visibility) = &self.visibility else {
            return Ok(());
        };
        let width = self.position_bytes;
        let secondary = OUT_HEADER_BYTES + visibility.hidden.len() * width;
        for (i, &hidden) in visibility.hidden.iter().enumerate() {
            let position = OUT_HEADER_BYTES + i * width;
            let is_hidden = after[position..position + width].iter().all(|&b| b == 0xff);
            if hidden != is_hidden {
                return Err(format!("native skin visibility differs at vertex {i}"));
            }
            if hidden {
                let record = secondary + i * (width + 4);
                let span = record..record + width + 4;
                if before[span.clone()] != after[span] {
                    return Err(format!(
                        "native skin replaced the hidden secondary vertex {i}"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn dwords<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, len: usize, align: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(len as u64).filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if base >= 4096 && len != 0 && base.is_multiple_of(align) => Ok(base..end),
        _ => Err(format!("invalid skin resource range {base:#x}+{len:#x}")),
    }
}

fn overlaps(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}

struct View {
    range: Range<u64>,
    stride: u32,
    count: u32,
}

impl View {
    fn new(
        [lo, hi, count, control]: [u32; 4],
        stride: u32,
        flags: u32,
        name: &str,
    ) -> Result<Self, String> {
        if hi >> 16 != stride || control != flags {
            return Err(format!(
                "skin {name} descriptor differs from its audited format"
            ));
        }
        let size = if flags == RAW {
            u64::from(count)
        } else {
            u64::from(count) * u64::from(stride)
        };
        let len = usize::try_from(size).map_err(|_| "skin descriptor size overflow")?;
        let range = checked_range(
            address(lo, hi & 0xffff),
            len,
            if stride == 2 { 2 } else { 4 },
        )?;
        Ok(Self {
            range,
            stride,
            count,
        })
    }

    fn window(&self, offset: usize, len: usize) -> Result<Range<u64>, String> {
        let base = self
            .range
            .start
            .checked_add(offset as u64)
            .ok_or("skin offset overflow")?;
        let span = checked_range(base, len, 1)?;
        if span.end > self.range.end {
            return Err("skin shader read crosses its descriptor bound".into());
        }
        Ok(span)
    }

    fn element(&self, index: u32, offset: usize, len: usize) -> Result<Range<u64>, String> {
        if index >= self.count
            || offset
                .checked_add(len)
                .is_none_or(|end| end > self.stride as usize)
        {
            return Err("skin shader index crosses its descriptor bound".into());
        }
        let at = u64::from(index) * u64::from(self.stride) + offset as u64;
        self.window(
            usize::try_from(at).map_err(|_| "skin record offset overflow")?,
            len,
        )
    }
}

struct Reads<F> {
    read: F,
    ranges: Vec<Range<u64>>,
    destination: Option<Range<u64>>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reads<F> {
    fn fetch(&mut self, range: Range<u64>, into: &mut [u8]) -> Result<(), String> {
        if self
            .destination
            .as_ref()
            .is_some_and(|out| overlaps(&range, out))
        {
            return Err("skin output aliases a shader input".into());
        }
        debug_assert_eq!(range.end - range.start, into.len() as u64);
        (self.read)(range.start, into)?;
        self.ranges.push(range);
        Ok(())
    }

    fn array<const N: usize>(&mut self, range: Range<u64>) -> Result<[u8; N], String> {
        let mut bytes = [0; N];
        self.fetch(range, &mut bytes)?;
        Ok(bytes)
    }

    fn set_destination(&mut self, output: Range<u64>) -> Result<(), String> {
        if self.ranges.iter().any(|range| overlaps(&output, range)) {
            return Err("skin output aliases its root data".into());
        }
        self.destination = Some(output);
        Ok(())
    }
}

fn lowered(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != DIGEST {
        return Err("skin shader differs from the exact 1e78 capture".into());
    }
    static LOWER: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    LOWER
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| dwords::<1>(word)[0])
                .collect();
            let lowered = rdna2::lower(&words)?;
            rdna2::verify(&words, &lowered)?;
            if (
                lowered.code.len(),
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
            ) != (2616, 55, 303, 65)
                || lowered.pc_relocs != 0
                || lowered.image_sample_adjustments != 0
            {
                return Err(
                    "skin lowering differs from its audited register and control-flow shape".into(),
                );
            }
            Ok(lowered)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Captures only the reachable input windows of the audited program. `read` must
/// supply immutable, ordered guest bytes. The caller verifies effective START=0.
pub fn plan(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let max_groups = match request.rsrc {
        DISPLACEMENT_RSRC => DISPLACEMENT_MAX_GROUPS,
        [variants::PACKED_WEIGHTS_RSRC1, 0x8c, 0] => PACKED_WEIGHTS_MAX_GROUPS,
        lit::RSRC => lit::MAX_GROUPS,
        [variants::POSITION_DELTA_RSRC1, 0x8c, 0] => 53,
        _ => MAX_GROUPS,
    };
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || !(1..=max_groups).contains(&request.groups[0])
        || request.groups[1..] != [1, 1]
    {
        return Err("skin launch differs from the audited wave32 stream".into());
    }
    let (program, lowered) = match request.rsrc {
        RSRC => (Program::Base, lowered(shader)?),
        [variants::PACKED_WEIGHTS_RSRC1, 0x8c, 0] => (
            Program::PackedWeights,
            variants::lower(request, shader)
                .ok_or("skin packed weight shader digest differs")??,
        ),
        [variants::MORPH_RSRC1, 0x8c, 0] => (
            if shader.len() == variants::DORMANT_MORPH_SHARED_BYTES {
                Program::DormantMorphShared
            } else {
                Program::Morph
            },
            variants::lower(request, shader).ok_or("skin morph shader digest differs")??,
        ),
        [variants::MORPH_WEIGHTS_RSRC1, 0x8c, 0] => (
            Program::DisabledMorphWithWeights,
            variants::lower(request, shader)
                .ok_or("skin disabled morph weight shader digest differs")??,
        ),
        DISPLACEMENT_RSRC => (
            Program::Displacement,
            variants::lower(request, shader).ok_or("skin displacement shader digest differs")??,
        ),
        POSITION_ONLY_RSRC => (
            Program::PositionOnly,
            variants::lower(request, shader)
                .ok_or("skin position-only shader digest differs")??,
        ),
        lit::RSRC => (Program::DormantLit, lit::lower(shader)?),
        [variants::POSITION_DELTA_RSRC1, 0x8c, 0] => (
            Program::PositionDeltaShared,
            variants::lower(request, shader)
                .ok_or("skin position delta shader digest differs")??,
        ),
        [variants::SHARED_INFLUENCES_RSRC1, 0x8c, 0] => (
            Program::SharedInfluences,
            variants::lower(request, shader)
                .ok_or("skin shared-influence shader digest differs")??,
        ),
        _ => return Err("skin shader resource registers differ from the audited profiles".into()),
    };
    let mut reads = Reads {
        read,
        ranges: Vec::new(),
        destination: None,
    };
    let [global_lo, global_hi, pass_lo, pass_hi, local_lo, local_hi] = request.user_data;
    let global_va = address(global_lo, global_hi);
    let pass_va = address(pass_lo, pass_hi);
    let local_va = address(local_lo, local_hi);
    let global = reads.array::<16>(checked_range(
        global_va
            .checked_add(0x20)
            .ok_or("skin global root overflow")?,
        16,
        16,
    )?)?;
    let windows: &[_] = match program {
        Program::PositionOnly => &[0x10..0x20, 0x260..0x280],
        Program::DormantLit
        | Program::SharedInfluences
        | Program::DormantMorphShared
        | Program::PositionDeltaShared => &[0x00..0x20, 0x60..0x70, 0x90..0xa0, 0x260..0x280],
        _ => &[],
    };
    let pass = if !windows.is_empty() {
        checked_range(pass_va, PASS_BYTES, 8)?;
        let mut pass = [0; PASS_BYTES];
        for window in windows {
            let range = checked_range(pass_va + window.start as u64, window.len(), 8)?;
            reads.fetch(range, &mut pass[window.clone()])?;
        }
        pass
    } else {
        reads.array::<PASS_BYTES>(checked_range(pass_va, PASS_BYTES, 8)?)?
    };
    let [job_lo, job_hi] = dwords(
        &reads.array::<8>(checked_range(
            local_va
                .checked_add(program.job_pointer_offset())
                .ok_or("skin local root overflow")?,
            8,
            8,
        )?)?,
    );
    let job_va = address(job_lo, job_hi);
    let mut job = dwords::<18>(&reads.array::<JOB_BYTES>(checked_range(job_va, JOB_BYTES, 4)?)?);
    if program == Program::DormantLit {
        lit::validate_controls(&mut reads, job_va)?;
    }
    let vertices = job[14];
    if vertices == 0 || vertices.div_ceil(32) != request.groups[0] {
        return Err("skin job vertex count differs from the exact workgroup coverage".into());
    }
    let mode = job[13] >> 24;
    let observed_mode = match program {
        Program::PositionOnly => mode == 0x01,
        Program::PositionDeltaShared => matches!(mode, 0x40 | 0x41),
        _ if program.uses_morph_controls() => matches!(mode, 0x40 | 0x41),
        _ => matches!(mode, 0x40 | 0x41 | 0x60 | 0x61),
    };
    if !observed_mode {
        return Err("skin job position layout differs from the audited shader mode".into());
    }
    let position_bytes = if mode & 0x20 != 0 { 12 } else { 8 };
    let vertex_bytes = if program == Program::PositionOnly {
        position_bytes
    } else {
        2 * position_bytes + 4
    };
    let output_bytes = OUT_HEADER_BYTES + vertices as usize * vertex_bytes;
    let output_slot = 0x260 + ((mode & 1) * 16) as usize;
    let output_view = View::new(dwords(&pass[output_slot..]), 1, RAW, "output")?;
    let output = output_view.window(((job[13] & 0x00ff_ffff) * 16) as usize, output_bytes)?;
    if !output.start.is_multiple_of(16) {
        return Err("skin output chunk is not aligned to sixteen bytes".into());
    }
    reads.set_destination(output.clone())?;
    let table = View::new(dwords(&global), 16, FORMATTED, "global table")?;
    if job[16..18].iter().any(|&slot| slot > u32::MAX >> 4) {
        return Err("skin descriptor slot would wrap its scalar offset".into());
    }
    let mesh_view = View::new(
        dwords(&reads.array::<16>(table.element(job[16], 0, 16)?)?),
        1,
        RAW,
        "mesh",
    )?;
    let remap_view = View::new(
        dwords(&reads.array::<16>(table.element(job[17], 0, 16)?)?),
        2,
        U16_UINT,
        "joint remap",
    )?;
    let (mesh, stream_offsets) =
        capture_mesh(&mut reads, &mesh_view, &job, vertices as usize, program)?;
    let pose_stream = if program == Program::DormantMorphShared {
        stream_choices::validate_dormant_pose(&mut reads, local_va)?;
        None
    } else if program.uses_morph_controls() {
        let joint_width = program.joint_width(&job);
        if joint_width == 16 {
            let start = stream_offsets[3];
            let end = start + vertices as usize * joint_width;
            pose_stream::capture(&mut reads, local_va, &mesh[start..end])?
        } else {
            variants::validate_compact_pose_reads(&mut reads, local_va)?;
            None
        }
    } else {
        None
    };
    let delta = if program == Program::PositionDeltaShared {
        let first = stream_offsets[3];
        let joint_width = program.joint_width(&job);
        Some(stream_choices::capture_delta(
            &mut reads,
            local_va,
            joint_width,
            &mesh[first..first + vertices as usize * joint_width],
        )?)
    } else {
        None
    };
    let displacement = if program == Program::Displacement {
        let start = stream_offsets[3];
        let end = start + vertices as usize * program.joint_width(&job);
        Some(displacement::capture(
            &mut reads,
            local_va,
            job_va,
            program.joint_width(&job),
            &mesh[start..end],
        )?)
    } else {
        None
    };
    let palettes = View::new(dwords(&pass[0x10..]), 48, FORMATTED, "bone matrix")?;
    let (remap, matrices, previous_base) = capture_matrices(
        &mut reads,
        &remap_view,
        &palettes,
        &job,
        &stream_offsets,
        &mesh,
        program,
    )?;
    let visibility = (program != Program::PositionOnly)
        .then(|| capture_visibility(&mut reads, &pass, &job, stream_offsets[2], &mesh))
        .transpose()?;

    // Each digest-proved bias only affects its associated descriptor index. Native
    // records preserve the original values and relative offsets of every read.
    job[10] = 0;
    job[11] = previous_base;
    job[12] = 0;
    job[13] = (job[13] & 0xff00_0000) | (GUARD_BYTES / 16) as u32;
    job[15] = 0;
    job[16] = 0;
    job[17] = 1;
    Ok(Plan {
        request: *request,
        program,
        output,
        position_bytes,
        job,
        mesh,
        remap,
        matrices,
        visibility,
        displacement,
        pose_stream,
        delta,
        lowered,
    })
}

fn capture_mesh<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    mesh_view: &View,
    job: &[u32; 18],
    vertices: usize,
    program: Program,
) -> Result<(Vec<u8>, [usize; 8]), String> {
    let joint_width = program.joint_width(job);
    let weights = if program.reads_packed_weights(joint_width) {
        16
    } else {
        0
    };
    if program == Program::Displacement && joint_width == 4 && job[7] != 0 {
        return Err(
            "skin byte-joint displacement has an unexpected auxiliary weight stream".into(),
        );
    }
    let widths = match program {
        Program::PositionOnly => [8, 0, 0, joint_width, 4, 0, 0, 0],
        Program::SharedInfluences | Program::DormantMorphShared | Program::PositionDeltaShared => {
            [8, 4, 4, joint_width, 4, 0, 0, 0]
        }
        _ => [8, 4, 4, joint_width, 4, joint_width, 4, weights],
    };
    let offsets = std::array::from_fn(|i| (job[i] >> 8) as usize);
    let mut windows = vec![0x60..0x7c];
    for (i, &width) in widths.iter().enumerate() {
        if width == 0 || (i == 2 && job[i] == 0) {
            continue;
        }
        let stride = job[i] as u8 as usize;
        if stride != width || !offsets[i].is_multiple_of(4) {
            return Err(format!(
                "skin mesh stream +{:#04x} does not match its measured stride",
                i * 4
            ));
        }
        // Packed weights include the raw word plus formatted loads at +4,
        // +8 and +12, so the final lane always needs sixteen readable bytes.
        let end = offsets[i] + (vertices - 1) * stride + width;
        windows.push(offsets[i]..end);
    }
    let len = windows.iter().map(|window| window.end).max().unwrap();
    if len > MAX_MESH_BYTES {
        return Err("skin mesh windows exceed the bounded native staging size".into());
    }
    let mut mesh = vec![0; len];
    for window in windows {
        let range = mesh_view.window(window.start, window.len())?;
        reads.fetch(range, &mut mesh[window])?;
    }
    Ok((mesh, offsets))
}

fn capture_matrices<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    remap_view: &View,
    palette: &View,
    job: &[u32; 18],
    offsets: &[usize; 8],
    mesh: &[u8],
    program: Program,
) -> Result<(Vec<u8>, Vec<u8>, u32), String> {
    let joint_width = program.joint_width(job);
    let size = job[14] as usize * joint_width;
    let mut ids = BTreeSet::new();
    let joint_slots: &[usize] = if matches!(
        program,
        Program::PositionOnly
            | Program::SharedInfluences
            | Program::DormantMorphShared
            | Program::PositionDeltaShared
    ) {
        &[3]
    } else {
        &[3, 5]
    };
    for &slot in joint_slots {
        let offset = offsets[slot];
        let stream = &mesh[offset..offset + size];
        if joint_width == 16 {
            ids.extend(
                stream
                    .chunks_exact(4)
                    .map(|word| dwords::<1>(word)[0] & 0xfff),
            );
        } else {
            ids.extend(stream.iter().map(|&id| u32::from(id)));
        }
    }
    let mut remap = vec![0; 2 * (*ids.last().unwrap() as usize + 1)];
    let mut bones = BTreeSet::new();
    for id in ids {
        let index = job[12]
            .checked_add(id)
            .ok_or("skin joint remap index overflow")?;
        let bytes = reads.array::<2>(remap_view.element(index, 0, 2)?)?;
        let at = id as usize * 2;
        remap[at..at + 2].copy_from_slice(&bytes);
        bones.insert(u32::from(u16::from_le_bytes(bytes) & 0xfff));
    }
    let records = *bones.last().unwrap() + 1;
    let guest_bases = if program == Program::PositionOnly {
        &job[10..11]
    } else {
        &job[10..12]
    };
    let mut matrices = vec![0; guest_bases.len() * records as usize * MATRIX_BYTES];
    for (i, &guest_base) in guest_bases.iter().enumerate() {
        for &bone in &bones {
            let index = guest_base
                .checked_add(bone)
                .ok_or("skin palette index overflow")?;
            let range = palette.element(index, 0, MATRIX_BYTES)?;
            let at = (i * records as usize + bone as usize) * MATRIX_BYTES;
            reads.fetch(range, &mut matrices[at..at + MATRIX_BYTES])?;
        }
    }
    Ok((remap, matrices, records))
}

struct Visibility {
    hidden: Vec<bool>,
    metadata: [u8; 48],
    entity: [u8; 0x1a0],
    masks: [u8; MASK_BYTES],
}

fn capture_visibility<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    pass: &[u8; PASS_BYTES],
    job: &[u32; 18],
    selectors: usize,
    mesh: &[u8],
) -> Result<Visibility, String> {
    let metadata_view = View::new(dwords(&pass[0x90..]), 48, FORMATTED, "visibility metadata")?;
    if job[15] > (u32::MAX - 0x1c) / 48 {
        return Err("skin visibility metadata byte offset would wrap".into());
    }
    let record = u32::from_le_bytes(reads.array::<4>(metadata_view.element(job[15], 0x1c, 4)?)?);
    let entity_view = View::new(dwords(pass), 0x1a0, FORMATTED, "visibility entity")?;
    let control =
        u32::from_le_bytes(reads.array::<4>(entity_view.element(record >> 16, 0xa0, 4)?)?);
    let mut visibility = Visibility {
        hidden: vec![false; job[14] as usize],
        metadata: [0; 48],
        entity: [0; 0x1a0],
        masks: [0; MASK_BYTES],
    };
    // Remap both uniform indices to record zero. Preserve the signed disable bit.
    visibility.metadata[0x1c..0x20].copy_from_slice(&(record & 0xffff).to_le_bytes());
    visibility.entity[0xa0..0xa4].copy_from_slice(&(control & 0x8000_0000).to_le_bytes());
    if control as i32 >= 0 && job[2] != 0 {
        let mask_view = View::new(
            dwords(&pass[0x60..]),
            MASK_BYTES as u32,
            FORMATTED,
            "visibility mask",
        )?;
        for (channel, &slot) in job[8..10].iter().enumerate() {
            if slot == u32::MAX {
                continue;
            }
            if slot > 19 {
                return Err("skin visibility mask selector is outside its declared channel".into());
            }
            let start = channel * 640 + slot as usize * 32;
            let mask = &mut visibility.masks[start..start + 32];
            reads.fetch(mask_view.element(control, start, mask.len())?, mask)?;
            for (i, hidden) in visibility.hidden.iter_mut().enumerate() {
                let selector = mesh[selectors + i * 4 + channel];
                if let Some(bit) = selector.checked_sub(1) {
                    *hidden |= mask[usize::from(bit >> 3)] & (1 << (bit & 7)) != 0;
                }
            }
        }
    }
    Ok(visibility)
}

fn append(staging: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let offset = staging.len().next_multiple_of(16);
    staging.resize(offset, 0);
    staging.extend_from_slice(bytes);
    offset
}

fn put_words(staging: &mut [u8], offset: usize, words: &[u32]) {
    for (out, word) in staging[offset..].chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
}

fn base_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn descriptor(va: u64, stride: u32, count: usize, flags: u32) -> [u32; 4] {
    let [lo, hi] = base_words(va);
    [lo, hi | (stride << 16), count as u32, flags]
}

/// Executes the sealed closure on the Raphael compute ring. The output snapshot
/// is the current ordered guest preimage, including records hidden by visibility.
pub fn execute(
    device: &Device,
    plan: &Plan,
    ordered_output_preimage: GuestSpan<'_>,
) -> Result<Vec<u8>, String> {
    let bytes = (plan.output.end - plan.output.start) as usize;
    if ordered_output_preimage.access != Access::ReadOnly
        || ordered_output_preimage.guest_va != plan.output.start
        || ordered_output_preimage.bytes.len() != bytes
    {
        return Err("skinning needs the ordered preimage of its exact output chunk".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut output = device.alloc((bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    checked_range(output.va, output.size as usize, 16)?;
    let end = GUARD_BYTES + bytes;
    let storage = output.try_bytes()?;
    storage.fill(GUARD);
    storage[GUARD_BYTES..end].copy_from_slice(ordered_output_preimage.bytes);

    let mut staging = Vec::new();
    let mesh = append(&mut staging, &plan.mesh);
    let remap = append(&mut staging, &plan.remap);
    let matrices = append(&mut staging, &plan.matrices);
    let visibility = plan.visibility.as_ref().map(|visibility| {
        (
            append(&mut staging, &visibility.metadata),
            append(&mut staging, &visibility.entity),
            append(&mut staging, &visibility.masks),
        )
    });
    let job = append(&mut staging, &[0; 0x60]);
    let table = append(&mut staging, &[0; 32]);
    let global = append(&mut staging, &[0; 0x30]);
    let pass = append(&mut staging, &[0; PASS_BYTES]);
    let local = append(&mut staging, &[0; 0x80]);
    let morph_controls = plan.program.uses_morph_controls().then(|| {
        let controls = plan
            .pose_stream
            .as_ref()
            .map_or(&variants::DISABLED_CONTROLS, |pose| &pose.controls);
        append(&mut staging, controls)
    });
    let pose_views = plan.pose_stream.as_ref().map(|pose| {
        pose.views
            .each_ref()
            .map(|view| (append(&mut staging, view), view.len() / 16))
    });
    let displacement = plan.displacement.as_ref().map(|extra| {
        let controls = append(&mut staging, &extra.controls);
        let streams = extra.streams.each_ref().map(|stream| {
            (!stream.is_empty()).then(|| (append(&mut staging, stream), stream.len()))
        });
        (controls, streams, extra.job_control)
    });
    let delta = plan
        .delta
        .as_ref()
        .map(|data| (append(&mut staging, data), data.len()));
    let mut resources = device.alloc(staging.len() as u64, DOMAIN_GTT)?;
    checked_range(resources.va, resources.size as usize, 16)?;
    let relative = |offset| resources.va + offset as u64;
    for (slot, offset, stride, count, flags) in [
        (table, mesh, 1, plan.mesh.len(), RAW),
        (table + 0x10, remap, 2, plan.remap.len() / 2, U16_UINT),
        (global + 0x20, table, 16, 2, FORMATTED),
        (
            pass + 0x10,
            matrices,
            48,
            plan.matrices.len() / MATRIX_BYTES,
            FORMATTED,
        ),
    ] {
        put_words(
            &mut staging,
            slot,
            &descriptor(relative(offset), stride, count, flags),
        );
    }
    if let Some((metadata, entity, masks)) = visibility {
        for (slot, offset, stride) in [
            (pass, entity, 0x1a0),
            (pass + 0x60, masks, MASK_BYTES as u32),
            (pass + 0x90, metadata, 48),
        ] {
            put_words(
                &mut staging,
                slot,
                &descriptor(relative(offset), stride, 1, FORMATTED),
            );
        }
    }
    let output_slot = pass + 0x260 + ((plan.job[13] >> 24 & 1) * 16) as usize;
    put_words(
        &mut staging,
        output_slot,
        &descriptor(output.va, 1, output.size as usize, RAW),
    );
    put_words(&mut staging, job, &plan.job);
    put_words(
        &mut staging,
        local + plan.program.job_pointer_offset() as usize,
        &base_words(relative(job)),
    );
    if let Some(controls) = morph_controls {
        put_words(&mut staging, local + 0x68, &base_words(relative(controls)));
    }
    if let Some(views) = pose_views {
        for (slot, (offset, count)) in [local + 0x10, local + 0x20].into_iter().zip(views) {
            put_words(
                &mut staging,
                slot,
                &descriptor(relative(offset), 16, count, FORMATTED),
            );
        }
    }
    if let Some((controls, streams, job_control)) = displacement {
        put_words(&mut staging, local + 0x78, &base_words(relative(controls)));
        put_words(
            &mut staging,
            job + displacement::JOB_CONTROL_OFFSET,
            &[job_control],
        );
        for (stream, slot) in streams.into_iter().zip(displacement::DESCRIPTOR_OFFSETS) {
            if let Some((offset, length)) = stream {
                put_words(
                    &mut staging,
                    local + slot,
                    &descriptor(relative(offset), 1, length, RAW),
                );
            }
        }
    }
    if let Some((offset, len)) = delta {
        put_words(
            &mut staging,
            local + 0x50,
            &descriptor(relative(offset), 1, len, RAW),
        );
    }
    let user_data = [relative(global), relative(pass), relative(local)]
        .into_iter()
        .flat_map(base_words)
        .collect();
    resources.try_bytes()?[..staging.len()].copy_from_slice(&staging);

    let lowered = plan.lowered;
    let mut program = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(program.va, program.size as usize, 256)?;
    program.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: program.va,
        rsrc1: plan.request.rsrc[0] & !0x3ff | (pm4::rsrc1(lowered.vgprs, true) & 0x3f),
        rsrc2: plan.request.rsrc[1],
        rsrc3: plan.request.rsrc[2],
        threads: THREADS,
        groups: plan.request.groups,
        user_data,
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &program, &output, &resources],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native skin dispatch did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    let storage = output.try_bytes()?;
    if storage[..GUARD_BYTES]
        .iter()
        .chain(&storage[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("native skin dispatch wrote outside its ordered output chunk".into());
    }
    let after = &storage[GUARD_BYTES..end];
    plan.verify_output(ordered_output_preimage.bytes, after)?;
    Ok(after.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_morph_weights_accepts_matching_byte_or_dword_joint_streams() {
        let program = Program::DisabledMorphWithWeights;
        let mut job = [0_u32; 18];
        for (slot, stride) in [(0, 8), (1, 4), (4, 4), (6, 4), (7, 16)] {
            job[slot] = ((slot as u32 + 4) * 0x40) << 8 | stride;
        }
        let view = View::new([0x1000, 1 << 16, 0x400, RAW], 1, RAW, "mesh").unwrap();
        let mut captured = Vec::new();
        for (primary, secondary, accepted) in
            [(4, 4, true), (16, 16, true), (4, 16, false), (16, 4, false)]
        {
            job[3] = 0x020000 | primary;
            job[5] = 0x024000 | secondary;
            captured.clear();
            let mut reads = Reads {
                read: |address, bytes: &mut [u8]| {
                    captured.push((address, bytes.len()));
                    Ok(())
                },
                ranges: Vec::new(),
                destination: None,
            };
            assert_eq!(
                capture_mesh(&mut reads, &view, &job, 2, program).is_ok(),
                accepted
            );
            if accepted {
                assert!(captured.contains(&(0x1200, 2 * primary as usize)));
                assert!(captured.contains(&(0x1240, 2 * secondary as usize)));
            }
        }
    }

    #[test]
    fn packed_weight_stream_needs_all_four_dwords_of_the_last_record() {
        let mut job = [0_u32; 18];
        for (slot, offset, stride) in [
            (0, 0x80, 8),
            (1, 0x90, 4),
            (3, 0xa0, 4),
            (4, 0xb0, 4),
            (5, 0xc0, 4),
            (6, 0xd0, 4),
            (7, 0xe0, 16),
        ] {
            job[slot] = offset << 8 | stride;
        }
        let check = |job: &[u32; 18], capacity| {
            let mut reads = Reads {
                read: |_, bytes: &mut [u8]| {
                    bytes.fill(0x7e);
                    Ok(())
                },
                ranges: Vec::new(),
                destination: None,
            };
            let view = View::new([0x1000, 1 << 16, capacity, RAW], 1, RAW, "mesh").unwrap();
            capture_mesh(&mut reads, &view, job, 2, Program::PackedWeights)
        };
        let (mesh, offsets) = check(&job, 0x100).unwrap();
        assert_eq!(&mesh[offsets[7]..], [0x7e; 32]);
        assert!(check(&job, 0xf4).is_err());
        job[7] = 0xe004;
        assert!(check(&job, 0x100).is_err());
    }
}
