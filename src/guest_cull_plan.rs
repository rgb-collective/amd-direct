//! Byte-range proofs for the captured GFX indirect cull dispatches.
//!
//! The caller supplies current ordered guest bytes, after earlier producers and
//! cache dependencies. The sealed plan owns those bytes for fixed-VA staging.

use crate::{guest_texture::TSharp, tile};
use sha2::{Digest, Sha256};
use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    ops::Range,
};

mod c5b4;
pub use c5b4::{
    plan_c5b4, plan_cluster_planes, C5B4_RSRC, C5B4_SHADER_BYTES, C5B4_THREADS,
    CLUSTER_PLANE_SHADER_BYTES,
};

pub const SHADER_BYTES: usize = 1064 * 4;
pub const STATIC_PLANE_SHADER_BYTES: usize = 1140 * 4;
pub const THREADS: [u32; 3] = [64, 1, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC: [u32; 3] = [0x402c_0145, 0x8c, 0];
pub const MAX_GROUPS: u32 = 1024;
const MAX_SNAPSHOT_BYTES: usize = 8 * 1024 * 1024;
const DRAW_STRIDE: u64 = 32;
const STATIC_PLANE_FLAGS: u32 = 0x1800_0020;
const CLIP_PARAMETERS_BYTES: u64 = 0x1c8;
const CLIP_PLANES_OFFSET: usize = 0x104;
const CLIP_PLANE_COUNT_OFFSET: usize = 0x1c4;
const CLIP_PLANE_BYTES: usize = 16;
const JOB_BYTES: u64 = 24;
const TRANSFORM_BYTES: u64 = 48;
const PACKED_TRANSFORM_STRIDE: u64 = 128;
const PACKED_TRANSFORM_GRID_OFFSET: u64 = 0x64;
const OCCLUSION_BYTES: u64 = 0x2a_ad00;
const VA_LIMIT: u64 = 1 << 48;
const DIGEST: [u8; 32] = [
    0x0e, 0x8a, 0xd8, 0x15, 0x56, 0x4b, 0xb8, 0x75, 0xda, 0xaa, 0x5f, 0xf5, 0x7c, 0x4b, 0xfa, 0xd3,
    0x21, 0x09, 0xfd, 0x6e, 0x43, 0xee, 0x17, 0xbe, 0xd0, 0x5e, 0x24, 0x61, 0x6e, 0xb2, 0x9f, 0x85,
];
const STATIC_PLANE_DIGEST: [u8; 32] = [
    0xad, 0x4a, 0x6d, 0x6e, 0x17, 0x86, 0xc9, 0x28, 0x70, 0x2c, 0xbc, 0x1e, 0x60, 0xed, 0xc1, 0xb1,
    0x1f, 0x81, 0x2d, 0x6d, 0x30, 0x19, 0xbd, 0xa8, 0xec, 0xbc, 0x15, 0x3a, 0x7e, 0xab, 0xaf, 0x1a,
];

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc: [u32; 3],
    pub user_data: [u32; 6],
}

#[derive(Debug)]
pub struct Capture {
    range: Range<u64>,
    bytes: Vec<u8>,
}

impl Capture {
    pub fn guest_va(&self) -> u64 {
        self.range.start
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Debug)]
pub struct WriteRange {
    before: Capture,
    writes: Vec<Range<u64>>,
}

impl WriteRange {
    pub fn before(&self) -> &Capture {
        &self.before
    }

    /// Absolute guest byte ranges that this dispatch may change.
    pub fn writes(&self) -> &[Range<u64>] {
        &self.writes
    }
}

#[derive(Debug)]
pub struct Occlusion {
    descriptor: [u32; 8],
    storage: Capture,
}

impl Occlusion {
    pub fn descriptor(&self) -> [u32; 8] {
        self.descriptor
    }

    pub fn storage(&self) -> &Capture {
        &self.storage
    }
}

#[derive(Debug)]
pub struct Bucket {
    counter: Range<u64>,
    list: Range<u64>,
    keys: Vec<u32>,
}

impl Bucket {
    pub fn counter_guest_va(&self) -> u64 {
        self.counter.start
    }

    pub fn list(&self) -> Range<u64> {
        self.list.clone()
    }

    pub fn max_entries(&self) -> u32 {
        self.keys.len() as u32
    }

    /// Sorted possible append values. Duplicate keys from distinct jobs retain multiplicity.
    pub(super) fn keys(&self) -> &[u32] {
        &self.keys
    }
}

#[derive(Debug)]
pub struct CullPlan {
    request: Request,
    extra_user_data: Option<[u32; 2]>,
    shader: Vec<u8>,
    inputs: Vec<Capture>,
    counts: WriteRange,
    list: WriteRange,
    occlusion: Option<Occlusion>,
    buckets: Vec<Bucket>,
}

impl CullPlan {
    pub fn request(&self) -> &Request {
        &self.request
    }

    pub(super) fn extra_user_data(&self) -> Option<[u32; 2]> {
        self.extra_user_data
    }

    pub fn shader(&self) -> &[u8] {
        &self.shader
    }

    pub fn inputs(&self) -> &[Capture] {
        &self.inputs
    }

    pub fn counts(&self) -> &WriteRange {
        &self.counts
    }

    pub fn list(&self) -> &WriteRange {
        &self.list
    }

    pub fn occlusion(&self) -> Option<&Occlusion> {
        self.occlusion.as_ref()
    }

    pub fn buckets(&self) -> &[Bucket] {
        &self.buckets
    }
}

struct BufferView(Range<u64>);

impl BufferView {
    fn exact(
        words: [u32; 4],
        stride: u32,
        records: u32,
        flags: u32,
        align: u64,
        name: &str,
    ) -> Result<Self, String> {
        if words[1] >> 16 != stride || words[2] != records || words[3] != flags {
            return Err(format!("unexpected cull {name} V# shape"));
        }
        let address = pointer(&words[..2]);
        let bytes = u64::from(stride) * u64::from(records);
        Ok(Self(checked_range(address, bytes, align)?))
    }

    fn window(&self, offset: u64, bytes: u64) -> Result<Range<u64>, String> {
        if offset > extent(&self.0) || bytes > extent(&self.0) - offset {
            return Err(format!(
                "cull window {offset:#x}+{bytes:#x} exceeds V# {:#x?}",
                self.0
            ));
        }
        checked_range(self.0.start + offset, bytes, 4)
    }
}

struct Snapshots<F> {
    read: F,
    remaining: usize,
    inputs: Vec<Capture>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Snapshots<F> {
    fn snapshot(&mut self, range: Range<u64>) -> Result<Capture, String> {
        let len = usize::try_from(extent(&range)).map_err(|_| "cull capture size overflows")?;
        if len > self.remaining {
            return Err("cull resource capture exceeds its byte budget".into());
        }
        let mut bytes = vec![0; len];
        (self.read)(range.start, &mut bytes)
            .map_err(|err| format!("cull snapshot {range:#x?}: {err}"))?;
        self.remaining -= len;
        Ok(Capture { range, bytes })
    }

    fn input(&mut self, range: Range<u64>) -> Result<&[u8], String> {
        let capture = self.snapshot(range)?;
        self.inputs.push(capture);
        Ok(&self.inputs.last().unwrap().bytes)
    }
}

fn extent(range: &Range<u64>) -> u64 {
    range.end - range.start
}

fn checked_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if address == 0 || !address.is_multiple_of(alignment) || bytes == 0 {
        return Err(format!(
            "empty or unaligned cull range at {address:#x}+{bytes:#x}"
        ));
    }
    let end = address
        .checked_add(bytes)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or_else(|| format!("invalid cull guest address {address:#x}+{bytes:#x}"))?;
    Ok(address..end)
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|i| word(bytes, offset + 4 * i))
}

fn pointer(words: &[u32]) -> u64 {
    u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn verify_aliases(
    inputs: &mut [Capture],
    counts: &Capture,
    list: &Capture,
    image: &Capture,
) -> Result<(), String> {
    let disjoint = [&counts.range, &list.range, &image.range];
    for (index, range) in disjoint.iter().enumerate() {
        if disjoint[index + 1..]
            .iter()
            .any(|other| overlaps(range, other))
            || inputs.iter().any(|input| overlaps(&input.range, range))
        {
            return Err(
                "cull count, list or occlusion backing aliases another staged resource".into(),
            );
        }
    }

    inputs.sort_unstable_by_key(|input| (input.range.start, input.range.end));
    for (index, input) in inputs.iter().enumerate() {
        for other in inputs[index + 1..]
            .iter()
            .take_while(|other| other.range.start < input.range.end)
        {
            let offset = (other.range.start - input.range.start) as usize;
            let bytes = (input.range.end.min(other.range.end) - other.range.start) as usize;
            if input.bytes[offset..offset + bytes] != other.bytes[..bytes] {
                return Err("overlapping read-only cull snapshots disagree".into());
            }
        }
    }
    Ok(())
}

fn occlusion_view(descriptor: [u32; 8]) -> Result<Range<u64>, String> {
    if descriptor[1] & !0xff != 0xc160_0000
        || descriptor[2..] != [0x007f_c0ff, 0x9019_0204, 0, 0x0070_0090, 0, 0]
    {
        return Err("cull occlusion does not use the measured R32_FLOAT ten-mip view".into());
    }
    let view = TSharp(descriptor);
    let format = tile::format(view.format()).ok_or("cull occlusion image format unavailable")?;
    let layout = tile::Layout::new(&view.surface(format, view.max_mip() + 1, 1)?)?;
    if !tile::same_on_every_gfx10(view.tile_mode()) || layout.total_size != OCCLUSION_BYTES {
        return Err("cull occlusion layout differs from the measured standard GFX10 image".into());
    }
    checked_range(view.base_field(), OCCLUSION_BYTES, 256)
}

struct Mesh {
    storage: BufferView,
    header: u32,
}

impl Mesh {
    fn lane_count(&self) -> u32 {
        self.header & 0x1_ffff
    }
}

#[derive(Default)]
struct SkinTables {
    occupancy: BTreeMap<u64, u32>,
    matrices: BTreeSet<u64>,
}

impl SkinTables {
    fn capture(
        &mut self,
        arena: &BufferView,
        mesh: &Mesh,
        job: &[u32; 6],
        lanes: Range<u32>,
        memory: &mut Snapshots<impl FnMut(u64, &mut [u8]) -> Result<(), String>>,
    ) -> Result<(), String> {
        let occupancy_base = u64::from(job[5] & 0xff_ffff) * 16;
        let matrix_base = u64::from(job[2] & 0xff_ffff) * 16;
        if occupancy_base == 0 || matrix_base == 0 {
            return Err("cull skin branch needs nonzero occupancy and matrix bases".into());
        }
        let bias = (job[2] >> 24) | ((job[5] >> 24) << 8);
        let mut selectors = [0i16; THREADS[0] as usize];
        let selectors = &mut selectors[..(lanes.end - lanes.start) as usize];
        if mesh.header & (1 << 29) != 0 {
            selectors.fill(((mesh.header >> 17) & 0xfff) as i16);
        } else {
            let [prefix_words, selector_bias] = words(memory.input(mesh.storage.window(4, 8)?)?, 0);
            let first_selector = 12
                + u64::from(mesh.lane_count()) * 16
                + u64::from(prefix_words) * 4
                + (u64::from(selector_bias) + u64::from(lanes.start)) * 2;
            // VMEM reads aligned DWORDs before extracting the signed halfword.
            let start = first_selector & !3;
            let end = (first_selector + selectors.len() as u64 * 2 + 3) & !3;
            let packed = memory.input(mesh.storage.window(start, end - start)?)?;
            let lead = (first_selector - start) as usize;
            for (selector, bytes) in selectors.iter_mut().zip(packed[lead..].chunks_exact(2)) {
                *selector = i16::from_le_bytes(bytes.try_into().unwrap());
            }
        }

        // This enumerates read-only residency. The unchanged GPU program computes
        // the selectors, matrix composition, visibility, and output keys at execution.
        for &selector in selectors.iter().filter(|&&selector| selector >= 0) {
            let key = selector as u32 + bias;
            let occupancy_offset = occupancy_base + u64::from((key >> 4) & 0xff) * 4;
            let packed = match self.occupancy.entry(occupancy_offset) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    *entry.insert(word(memory.input(arena.window(occupancy_offset, 4)?)?, 0))
                }
            };
            let bit = 1u32 << (key & 15);
            let mut matrix_index = key & !0xfff;
            if packed & bit != 0 {
                matrix_index |= (packed >> 16) + (packed & (bit - 1)).count_ones() + 1;
            }
            let offset = matrix_base + u64::from(matrix_index) * TRANSFORM_BYTES;
            if self.matrices.insert(offset) {
                memory.input(arena.window(offset, TRANSFORM_BYTES)?)?;
            }
        }
        Ok(())
    }
}

struct BucketBounds {
    base_index: u32,
    keys: Vec<u32>,
}

fn validate_request(request: &Request, flags: u32) -> Result<(), String> {
    if !matches!(request.groups, [1..=MAX_GROUPS, 1, 1])
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || request.rsrc != RSRC
        || request.user_data[1] > 0xffff
        || request.user_data[3] > 0xffff
        || request.user_data[4] != flags
        || request.user_data[5] != 1
    {
        return Err("cull launch differs from the measured transform profile".into());
    }
    Ok(())
}

fn validate_clip_parameters(parameters: &[u8]) -> Result<(), String> {
    let count = word(parameters, CLIP_PLANE_COUNT_OFFSET) as usize;
    let capacity = (CLIP_PLANE_COUNT_OFFSET - CLIP_PLANES_OFFSET) / CLIP_PLANE_BYTES;
    if count > capacity {
        return Err("static cull clip planes exceed the parameter record".into());
    }
    Ok(())
}

/// Proves reachable memory for the exact guest b266 shader and snapshots it before native staging.
///
/// Supply a checked, coherent reader for current guest bytes after preceding command effects.
/// The caller establishes effective start dimensions of zero and supplies the freshly read
/// indirect workgroup counts. The reader must reject unsynchronized or unavailable guest bytes.
pub fn plan_b266(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<CullPlan, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != DIGEST {
        return Err("unknown cull shader".into());
    }
    validate_request(request, DRAW_STRIDE as u32)?;
    prove(request, shader, read)
}

/// Proves ordered inputs and both output buffers for the original CS98C5 shader.
/// Its additional sphere and planes come from the same 456-byte parameter record.
pub fn plan_static_planes(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<CullPlan, String> {
    if shader.len() != STATIC_PLANE_SHADER_BYTES
        || Sha256::digest(shader).as_slice() != STATIC_PLANE_DIGEST
    {
        return Err("unknown static plane cull shader".into());
    }
    validate_request(request, STATIC_PLANE_FLAGS)?;
    prove(request, shader, read)
}

fn prove(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<CullPlan, String> {
    let mut memory = Snapshots {
        read,
        remaining: MAX_SNAPSHOT_BYTES,
        inputs: Vec::new(),
    };
    let global_root = pointer(&request.user_data[..2]);
    let local_root = pointer(&request.user_data[2..4]);
    let global = words::<12>(memory.input(checked_range(global_root, 0x30, 8)?)?, 0);
    let local = words::<24>(memory.input(checked_range(local_root, 0x60, 8)?)?, 0);

    let screen = BufferView::exact(
        local[..4].try_into().unwrap(),
        1,
        288,
        0x3000_5004,
        4,
        "screen",
    )?;
    let parameters = BufferView::exact(
        local[4..8].try_into().unwrap(),
        456,
        1,
        0x5204,
        4,
        "parameters",
    )?;
    let list = BufferView::exact(
        local[16..20].try_into().unwrap(),
        4,
        524_288,
        0x14204,
        4,
        "list",
    )?;
    let counts = BufferView::exact(
        local[20..24].try_into().unwrap(),
        1,
        32_768,
        0x3000_5004,
        4,
        "counters",
    )?;
    let table = BufferView::exact(
        global[8..12].try_into().unwrap(),
        16,
        196_608,
        0x5204,
        16,
        "global table",
    )?;
    let arena_words = words(memory.input(table.window(16, 16)?)?, 0);
    let arena = BufferView::exact(arena_words, 1, 0x0ae0_0000, 0x3000_5004, 4, "job arena")?;
    let plane_cull = request.user_data[4] == STATIC_PLANE_FLAGS;
    let parameter_bytes = if plane_cull {
        CLIP_PARAMETERS_BYTES
    } else {
        0xf4
    };
    let parameters = memory.input(parameters.window(0, parameter_bytes)?)?;
    if plane_cull {
        validate_clip_parameters(parameters)?;
    }
    let offsets = words::<2>(parameters, 0);
    memory.input(screen.window(0x44, 8)?)?;

    let image_descriptor = local[8..16].try_into().unwrap();
    let image_range = occlusion_view(image_descriptor)?;
    let jobs = memory
        .input(arena.window(
            u64::from(offsets[0]),
            u64::from(request.groups[0]) * JOB_BYTES,
        )?)?
        .chunks_exact(JOB_BYTES as usize)
        .map(|job| words::<6>(job, 0))
        .collect::<Vec<_>>();
    let mut meshes = BTreeMap::new();
    let mut transforms = BTreeSet::new();
    let mut packed_transforms = BTreeSet::new();
    let mut skin_tables = SkinTables::default();
    let mut bounds = BTreeMap::new();
    for job in jobs {
        let kind = job[0] >> 24;
        // The measured CS98C5 job's bit 3 picks the direction at parameters +0xdc.
        // Its transform and mesh still use the direct static windows.
        let directional =
            plane_cull && kind == 0xb && job[1] >> 24 == 0 && job[2] == 0 && job[5] == 0;
        let static_transform = (matches!(kind, 6 | 7) || directional) && job[1] >> 30 == 0;
        // 0xe0 encodes 32 DWORDs per transform and selects a separate grid
        // origin word. An empty remap uses the job's high 16-bit selector directly.
        let packed_transform = kind == 7 && job[1] >> 24 == 0xe0 && job[2] == 0;
        let skinned_transform = job[4] >> 30 == 2 && kind == 7 && static_transform;
        if !skinned_transform && (job[4] >> 30 != 0 || !(static_transform || packed_transform)) {
            return Err("cull job enables an unverified branch".into());
        }
        let slot = job[0] & 0xff_ffff;
        let mesh = match meshes.entry(slot) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let descriptor =
                    words::<4>(memory.input(table.window(u64::from(slot) * 16, 16)?)?, 0);
                let storage =
                    BufferView::exact(descriptor, 1, descriptor[2], 0x3000_5004, 4, "mesh")?;
                let header = word(memory.input(storage.window(0, 4)?)?, 0);
                entry.insert(Mesh { storage, header })
            }
        };
        let first = job[3] & 0xffff;
        let end = (first + THREADS[0]).min(mesh.lane_count());
        if first >= end {
            continue;
        }

        // The three lane-dependent VMEM loads jointly span bytes 12 through 27.
        memory.input(
            mesh.storage
                .window(u64::from(first) * 16 + 12, u64::from(end - first) * 16)?,
        )?;
        let transform = u64::from(job[1] & 0xff_ffff);
        if packed_transform {
            let selector = u64::from(job[3] >> 16);
            packed_transforms.insert(transform * 16 + selector * PACKED_TRANSFORM_STRIDE);
        } else {
            transforms.insert(u64::from(offsets[1]) + transform * TRANSFORM_BYTES);
        }
        if skinned_transform {
            skin_tables.capture(&arena, mesh, &job, first..end, &mut memory)?;
        }
        let bucket = (job[4] >> 20) & 0x3ff;
        let base_index = job[4] & 0xf_ffff;
        let bound = bounds.entry(bucket).or_insert(BucketBounds {
            base_index,
            keys: Vec::new(),
        });
        if bound.base_index != base_index {
            return Err(format!("cull bucket {bucket} has inconsistent list bases"));
        }
        let tag = job[3] & 0xffff0000;
        bound.keys.extend((first..end).map(|lane| tag | lane));
    }
    for offset in transforms {
        memory.input(arena.window(offset, TRANSFORM_BYTES)?)?;
    }
    for offset in packed_transforms {
        memory.input(arena.window(offset, TRANSFORM_BYTES)?)?;
        memory.input(arena.window(offset + PACKED_TRANSFORM_GRID_OFFSET, 4)?)?;
    }
    if bounds.is_empty() {
        return Err("cull launch has no active mesh lanes".into());
    }
    let mut buckets = Vec::with_capacity(bounds.len());
    for (bucket, mut bound) in bounds {
        let counter = counts.window(u64::from(bucket) * DRAW_STRIDE, 4)?;
        let out = list.window(u64::from(bound.base_index) * 4, bound.keys.len() as u64 * 4)?;
        bound.keys.sort_unstable();
        buckets.push(Bucket {
            counter,
            list: out,
            keys: bound.keys,
        });
    }
    let count_writes = buckets
        .iter()
        .map(|b| b.counter.clone())
        .collect::<Vec<_>>();
    let mut list_writes = buckets.iter().map(Bucket::list).collect::<Vec<_>>();
    list_writes.sort_unstable_by_key(|r| r.start);
    if list_writes.windows(2).any(|r| overlaps(&r[0], &r[1])) {
        return Err("cull buckets have overlapping possible list writes".into());
    }

    let counts_before = memory.snapshot(counts.0)?;
    for bucket in &buckets {
        let offset = (bucket.counter.start - counts_before.guest_va()) as usize;
        if words::<4>(&counts_before.bytes, offset) != [0, 1, 0, 0] {
            return Err("cull counters were not initialized to the measured draw record".into());
        }
    }
    let list_before = memory.snapshot(list.0.start..list_writes.last().unwrap().end)?;
    let image = memory.snapshot(image_range)?;
    verify_aliases(&mut memory.inputs, &counts_before, &list_before, &image)?;
    Ok(CullPlan {
        request: *request,
        extra_user_data: None,
        shader: shader.to_vec(),
        inputs: memory.inputs,
        counts: WriteRange {
            before: counts_before,
            writes: count_writes,
        },
        list: WriteRange {
            before: list_before,
            writes: list_writes,
        },
        occlusion: Some(Occlusion {
            descriptor: image_descriptor,
            storage: image,
        }),
        buckets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLOBAL: u64 = 0x10_1000_0000;
    const LOCAL: u64 = 0x10_1000_1000;
    const TABLE: u64 = 0x10_1100_0000;
    const ARENA: u64 = 0x10_2000_0000;
    const PARAMETERS: u64 = ARENA + 0x800;
    const SCREEN: u64 = ARENA + 0xa00;
    const MESH_0: u64 = 0x10_3100_0000;
    const MESH_1: u64 = 0x10_3100_2000;
    const LIST: u64 = 0x10_4000_0000;
    const COUNTS: u64 = 0x10_4100_0000;
    const OCCLUSION: u64 = 0x10_5000_0000;
    const JOB_OFFSET: u64 = 0;
    const TRANSFORM_OFFSET: u64 = 0x100;
    const REQUEST: Request = Request {
        groups: [2, 1, 1],
        threads: THREADS,
        initiator: INITIATOR,
        rsrc: RSRC,
        user_data: [
            GLOBAL as u32,
            (GLOBAL >> 32) as u32,
            LOCAL as u32,
            (LOCAL >> 32) as u32,
            DRAW_STRIDE as u32,
            1,
        ],
    };

    fn le(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn vsharp(address: u64, stride: u32, records: u32, flags: u32) -> [u32; 4] {
        [
            address as u32,
            (address >> 32) as u32 | stride << 16,
            records,
            flags,
        ]
    }

    fn fixture() -> BTreeMap<u64, Vec<u8>> {
        let mut memory = BTreeMap::new();
        let mut global = [0u32; 12];
        global[8..].copy_from_slice(&vsharp(TABLE, 16, 196_608, 0x5204));
        memory.insert(GLOBAL, le(&global));
        let mut local = [0; 24];
        local[..4].copy_from_slice(&vsharp(SCREEN, 1, 288, 0x3000_5004));
        local[4..8].copy_from_slice(&vsharp(PARAMETERS, 456, 1, 0x5204));
        local[8..16].copy_from_slice(&[
            (OCCLUSION >> 8) as u32,
            (OCCLUSION >> 40) as u32 | 0xc160_0000,
            0x007f_c0ff,
            0x9019_0204,
            0,
            0x0070_0090,
            0,
            0,
        ]);
        local[16..20].copy_from_slice(&vsharp(LIST, 4, 524_288, 0x14204));
        local[20..].copy_from_slice(&vsharp(COUNTS, 1, 32_768, 0x3000_5004));
        memory.insert(LOCAL, le(&local));
        memory.insert(TABLE + 16, le(&vsharp(ARENA, 1, 0x0ae0_0000, 0x3000_5004)));
        memory.insert(TABLE + 48, le(&vsharp(MESH_0, 1, 204, 0x3000_5004)));
        memory.insert(TABLE + 64, le(&vsharp(MESH_1, 1, 44, 0x3000_5004)));

        let mut parameters = vec![0; 0xf4];
        parameters[..8].copy_from_slice(&le(&[JOB_OFFSET as u32, TRANSFORM_OFFSET as u32]));
        memory.insert(PARAMETERS, parameters);
        memory.insert(SCREEN + 0x44, vec![0; 8]);

        memory.insert(
            ARENA + JOB_OFFSET,
            le(&[
                0x0700_0003,
                1,
                0,
                0,
                0,
                0,
                0x0700_0004,
                2,
                0,
                0,
                0x100010,
                0,
            ]),
        );
        memory.insert(ARENA + TRANSFORM_OFFSET + TRANSFORM_BYTES, vec![0; 48]);
        memory.insert(ARENA + TRANSFORM_OFFSET + 2 * TRANSFORM_BYTES, vec![0; 48]);

        memory.insert(MESH_0, le(&[12]));
        memory.insert(MESH_0 + 12, vec![0; 192]);
        memory.insert(MESH_1, le(&[2]));
        memory.insert(MESH_1 + 12, vec![0; 32]);

        let mut counts = vec![0xa7; 32_768];
        for record in counts.chunks_exact_mut(DRAW_STRIDE as usize) {
            record[..16].copy_from_slice(&le(&[0, 1, 0, 0]));
        }
        memory.insert(COUNTS, counts);
        memory.insert(LIST, vec![0x5c; 72]);
        memory.insert(OCCLUSION, vec![0x12; OCCLUSION_BYTES as usize]);
        memory
    }

    fn check_request(
        request: &Request,
        memory: &BTreeMap<u64, Vec<u8>>,
    ) -> Result<CullPlan, String> {
        prove(request, &[], |address, output| {
            let (&base, span) = memory
                .range(..=address)
                .next_back()
                .ok_or("absent window")?;
            let offset = (address - base) as usize;
            output.copy_from_slice(
                span.get(offset..offset + output.len())
                    .ok_or("incomplete window")?,
            );
            Ok(())
        })
    }

    fn check(memory: &BTreeMap<u64, Vec<u8>>) -> Result<CullPlan, String> {
        check_request(&REQUEST, memory)
    }

    #[test]
    fn static_plane_cull_seals_parameters_and_bounds_the_plane_loop() {
        let mut request = REQUEST;
        request.user_data[4] = STATIC_PLANE_FLAGS;
        let mut memory = fixture();
        assert!(check_request(&request, &memory).is_err());

        let parameters = memory.get_mut(&PARAMETERS).unwrap();
        parameters.resize(0x1c8, 0);
        parameters[CLIP_PLANE_COUNT_OFFSET..].copy_from_slice(&12u32.to_le_bytes());
        let first_job = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        first_job[3] = 0xb;
        assert!(check(&memory).is_err());
        let plan = check_request(&request, &memory).unwrap();
        assert!(plan
            .inputs()
            .iter()
            .any(|capture| { capture.guest_va() == PARAMETERS && capture.bytes().len() == 0x1c8 }));

        memory.get_mut(&PARAMETERS).unwrap()[CLIP_PLANE_COUNT_OFFSET..]
            .copy_from_slice(&13u32.to_le_bytes());
        assert_eq!(
            check_request(&request, &memory).unwrap_err(),
            "static cull clip planes exceed the parameter record"
        );
    }

    #[test]
    fn exact_lanes_bound_two_disjoint_bucket_slices() {
        let plan = check(&fixture()).unwrap();
        assert_eq!(
            plan.counts().writes(),
            &[COUNTS..COUNTS + 4, COUNTS + 32..COUNTS + 36]
        );
        assert_eq!(
            plan.list().writes(),
            &[LIST..LIST + 48, LIST + 64..LIST + 72]
        );
        assert_eq!(plan.buckets()[0].max_entries(), 12);
        assert_eq!(plan.buckets()[1].max_entries(), 2);
        assert_eq!(plan.list().before().bytes(), &[0x5c; 72]);
        assert_eq!(plan.counts().before().bytes()[16], 0xa7);
        assert!(plan
            .inputs()
            .iter()
            .any(|capture| capture.guest_va() == MESH_0 + 12 && capture.bytes().len() == 192));
        assert_eq!(
            plan.occlusion().unwrap().storage().bytes().len(),
            OCCLUSION_BYTES as usize
        );
    }

    #[test]
    fn packed_transform_requires_only_the_matrix_and_grid_word() {
        let mut memory = fixture();
        let jobs = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        jobs[..8].copy_from_slice(&le(&[0x0700_0003, 0xe000_0100]));
        jobs[12..16].copy_from_slice(&le(&[3 << 16]));
        jobs[24..28].copy_from_slice(&le(&[0x0600_0004]));
        let matrix = ARENA + 0x1000 + 3 * PACKED_TRANSFORM_STRIDE;
        let grid = matrix + PACKED_TRANSFORM_GRID_OFFSET;
        memory.insert(matrix, vec![0x37; TRANSFORM_BYTES as usize]);
        memory.insert(grid, le(&[0x8001_0280]));

        let plan = check(&memory).unwrap();
        assert_eq!(plan.buckets()[0].keys()[0], 3 << 16);
        assert_eq!(plan.buckets()[0].max_entries(), 12);
        assert_eq!(plan.buckets()[1].max_entries(), 2);
        assert!(plan
            .inputs()
            .iter()
            .any(|capture| capture.guest_va() == grid));

        memory.remove(&grid);
        assert!(check(&memory).unwrap_err().contains("incomplete window"));

        let jobs = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        jobs[8..12].copy_from_slice(&le(&[0x0100_0000]));
        assert!(check(&memory).unwrap_err().contains("unverified branch"));
    }

    #[test]
    fn skin_selectors_bound_hit_and_fallback_matrices() {
        let mut memory = fixture();
        let jobs = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        jobs[8..12].copy_from_slice(&le(&[0xff00_0300]));
        jobs[16..24].copy_from_slice(&le(&[0x8000_0000, 0x0f00_0400]));
        memory.insert(TABLE + 48, le(&vsharp(MESH_0, 1, 236, 0x3000_5004)));
        memory.insert(MESH_0 + 4, le(&[1, 1]));
        let mut selectors = [0xff; 28];
        selectors[2..6].copy_from_slice(&[1, 0, 2, 0]);
        memory.insert(MESH_0 + 208, selectors.to_vec());
        memory.insert(ARENA + 0x4000, le(&[0x0003_0001]));
        let fallback = ARENA + 0x3000 + 0x1000 * TRANSFORM_BYTES;
        let hit = fallback + 4 * TRANSFORM_BYTES;
        for matrix in [fallback, hit] {
            memory.insert(matrix, vec![0x37; TRANSFORM_BYTES as usize]);
        }

        let plan = check(&memory).unwrap();
        assert_eq!(plan.buckets()[0].max_entries(), 12);
        for address in [fallback, hit, ARENA + 0x4000, MESH_0 + 208] {
            assert!(plan
                .inputs()
                .iter()
                .any(|capture| capture.guest_va() == address));
        }
        memory.remove(&hit);
        assert!(check(&memory).unwrap_err().contains("incomplete window"));

        // An inline selector never reads the packed halfwords or the miss matrix.
        memory.insert(MESH_0, le(&[12 | (1 << 29) | (1 << 17)]));
        memory.remove(&(MESH_0 + 4));
        memory.remove(&(MESH_0 + 208));
        memory.remove(&fallback);
        memory.insert(hit, vec![0x37; TRANSFORM_BYTES as usize]);
        let plan = check(&memory).unwrap();
        assert!(plan
            .inputs()
            .iter()
            .any(|capture| capture.guest_va() == hit));
    }

    #[test]
    fn rejects_unknown_reachability_and_overlapping_bucket_writes() {
        let mut memory = fixture();
        let jobs = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        jobs[16..20].copy_from_slice(&0xc000_0000u32.to_le_bytes());
        assert!(check(&memory).unwrap_err().contains("unverified branch"));

        let mut memory = fixture();
        let jobs = memory.get_mut(&(ARENA + JOB_OFFSET)).unwrap();
        jobs[40..44].copy_from_slice(&0x100004u32.to_le_bytes());
        assert!(check(&memory)
            .unwrap_err()
            .contains("overlapping possible list"));
    }

    #[test]
    fn rejects_missing_lanes_unseeded_counts_and_unverified_code() {
        let mut memory = fixture();
        memory.remove(&(MESH_0 + 12));
        assert!(check(&memory).unwrap_err().contains("incomplete window"));

        let mut memory = fixture();
        memory.get_mut(&COUNTS).unwrap()[0] = 1;
        assert!(check(&memory).unwrap_err().contains("not initialized"));

        let result = plan_b266(&REQUEST, &[0; SHADER_BYTES], |_, _| {
            panic!("unverified shader read memory")
        });
        assert!(result.unwrap_err().contains("unknown cull shader"));
    }

    #[test]
    fn rejects_inconsistent_read_aliases_and_reads_over_writeback() {
        let mut memory = fixture();
        memory.insert(TABLE + 64, le(&vsharp(LIST, 1, 4, 0x3000_5004)));
        memory.get_mut(&LIST).unwrap()[..4].fill(0);
        let err = check(&memory).unwrap_err();
        assert!(err.contains("aliases another staged resource"), "{err}");

        let before = |address| Capture {
            range: address..address + 4,
            bytes: vec![0; 4],
        };
        let mut reads = [before(100), before(102)];
        reads[1].bytes[0] = 1;
        let error =
            verify_aliases(&mut reads, &before(200), &before(300), &before(400)).unwrap_err();
        assert!(error.contains("read-only cull snapshots disagree"));
    }
}
