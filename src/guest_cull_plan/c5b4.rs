//! Ordered memory proof for the authenticated clustered cull programs.

use super::{
    checked_range, occlusion_view, overlaps, pointer, validate_clip_parameters, verify_aliases,
    words, Bucket, BucketBounds, BufferView, CullPlan, Occlusion, Request, Snapshots, WriteRange,
    CLIP_PARAMETERS_BYTES, DRAW_STRIDE, INITIATOR, JOB_BYTES, MAX_GROUPS, MAX_SNAPSHOT_BYTES,
    STATIC_PLANE_FLAGS, TRANSFORM_BYTES,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    ops::Range,
};

pub const C5B4_SHADER_BYTES: usize = 952 * 4;
pub const CLUSTER_PLANE_SHADER_BYTES: usize = 996 * 4;
pub const C5B4_THREADS: [u32; 3] = [128, 1, 1];
pub const C5B4_RSRC: [u32; 3] = [0x402c_0204, 0x0003_8090, 0];
const DIGEST: [u8; 32] = [
    0x51, 0x5b, 0x0b, 0xf9, 0xb8, 0xa0, 0xa0, 0x28, 0xcf, 0xce, 0x63, 0xb8, 0xd8, 0x4b, 0xd1, 0x13,
    0xef, 0x88, 0xc6, 0x2f, 0x13, 0x1e, 0x43, 0xcd, 0x25, 0x8c, 0x27, 0x2c, 0xc6, 0xa8, 0xe5, 0x86,
];
const CLUSTER_PLANE_DIGEST: [u8; 32] = [
    0x21, 0x7e, 0x11, 0x75, 0xff, 0x5d, 0x2e, 0x8d, 0x17, 0x89, 0x14, 0x82, 0x9d, 0xa6, 0x1a, 0x66,
    0xdf, 0x3d, 0xe3, 0x9d, 0x2c, 0x3f, 0x20, 0x94, 0x98, 0xec, 0xb6, 0x6e, 0xf9, 0x9e, 0xa9, 0xad,
];
const MASK24: u32 = 0xff_ffff;
const RAW_VSHARP_FLAGS: u32 = 0x3000_5004;
const MAX_INPUT_SPANS: usize = 4 * MAX_GROUPS as usize + 14;

struct ClusterMesh {
    storage: BufferView,
    cluster_count: u64,
    triangle_count: u64,
}

impl ClusterMesh {
    fn payload(&self) -> u64 {
        12 + 16 * self.cluster_count
    }

    fn vertices<F>(&self, cluster: u32, memory: &mut Snapshots<F>) -> Result<Vec<u16>, String>
    where
        F: FnMut(u64, &mut [u8]) -> Result<(), String>,
    {
        if u64::from(cluster) >= self.cluster_count {
            return Err("c5b4 selector exceeds the mesh cluster table".into());
        }
        let [counts, offsets] = words::<2>(
            memory.input(self.storage.window(12 + 16 * u64::from(cluster), 8)?)?,
            0,
        );
        let vertices = u64::from((counts & 0x7f) + 1);
        let triangles = u64::from(((counts >> 7) & 0x7f) + 1);
        let first_triangle = u64::from((offsets >> 16) | ((counts << 1) & 0x1_0000));
        let first_vertex = u64::from((offsets & 0xffff) | ((counts << 2) & 0x1_0000));
        if first_triangle + triangles > self.triangle_count {
            return Err("c5b4 cluster triangles exceed the mesh triangle table".into());
        }

        // The retail shader reads a full DWORD then selects the required U16 within it.
        // Bit 31 is cleared before the load, so exclude wrap into an unrelated mesh region.
        let vertex_start = self.payload() + 4 * self.triangle_count + 2 * first_vertex;
        let word_start = vertex_start & !3;
        let word_end = (vertex_start + 2 * vertices).next_multiple_of(4);
        if word_end > 0x8000_0000 {
            return Err("c5b4 vertex table exceeds the original masked byte aperture".into());
        }
        let raw_vertices = memory.input(self.storage.window(word_start, word_end - word_start)?)?;
        let skip = (vertex_start - word_start) as usize;
        let vertex_ids = raw_vertices[skip..skip + 2 * vertices as usize]
            .chunks_exact(2)
            .map(|bytes| u16::from_le_bytes(bytes.try_into().unwrap()))
            .collect();

        // The winding path indexes three LDS positions using 7-bit cluster-local indices.
        let triangle_bytes = memory.input(
            self.storage
                .window(self.payload() + 4 * first_triangle, 4 * triangles)?,
        )?;
        for bytes in triangle_bytes.chunks_exact(4) {
            let packed = u32::from_le_bytes(bytes.try_into().unwrap());
            if [0, 7, 14]
                .iter()
                .any(|shift| u64::from((packed >> shift) & 0x7f) >= vertices)
            {
                return Err("c5b4 triangle references a vertex outside its cluster".into());
            }
        }
        Ok(vertex_ids)
    }
}

/// Seal reachable current guest bytes for an authenticated C5B4 indirect cull dispatch.
/// The caller obtains fresh ordered arguments with zero effective starts, and supplies
/// coherent reads after earlier producers, including any skinning that wrote selected positions.
pub fn plan_c5b4(
    request: &Request,
    extra_user_data: [u32; 2],
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<CullPlan, String> {
    if shader.len() != C5B4_SHADER_BYTES || Sha256::digest(shader).as_slice() != DIGEST {
        return Err("unknown c5b4 cull shader".into());
    }
    validate_launch(request, extra_user_data, DRAW_STRIDE as u32)?;
    prove(request, extra_user_data, shader, read)
}

/// Seals the common clustered inputs and the full clip parameter record for CS101E.
pub fn plan_cluster_planes(
    request: &Request,
    extra_user_data: [u32; 2],
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<CullPlan, String> {
    if shader.len() != CLUSTER_PLANE_SHADER_BYTES
        || Sha256::digest(shader).as_slice() != CLUSTER_PLANE_DIGEST
    {
        return Err("unknown clustered plane cull shader".into());
    }
    validate_launch(request, extra_user_data, STATIC_PLANE_FLAGS)?;
    prove(request, extra_user_data, shader, read)
}

fn validate_launch(request: &Request, extra_user_data: [u32; 2], flags: u32) -> Result<(), String> {
    if !matches!(request.groups, [1..=MAX_GROUPS, 1, 1])
        || request.threads != C5B4_THREADS
        || request.initiator != INITIATOR
        || request.rsrc != C5B4_RSRC
        || request.user_data[1] > 0xffff
        || request.user_data[3] > 0xffff
        || request.user_data[4] != flags
        || request.user_data[5] != 1
        || extra_user_data[0] <= 1
        || extra_user_data[1] <= 1
        || extra_user_data[0] == extra_user_data[1]
    {
        return Err("c5b4 launch differs from the measured clustered cull profile".into());
    }
    Ok(())
}

fn prove(
    request: &Request,
    extra_user_data: [u32; 2],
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
        RAW_VSHARP_FLAGS,
        4,
        "c5b4 screen",
    )?;
    let parameters = BufferView::exact(
        local[4..8].try_into().unwrap(),
        456,
        1,
        0x5204,
        4,
        "c5b4 parameters",
    )?;
    let list = BufferView::exact(
        local[16..20].try_into().unwrap(),
        4,
        524_288,
        0x14204,
        4,
        "c5b4 list",
    )?;
    let counts = BufferView::exact(
        local[20..24].try_into().unwrap(),
        1,
        32_768,
        RAW_VSHARP_FLAGS,
        4,
        "c5b4 counters",
    )?;
    let table = BufferView::exact(
        global[8..12].try_into().unwrap(),
        16,
        196_608,
        0x5204,
        16,
        "c5b4 global table",
    )?;
    let arena_words = words(memory.input(table.window(16, 16)?)?, 0);
    let arena = BufferView::exact(
        arena_words,
        1,
        0x0ae0_0000,
        RAW_VSHARP_FLAGS,
        4,
        "c5b4 arena",
    )?;
    let first_position_view = words(
        memory.input(table.window(u64::from(extra_user_data[0]) * 16, 16)?)?,
        0,
    );
    // The shader loads both views even though the measured packed position profile only uses D5.
    BufferView::exact(
        first_position_view,
        1,
        0x0190_0000,
        RAW_VSHARP_FLAGS,
        4,
        "c5b4 position aperture D4",
    )?;
    let second_position_view = words(
        memory.input(table.window(u64::from(extra_user_data[1]) * 16, 16)?)?,
        0,
    );
    let position_view = BufferView::exact(
        second_position_view,
        1,
        0x0320_0000,
        RAW_VSHARP_FLAGS,
        4,
        "c5b4 position aperture D5",
    )?;

    let plane_cull = request.user_data[4] == STATIC_PLANE_FLAGS;
    let parameter_bytes = if plane_cull {
        CLIP_PARAMETERS_BYTES
    } else {
        0x8c
    };
    let parameters = memory.input(parameters.window(0, parameter_bytes)?)?;
    if plane_cull {
        validate_clip_parameters(parameters)?;
    }
    let constants = words::<35>(parameters, 0);
    if constants[3..]
        .iter()
        .any(|&word| !f32::from_bits(word).is_finite())
    {
        return Err("c5b4 projection matrices contain nonfinite coefficients".into());
    }
    let [job_base, transform_base, selector_base] = constants[..3].try_into().unwrap();
    let dimensions = words::<2>(memory.input(screen.window(0x44, 8)?)?, 0);
    if dimensions != [2560.0f32.to_bits(), 1440.0f32.to_bits()] {
        return Err("c5b4 screen differs from the measured depth pyramid projection".into());
    }

    let image_descriptor = local[8..16].try_into().unwrap();
    let image_range = occlusion_view(image_descriptor)?;
    let selectors = memory
        .input(arena.window(u64::from(selector_base), u64::from(request.groups[0]) * 4)?)?
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut jobs = BTreeMap::<u32, [u32; 6]>::new();
    let mut meshes = BTreeMap::new();
    let mut clusters = BTreeMap::new();
    let mut transforms = BTreeSet::new();
    let mut positions = Vec::new();
    let mut bounds = BTreeMap::<u32, BucketBounds>::new();
    for selector in selectors {
        let job_index = selector & 0xffff;
        let cluster = selector >> 16;
        let job = match jobs.entry(job_index) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let offset = u64::from(job_base) + u64::from(job_index) * JOB_BYTES;
                let job = words::<6>(memory.input(arena.window(offset, JOB_BYTES)?)?, 0);
                if job[0] >> 24 != 7
                    || job[1] >> 24 != 0
                    || job[3] >> 24 != 0x41
                    || job[4] >> 30 != 0
                {
                    return Err("c5b4 job enables an unverified culling or position profile".into());
                }
                transforms.insert(u64::from(transform_base) + TRANSFORM_BYTES * u64::from(job[1]));
                *entry.insert(job)
            }
        };
        let slot = job[0] & MASK24;
        let mesh = match meshes.entry(slot) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let descriptor =
                    words::<4>(memory.input(table.window(u64::from(slot) * 16, 16)?)?, 0);
                let storage = BufferView::exact(
                    descriptor,
                    1,
                    descriptor[2],
                    RAW_VSHARP_FLAGS,
                    4,
                    "c5b4 mesh",
                )?;
                let [count, triangles] = words(memory.input(storage.window(0, 8)?)?, 0);
                entry.insert(ClusterMesh {
                    storage,
                    cluster_count: u64::from(count & 0x1_ffff),
                    triangle_count: u64::from(triangles),
                })
            }
        };
        let vertex_ids = match clusters.entry((slot, cluster)) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(mesh.vertices(cluster, &mut memory)?),
        };
        let position_start = 32 + 16 * u64::from(job[3] & MASK24);
        for &vertex in vertex_ids.iter() {
            positions.push(position_view.window(position_start + 8 * u64::from(vertex), 8)?);
        }

        // Only workgroup lane zero reaches the single atomic append. Its value is the
        // selector's cluster ID, and the returned old counter selects the list record.
        let bucket = (job[4] >> 20) & 0x3ff;
        let base_index = job[4] & 0xf_ffff;
        let bound = bounds.entry(bucket).or_insert_with(|| BucketBounds {
            base_index,
            keys: Vec::new(),
        });
        if bound.base_index != base_index {
            return Err(format!("c5b4 bucket {bucket} has inconsistent list bases"));
        }
        bound.keys.push(cluster);
    }
    for offset in transforms {
        let transform = words::<12>(memory.input(arena.window(offset, TRANSFORM_BYTES)?)?, 0);
        if transform
            .iter()
            .any(|&word| !f32::from_bits(word).is_finite())
        {
            return Err("c5b4 transform contains nonfinite coefficients".into());
        }
    }
    capture_positions(&mut memory, positions)?;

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
        .map(|bucket| bucket.counter.clone())
        .collect();
    let mut list_writes = buckets.iter().map(Bucket::list).collect::<Vec<_>>();
    list_writes.sort_unstable_by_key(|range| range.start);
    if list_writes
        .windows(2)
        .any(|pair| overlaps(&pair[0], &pair[1]))
    {
        return Err("c5b4 buckets have overlapping possible list writes".into());
    }
    let counts_before = memory.snapshot(counts.0)?;
    for bucket in &buckets {
        let offset = (bucket.counter.start - counts_before.guest_va()) as usize;
        if words::<4>(counts_before.bytes(), offset) != [0, 1, 0, 0] {
            return Err(
                "c5b4 selected counter was not initialized to the measured draw record".into(),
            );
        }
    }
    let list_end = list_writes
        .last()
        .ok_or("c5b4 cull has no cluster candidates")?
        .end;
    let list_before = memory.snapshot(list.0.start..list_end)?;
    let image = memory.snapshot(image_range)?;
    verify_aliases(&mut memory.inputs, &counts_before, &list_before, &image)?;
    Ok(CullPlan {
        request: *request,
        extra_user_data: Some(extra_user_data),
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

fn capture_positions<F>(
    memory: &mut Snapshots<F>,
    mut ranges: Vec<Range<u64>>,
) -> Result<(), String>
where
    F: FnMut(u64, &mut [u8]) -> Result<(), String>,
{
    // Keep exact coverage when batching the 128 lanes per workgroup. In particular, don't
    // turn an intervening unretired skinning range into an implicitly trusted input.
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    if memory.inputs.len() + merged.len() > MAX_INPUT_SPANS {
        return Err("c5b4 cull exceeds its fixed-address input span budget".into());
    }
    for range in merged {
        memory.input(range)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_proof_reads_the_exact_rounded_vertex_and_triangle_spans() {
        // Cluster one has three vertices at U16 index one and one packed triangle.
        let mut mesh = vec![0u8; 60];
        mesh[28..32].copy_from_slice(&2u32.to_le_bytes());
        mesh[32..36].copy_from_slice(&1u32.to_le_bytes());
        mesh[44..48].copy_from_slice(&(2u32 << 14 | 1 << 7).to_le_bytes());
        mesh[50..56].copy_from_slice(&[3, 0, 6, 0, 10, 0]);
        let layout = ClusterMesh {
            storage: BufferView(0x1000..0x103c),
            cluster_count: 2,
            triangle_count: 1,
        };
        let mut memory = Snapshots {
            read: |address: u64, output: &mut [u8]| {
                let offset = (address - 0x1000) as usize;
                output.copy_from_slice(&mesh[offset..offset + output.len()]);
                Ok(())
            },
            remaining: 100,
            inputs: Vec::new(),
        };
        assert_eq!(layout.vertices(1, &mut memory).unwrap(), [3, 6, 10]);
        let reads: Vec<_> = memory
            .inputs
            .iter()
            .map(|input| input.range.clone())
            .collect();
        assert_eq!(reads, [0x101c..0x1024, 0x1030..0x1038, 0x102c..0x1030]);
        assert!(layout
            .vertices(2, &mut memory)
            .unwrap_err()
            .contains("selector"));

        mesh[44..48].copy_from_slice(&(3u32 << 14).to_le_bytes());
        let mut memory = Snapshots {
            read: |address: u64, output: &mut [u8]| {
                let offset = (address - 0x1000) as usize;
                output.copy_from_slice(&mesh[offset..offset + output.len()]);
                Ok(())
            },
            remaining: 100,
            inputs: Vec::new(),
        };
        assert!(layout
            .vertices(1, &mut memory)
            .unwrap_err()
            .contains("outside its cluster"));
    }

    #[test]
    fn packed_position_coalescing_never_reads_across_holes() {
        let mut reads = Vec::new();
        let mut memory = Snapshots {
            read: |address: u64, output: &mut [u8]| {
                reads.push(address..address + output.len() as u64);
                Ok(())
            },
            remaining: 24,
            inputs: Vec::new(),
        };
        capture_positions(
            &mut memory,
            vec![
                0x1018..0x1020,
                0x1008..0x1010,
                0x1000..0x1008,
                0x1008..0x1010,
            ],
        )
        .unwrap();
        assert_eq!(reads, [0x1000..0x1010, 0x1018..0x1020]);
    }
}
