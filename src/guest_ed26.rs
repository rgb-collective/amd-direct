//! ED26 position-only skinning with checked primary palettes and packed B2 poses.
//! The original program receives compact private buffers with preserved indices.
//!
//! On the eight archived jobs, rebasing preserves all bytes from the original
//! Radeon replay. Compared with the archived KyTy results, seven of 2,016
//! positions differ by one unit in a single packed 24-bit X or Y coordinate.
//! The runtime publishes the native coordinates as computed.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
pub use crate::guest_skin::Request;
use crate::{gfx, isa::rdna2, pm4};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_BYTES: usize = 980 * 4;
pub const RSRC: [u32; 3] = [0x402c_0144, 0x8c, 0];
// Bound the work per dispatch. The ordered job must still cover exactly its
// declared vertices through checked stream, pose, palette, and output views.
pub const MAX_GROUPS: u32 = 256;
const THREADS: [u32; 3] = [32, 1, 1];
const INITIATOR: u32 = 0x8041;
const SHA256: [u8; 32] = [
    0xbd, 0x74, 0xb0, 0xa0, 0x57, 0xbd, 0x63, 0x9f, 0xc5, 0x37, 0x3d, 0x99, 0x55, 0x68, 0xa9, 0xdf,
    0x1b, 0xec, 0xe7, 0x7d, 0x07, 0x50, 0x23, 0x0e, 0x59, 0x37, 0xf5, 0x2b, 0x4f, 0x9f, 0x5a, 0x3a,
];
const VA_LIMIT: u64 = 1 << 48;
const RAW: u32 = 0x3000_5004;
const FORMATTED: u32 = 0x5204;
const U16_UINT: u32 = 0xb204;
const MATRIX_BYTES: usize = 48;
const POSE_BYTES: usize = 16;
const PACKED_JOINT_BYTES: usize = 4;
const WIDE_JOINT_BYTES: usize = 16;
const HEADER_BYTES: usize = 32;
const POSITION_BYTES: usize = 8;
const MAX_MESH_BYTES: usize = 4 * 1024 * 1024;
const GUARD_BYTES: usize = 4096;
const POISON: u8 = 0xa7;
const WAIT: Duration = Duration::from_secs(2);

pub struct Plan {
    request: Request,
    lowered: &'static rdna2::Lowered,
    output: Range<u64>,
    job: [u32; 18],
    aux: [u32; 19],
    mesh: Vec<u8>,
    remap: Vec<u8>,
    matrices: Vec<u8>,
    poses: Vec<u8>,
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
            + self.poses.capacity()
    }

    pub fn vertices(&self) -> u32 {
        self.job[14]
    }

    pub fn verify_output(&self, before: &[u8], after: &[u8]) -> Result<(), String> {
        let bytes = (self.output.end - self.output.start) as usize;
        if before.len() != bytes || after.len() != bytes {
            return Err("ED26 verification needs both complete output snapshots".into());
        }
        if words::<8>(after) != [self.vertices(), 0xdead_beef, 0, 0, 0, 0, 0, 0] {
            return Err("ED26 output header differs from the authenticated program".into());
        }
        Ok(())
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn put_words(out: &mut [u8], values: &[u32]) {
    for (dst, word) in out.chunks_exact_mut(4).zip(values) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn checked(base: u64, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    if base < 4096 || size == 0 || !base.is_multiple_of(alignment) {
        return Err("ED26 resource has an invalid address, length or alignment".into());
    }
    let end = base
        .checked_add(size as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("ED26 resource exceeds 48-bit GPU addressing")?;
    Ok(base..end)
}

fn at(base: u64, offset: usize, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    let address = base
        .checked_add(offset as u64)
        .ok_or("ED26 resource offset overflow")?;
    if base < 4096 {
        return Err("ED26 resource root is invalid".into());
    }
    checked(address, size, alignment)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

struct Reader<F> {
    read: F,
    ranges: Vec<Range<u64>>,
    output: Option<Range<u64>>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn read(&mut self, range: Range<u64>, out: &mut [u8]) -> Result<(), String> {
        if self
            .output
            .as_ref()
            .is_some_and(|output| overlaps(output, &range))
        {
            return Err("ED26 writable output overlaps a shader input".into());
        }
        debug_assert_eq!(range.end - range.start, out.len() as u64);
        (self.read)(range.start, out)?;
        if self.output.is_none() {
            self.ranges.push(range);
        }
        Ok(())
    }

    fn array<const N: usize>(&mut self, range: Range<u64>) -> Result<[u8; N], String> {
        let mut out = [0; N];
        self.read(range, &mut out)?;
        Ok(out)
    }

    fn set_output(&mut self, range: Range<u64>) -> Result<(), String> {
        if self.ranges.iter().any(|input| overlaps(input, &range)) {
            return Err(
                "ED26 writable output overlaps its descriptor roots or scalar inputs".into(),
            );
        }
        self.output = Some(range);
        self.ranges.clear();
        Ok(())
    }
}

struct View {
    data: Range<u64>,
    stride: usize,
    count: u32,
}

impl View {
    fn parse(raw: [u32; 4], stride: usize, flags: u32, role: &str) -> Result<Self, String> {
        let [lo, hi, count, control] = raw;
        if hi >> 16 != stride as u32 || control != flags {
            return Err(format!("ED26 {role} V# differs from the captured layout"));
        }
        let size = (count as usize)
            .checked_mul(stride)
            .ok_or("ED26 V# extent overflow")?;
        let data = checked(
            address([lo, hi & 0xffff]),
            size,
            if stride == 2 { 2 } else { 4 },
        )?;
        Ok(Self {
            data,
            stride,
            count,
        })
    }

    fn window(&self, offset: usize, length: usize) -> Result<Range<u64>, String> {
        let span = at(self.data.start, offset, length, 1)?;
        if span.end > self.data.end {
            return Err("ED26 shader input window exceeds its V#".into());
        }
        Ok(span)
    }

    fn record(&self, index: u32) -> Result<Range<u64>, String> {
        if index >= self.count {
            return Err("ED26 index exceeds its V#".into());
        }
        let offset = (index as usize)
            .checked_mul(self.stride)
            .ok_or("ED26 record offset overflow")?;
        self.window(offset, self.stride)
    }
}

fn validated_shader(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("ED26 shader differs from the authenticated program".into());
    }
    LOWERED
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let code = rdna2::lower(&words)?;
            rdna2::verify(&words, &code)?;
            if (code.code.len(), code.vgprs, code.mads, code.branches) != (1380, 41, 128, 29)
                || code.pc_relocs != 0
                || code.image_sample_adjustments != 0
                || !code.islands.is_empty()
            {
                return Err("ED26 lowering differs from the audited wave32 program".into());
            }
            Ok(code)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn mesh_window(packed: u32, width: usize, vertices: usize) -> Result<Range<usize>, String> {
    let base = (packed >> 8) as usize;
    if (packed & 0xff) as usize != width || !base.is_multiple_of(4) {
        return Err("ED26 mesh stream differs from its captured stride or alignment".into());
    }
    let end = base + vertices * width;
    if end > MAX_MESH_BYTES {
        return Err("ED26 mesh stream exceeds the checked private staging budget".into());
    }
    Ok(base..end)
}

fn finite_f32(bytes: &[u8]) -> bool {
    bytes
        .chunks_exact(4)
        .all(|word| f32::from_bits(words::<1>(word)[0]).is_finite())
}

fn aux_controls(aux: &[u32; 19]) -> Result<(), String> {
    if aux[3] != u32::MAX || aux[0x40 / 4] != 0 || aux[0x44 / 4] != 0 {
        return Err("ED26 auxiliary shape enables an unverified pose or normal path".into());
    }
    Ok(())
}

fn active_lookups(
    joints: &[u8],
    joint_width: usize,
    weights: &[u8],
    aux: &[u32; 19],
) -> Result<(BTreeSet<u32>, [BTreeSet<u32>; 3]), String> {
    let mut joint_ids = BTreeSet::new();
    let mut poses: [BTreeSet<u32>; 3] = Default::default();
    for (joint_row, weight_row) in joints
        .chunks_exact(joint_width)
        .zip(weights.chunks_exact(4))
    {
        if weight_row == [0; 4] {
            return Err("ED26 lane has a zero primary blend denominator".into());
        }
        // The original stride test selects a DWORD load with four zero-extended
        // bytes, or a DWORDx4 load that can include B2 pose selectors.
        let encoded: [u32; 4] = if joint_width == PACKED_JOINT_BYTES {
            std::array::from_fn(|i| u32::from(joint_row[i]))
        } else {
            words(joint_row)
        };
        // The first matrix is unconditional; later EXEC masks narrow the same
        // lanes by their nonzero bytes. Include all nonzero candidates.
        joint_ids.extend(
            encoded
                .into_iter()
                .zip(weight_row)
                .enumerate()
                .filter_map(|(i, (joint, &weight))| {
                    (i == 0 || weight != 0).then_some(joint & 0xfff)
                }),
        );
        let mode = (encoded[3] >> 20) & 0xf;
        if encoded[3] >> 24 != 0xb2 || !(1..=4).contains(&mode) {
            continue;
        }
        let mode = (mode - 1) as usize;
        if aux[mode] == u32::MAX {
            continue;
        }
        // The original subtracts one from each 12-bit index. Zero would
        // introduce unmeasured wraparound in the pose and weight expressions.
        for packed in encoded[..3].iter() {
            let relative = (packed >> 20)
                .checked_sub(1)
                .ok_or("ED26 active auxiliary pose has a zero packed index")?;
            poses[mode].insert(relative);
        }
    }
    Ok((joint_ids, poses))
}

fn capture_primary<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    remap_view: &View,
    palettes: &View,
    remap_bias: u32,
    palette_bias: u32,
    joint_ids: BTreeSet<u32>,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut bones = BTreeSet::new();
    let mut remap = vec![
        0;
        (*joint_ids
            .last()
            .ok_or("ED26 found no active primary lanes")? as usize
            + 1)
            * 2
    ];
    for joint in joint_ids {
        let index = remap_bias
            .checked_add(joint)
            .ok_or("ED26 joint remap index overflow")?;
        let bytes: [u8; 2] = reader.array(remap_view.record(index)?)?;
        remap[joint as usize * 2..][..2].copy_from_slice(&bytes);
        bones.insert(u32::from(u16::from_le_bytes(bytes) & 0xfff));
    }
    let mut matrices = vec![0; (*bones.last().unwrap() as usize + 1) * MATRIX_BYTES];
    for bone in bones {
        let index = palette_bias
            .checked_add(bone)
            .ok_or("ED26 palette matrix index overflow")?;
        let bytes = &mut matrices[bone as usize * MATRIX_BYTES..][..MATRIX_BYTES];
        reader.read(palettes.record(index)?, bytes)?;
        if !finite_f32(bytes) {
            return Err("ED26 palette matrix contains a nonfinite scalar".into());
        }
    }
    Ok((remap, matrices))
}

fn capture_poses<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    source: &View,
    aux: &mut [u32; 19],
    mode_poses: [BTreeSet<u32>; 3],
) -> Result<Vec<u8>, String> {
    let mut native = Vec::new();
    for (mode, relatives) in mode_poses.into_iter().enumerate() {
        let Some(&max) = relatives.last() else {
            continue;
        };
        let old_base = aux[mode];
        let old_weight_base = old_base
            .checked_add(aux[8 + mode])
            .ok_or("ED26 packed weight base overflow")?;
        let new_base = native.len() / POSE_BYTES;
        let new_weights = new_base + max as usize + 1;
        native.resize((new_weights + (max >> 4) as usize + 1) * POSE_BYTES, 0);
        let mut weight_records = BTreeSet::new();
        for relative in relatives {
            let index = old_base
                .checked_add(relative)
                .ok_or("ED26 pose index overflow")?;
            let offset = (new_base + relative as usize) * POSE_BYTES;
            reader.read(source.record(index)?, &mut native[offset..][..POSE_BYTES])?;
            weight_records.insert(relative >> 4);
        }
        // +0x40 is zero. Each packed weight load selects a byte inside this
        // raw 16-byte record; copy all bytes and keep the same low four bits.
        for relative in weight_records {
            let index = old_weight_base
                .checked_add(relative)
                .ok_or("ED26 packed pose weight index overflow")?;
            let offset = (new_weights + relative as usize) * POSE_BYTES;
            reader.read(source.record(index)?, &mut native[offset..][..POSE_BYTES])?;
        }
        aux[mode] = new_base as u32;
        aux[8 + mode] = (new_weights - new_base) as u32;
    }
    if native.is_empty() {
        native.resize(POSE_BYTES, 0);
    }
    Ok(native)
}

/// Captures the checked 8-byte position path for an ordered ED26 job. The input
/// callback must provide coherent guest bytes and the caller verifies START=0.
pub fn plan(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || request.rsrc != RSRC
        || !(1..=MAX_GROUPS).contains(&request.groups[0])
        || request.groups[1..] != [1, 1]
    {
        return Err("ED26 launch differs from the captured wave32 envelope".into());
    }
    let lowered = validated_shader(shader)?;
    let mut reader = Reader {
        read,
        ranges: Vec::new(),
        output: None,
    };
    let [glo, ghi, plo, phi, llo, lhi] = request.user_data;
    let global = address([glo, ghi]);
    let pass = address([plo, phi]);
    let local = address([llo, lhi]);
    let table_raw = reader.array::<16>(at(global, 0x20, 16, 16)?)?;
    let palette_raw = reader.array::<16>(at(pass, 0x10, 16, 8)?)?;
    let output_raw = reader.array::<32>(at(pass, 0x260, 32, 8)?)?;
    let local = reader.array::<32>(checked(local, 32, 8)?)?;
    let job_addr = address(words(&local[0x18..]));
    let aux_addr = address(words(&local[0x10..]));
    let mut job = words::<18>(&reader.array::<72>(checked(job_addr, 72, 4)?)?);
    let mut aux = words::<19>(&reader.array::<76>(checked(aux_addr, 76, 4)?)?);
    aux_controls(&aux)?;
    let vertices = job[14];
    if vertices == 0 || vertices.div_ceil(32) != request.groups[0] || job[13] >> 24 != 1 {
        return Err("ED26 requires exact lane coverage and the captured mode-1 output".into());
    }
    let output_view = View::parse(words(&output_raw[16..]), 1, RAW, "output")?;
    let output = output_view.window(
        (job[13] as usize & 0x00ff_ffff) * 16,
        HEADER_BYTES + vertices as usize * POSITION_BYTES,
    )?;
    if !output.start.is_multiple_of(16) {
        return Err("ED26 output is not sixteen-byte aligned".into());
    }
    reader.set_output(output.clone())?;

    let table = View::parse(words(&table_raw), 16, FORMATTED, "global buffer table")?;
    if job[16] > u32::MAX >> 4 || job[17] > u32::MAX >> 4 {
        return Err("ED26 global V# slot index wraps the shader's byte offset".into());
    }
    let mesh_view = View::parse(
        words(&reader.array::<16>(table.record(job[16])?)?),
        1,
        RAW,
        "mesh",
    )?;
    let remap_view = View::parse(
        words(&reader.array::<16>(table.record(job[17])?)?),
        2,
        U16_UINT,
        "remap",
    )?;
    let palette = View::parse(words(&palette_raw), MATRIX_BYTES, FORMATTED, "palette")?;
    let pose_view = View::parse(words(&local), POSE_BYTES, FORMATTED, "auxiliary pose table")?;
    let joint_width = match (job[3] & 0xff) as usize {
        width @ (PACKED_JOINT_BYTES | WIDE_JOINT_BYTES) => width,
        _ => return Err("ED26 joint stream must use packed U8x4 or wide DWORDx4".into()),
    };
    let (position, joints, weights) = (
        mesh_window(job[0], 8, vertices as usize)?,
        mesh_window(job[3], joint_width, vertices as usize)?,
        mesh_window(job[4], 4, vertices as usize)?,
    );
    let header = 0x60..0x7c;
    let extent = [position.end, joints.end, weights.end, header.end]
        .into_iter()
        .max()
        .unwrap();
    let mut mesh = vec![0; extent];
    let streams = [&header, &position, &joints, &weights];
    for (i, window) in streams.iter().enumerate() {
        if streams[..i]
            .iter()
            .any(|other| other.start < window.end && window.start < other.end)
        {
            return Err("ED26 mesh streams or quantization header overlap".into());
        }
        reader.read(
            mesh_view.window(window.start, window.len())?,
            &mut mesh[(*window).clone()],
        )?;
    }
    let words = words::<7>(&mesh[header]);
    if words[3] > 2
        || [0, 1, 2, 4, 5, 6]
            .into_iter()
            .any(|i| !f32::from_bits(words[i]).is_finite())
    {
        return Err("ED26 mesh quantization has an unverified mode or nonfinite scalar".into());
    }
    let (joint_ids, mode_poses) = active_lookups(&mesh[joints], joint_width, &mesh[weights], &aux)?;
    let (remap, matrices) = capture_primary(
        &mut reader,
        &remap_view,
        &palette,
        job[12],
        job[10],
        joint_ids,
    )?;
    let poses = capture_poses(&mut reader, &pose_view, &mut aux, mode_poses)?;

    // Keep relative record indices in the private buffers. Only uniform
    // descriptor selectors and their bases are rebound.
    job[10] = 0;
    job[12] = 0;
    job[13] = 0x0100_0000 | (GUARD_BYTES / 16) as u32;
    job[16] = 0;
    job[17] = 1;
    Ok(Plan {
        request: *request,
        lowered,
        output,
        job,
        aux,
        mesh,
        remap,
        matrices,
        poses,
    })
}

fn append(staging: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let offset = staging.len().next_multiple_of(16);
    staging.resize(offset, 0);
    staging.extend_from_slice(bytes);
    offset
}

fn descriptor(va: u64, stride: u32, count: usize, flags: u32) -> [u32; 4] {
    let [lo, hi] = address_words(va);
    [lo, hi | stride << 16, count as u32, flags]
}

/// Fences the exact native wave32 program and returns its verified guest chunk.
pub fn execute(device: &Device, plan: &Plan, preimage: GuestSpan<'_>) -> Result<Vec<u8>, String> {
    let bytes = (plan.output.end - plan.output.start) as usize;
    if preimage.access != Access::ReadOnly
        || preimage.guest_va != plan.output.start
        || preimage.bytes.len() != bytes
    {
        return Err("ED26 requires the exact ordered output preimage".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let end = GUARD_BYTES + bytes;
    let mut output = device.alloc((end + GUARD_BYTES) as u64, DOMAIN_GTT)?;
    checked(output.va, output.size as usize, 16)?;
    let mapped = output.try_bytes()?;
    mapped.fill(POISON);
    mapped[GUARD_BYTES..end].copy_from_slice(preimage.bytes);

    let mut staged = Vec::new();
    let [
        mesh,
        remap,
        primary,
        poses,
        job,
        aux,
        table,
        global,
        pass,
        local,
    ] = [
        append(&mut staged, &plan.mesh),
        append(&mut staged, &plan.remap),
        append(&mut staged, &plan.matrices),
        append(&mut staged, &plan.poses),
        append(&mut staged, &[0; 72]),
        append(&mut staged, &[0; 76]),
        append(&mut staged, &[0; 32]),
        append(&mut staged, &[0; 0x30]),
        append(&mut staged, &[0; 0x280]),
        append(&mut staged, &[0; 32]),
    ];
    let mut resources = device.alloc(staged.len() as u64, DOMAIN_GTT)?;
    checked(resources.va, resources.size as usize, 16)?;
    let va = |offset| resources.va + offset as u64;
    for (slot, base, stride, count, flags) in [
        (table, va(mesh), 1, plan.mesh.len(), RAW),
        (table + 16, va(remap), 2, plan.remap.len() / 2, U16_UINT),
        (global + 0x20, va(table), 16, 2, FORMATTED),
        (
            pass + 0x10,
            va(primary),
            MATRIX_BYTES as u32,
            plan.matrices.len() / MATRIX_BYTES,
            FORMATTED,
        ),
        (pass + 0x270, output.va, 1, end, RAW),
        (
            local,
            va(poses),
            POSE_BYTES as u32,
            plan.poses.len() / POSE_BYTES,
            FORMATTED,
        ),
    ] {
        put_words(&mut staged[slot..], &descriptor(base, stride, count, flags));
    }
    put_words(&mut staged[job..], &plan.job);
    put_words(&mut staged[aux..], &plan.aux);
    put_words(&mut staged[local + 0x10..], &address_words(va(aux)));
    put_words(&mut staged[local + 0x18..], &address_words(va(job)));
    let user_data = [va(global), va(pass), va(local)]
        .into_iter()
        .flat_map(address_words)
        .collect();
    resources.try_bytes()?[..staged.len()].copy_from_slice(&staged);

    let code: Vec<_> = plan
        .lowered
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = device.alloc_initialized(&code, DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (RSRC[0] & !0x3ff) | (pm4::rsrc1(plan.lowered.vgprs, true) & 0x3f),
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        groups: plan.request.groups,
        threads: THREADS,
        user_data,
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &output, &resources],
        WAIT,
    );
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "ED26 did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    if resources.try_bytes()?[..staged.len()] != staged {
        return Err("ED26 changed a read-only staging buffer".into());
    }
    let mapped = output.try_bytes()?;
    if mapped[..GUARD_BYTES]
        .iter()
        .chain(&mapped[end..])
        .any(|&b| b != POISON)
    {
        return Err("ED26 changed a native output guard".into());
    }
    let after = &mapped[GUARD_BYTES..end];
    plan.verify_output(preimage.bytes, after)?;
    Ok(after.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b2_controls_gate_unknown_modes_and_zero_indices() {
        let mut aux = [0; 19];
        aux[3] = u32::MAX;
        let mut joints = [0; 16];
        put_words(&mut joints, &[1 << 20, 2 << 20, 3 << 20, 0xb210_0000]);
        let (primary, aux_reads) =
            active_lookups(&joints, WIDE_JOINT_BYTES, &[1, 2, 3, 4], &aux).unwrap();
        assert_eq!(primary, BTreeSet::from([0]));
        assert_eq!(aux_reads[0], BTreeSet::from([0, 1, 2]));
        assert!(aux_reads[1].is_empty());
        put_words(&mut joints, &[1 << 20, 2 << 20, 3 << 20, 0xb230_0000]);
        let (_, aux_reads) =
            active_lookups(&joints, WIDE_JOINT_BYTES, &[1, 2, 3, 4], &aux).unwrap();
        assert_eq!(aux_reads[2], BTreeSet::from([0, 1, 2]));
        joints[..4].fill(0);
        assert!(active_lookups(&joints, WIDE_JOINT_BYTES, &[1, 2, 3, 4], &aux).is_err());
        assert!(active_lookups(&joints, WIDE_JOINT_BYTES, &[0; 4], &aux).is_err());
        aux[3] = 2;
        assert!(aux_controls(&aux).is_err());
        aux[3] = u32::MAX;
        aux[0x44 / 4] = 1;
        assert!(aux_controls(&aux).is_err());
    }

    #[test]
    fn compact_joint_bytes_select_primary_matrices_without_pose_reads() {
        let aux = [0; 19];
        let joints = [0x11, 0xba, 0x37, 0xb2, 0xff, 0xe2, 0xaa, 0xfa];
        let weights = [0, 3, 0, 2, 5, 0, 0, 0];
        let (primary, poses) = active_lookups(&joints, PACKED_JOINT_BYTES, &weights, &aux).unwrap();
        assert_eq!(primary, BTreeSet::from([0x11, 0xb2, 0xba, 0xff]));
        assert!(poses.iter().all(BTreeSet::is_empty));
    }

    #[test]
    fn rebases_packed_weight_neighborhoods_independently() {
        let table = View::parse(
            [0x20000, 0x0010_0000, 1024, FORMATTED],
            16,
            FORMATTED,
            "test",
        )
        .unwrap();
        let mut read = Reader {
            read: |va: u64, out: &mut [u8]| {
                let index = (va - 0x20000) / 16;
                for (i, byte) in out.iter_mut().enumerate() {
                    *byte = (index ^ i as u64) as u8;
                }
                Ok(())
            },
            ranges: Vec::new(),
            output: None,
        };
        let mut aux = [0; 19];
        aux[0] = 150;
        aux[1] = 400;
        aux[2] = 750;
        aux[8] = 200;
        aux[9] = 300;
        aux[10] = 80;
        let data = capture_poses(
            &mut read,
            &table,
            &mut aux,
            [
                BTreeSet::from([1, 31]),
                BTreeSet::from([16]),
                BTreeSet::from([2, 65]),
            ],
        )
        .unwrap();
        let record = |index| data[16 * index];
        assert_eq!(record(aux[0] as usize + 31), 181);
        assert_eq!(record((aux[0] + aux[8] + 1) as usize), 351u16 as u8);
        assert_eq!(record(aux[1] as usize + 16), 416u16 as u8);
        assert_eq!(record((aux[1] + aux[9] + 1) as usize), 701u16 as u8);
        assert_eq!(record(aux[2] as usize + 65), 815u16 as u8);
        assert_eq!(record((aux[2] + aux[10] + 4) as usize), 834u16 as u8);
    }
}
