//! Bounded 6D9F compaction from the ordered ACE allocator on Raphael.

use super::{
    LIMITS, Proof, ReadKind, Request, Writeback, bfe7::Descriptor, checked, feedback_292f::written, ptr,
    submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Limits, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const INDIRECT_6D9F_SHADER_BYTES: usize = 852 * 4;
const SHADER_SHA: &str = "2e2a9325cceafb966f65014322c6a346cfe0921c5f07baf3f0a3d679daad7a87";
const NATIVE_SHA: &str = "48de4091fd66a22480a4c8111411ed41110ccc580f36897c0830d1e6805fc805";
const RSRC: [u32; 3] = [0x402c0185, 0x8c, 0];
// The append entry packs ten row bits in word 1 and eight in word 2.
const MAX_BUCKETS: u32 = 1 << 18;
const RECORDS: u32 = 32768;
const TABLE: u32 = 0x30000;
const COMPACT: u32 = 262144;
const ARENA_BYTES: u32 = 0xae00000;
const PYRAMID_BYTES: usize = 0x2aad00;
const RAW: u32 = 0x30005004;
const UINT: u32 = 0x14204;
const STRUCTURED: u32 = 0x5204;
// An indirect job can select a separate matrix and meshlet span even when
// their backing pages are shared. Keep the captured and mapped byte limits.
const INDIRECT_LIMITS: Limits = Limits {
    spans: 16_384,
    ..LIMITS
};

/// Two snapshots of the same native 5444 allocation and its cursor. The caller
/// retains `counts_before` immediately before 5444, at the subsequent token VA.
pub struct Allocator6d9f<'a> {
    pub counts_guest_va: u64,
    pub counts_before: &'a [u8],
    pub cursor_before: u32,
    pub cursor_after: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Indirect6d9fWriteKind {
    AtomicCount = 0,
    CompactEntries = 1,
}

/// A maximum writable scope. The retired write is either absent or an exact prefix.
pub struct Indirect6d9fWriteRegion {
    pub kind: Indirect6d9fWriteKind,
    pub range: Range<u64>,
}

pub struct Indirect6d9fPlan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    buckets: BTreeMap<u32, Bucket>,
    writable_regions: Vec<Indirect6d9fWriteRegion>,
}

struct Job {
    row: u32,
    mesh: u32,
    instance: u32,
    token: u32,
    first: u32,
    key_bits: u32,
    structured: bool,
}
impl Job {
    fn parse(record: &[u8], bucket_count: u32) -> Result<Self, String> {
        let [tag, instance, token, first] = std::array::from_fn(|i| word(record, 4 * i));
        let job = Self {
            row: (instance >> 22) | ((token >> 24) << 10),
            mesh: tag & 0x1fffff,
            instance: instance & 0x1fffff,
            token: token & 0xffffff,
            first: first & 0xffff,
            key_bits: first & 0xffff0000,
            structured: instance & 0x200000 != 0,
        };
        // Bits 0..2 of the derived shader flags select memory paths. Bit 3
        // only changes arithmetic and can read the already captured transform+0xa0.
        if job.row >= bucket_count
            || job.mesh >= TABLE
            || job.instance >= TABLE
            || !matches!((tag >> 21) & 7, 6 | 7)
            || !job.first.is_multiple_of(64)
            || (!job.structured && job.instance != 1)
        {
            return Err("6D9F retired job exceeds its proven mesh/instance profile".into());
        }
        Ok(job)
    }
}

struct Bucket {
    atom: u64,
    compact: u64,
    before: Vec<u8>,
    possible: u32,
    keys: BTreeMap<u32, u32>,
}

impl Bucket {
    fn range(&self, kind: Indirect6d9fWriteKind) -> Range<u64> {
        match kind {
            Indirect6d9fWriteKind::AtomicCount => self.atom..self.atom + 4,
            Indirect6d9fWriteKind::CompactEntries => {
                self.compact..self.compact + self.before.len() as u64
            }
        }
    }

    fn checked_prefix(&self, count: u32, output: &[u8]) -> Result<usize, String> {
        if count > self.possible
            || output.len() != self.before.len()
            || count as usize > output.len() / 4
        {
            return Err(format!(
                "6D9F atomic count {:#x} exceeds its authorized lanes",
                self.atom
            ));
        }
        let prefix = count as usize * 4;
        if output[prefix..] != self.before[prefix..] {
            return Err(format!(
                "6D9F compact slot {:#x} changed after the retired prefix",
                self.compact
            ));
        }
        let mut uses = BTreeMap::<u32, u32>::new();
        for entry in output[..prefix].chunks_exact(4) {
            let key = word(entry, 0);
            let n = uses.entry(key).or_default();
            *n += 1;
            if self.keys.get(&key).is_none_or(|maximum| *n > *maximum) {
                return Err(format!(
                    "6D9F compact slot {:#x} emitted unauthorized record {key:#x}",
                    self.compact
                ));
            }
        }
        Ok(prefix)
    }
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    if request.groups[0] == 0
        || request.groups[0] > RECORDS
        || request.groups[1..] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != RSRC
        || request.user[4..] != [0, 16, 0]
        || shader.len() != INDIRECT_6D9F_SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA
    {
        return Err(
            "6D9F shader or wave64 indirect launch differs from the audited profile".into(),
        );
    }
    let original = shader
        .chunks_exact(4)
        .map(|dw| word(dw, 0))
        .collect::<Vec<_>>();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    let mut hash = Sha256::new();
    for &dw in &lowered.code {
        hash.update(dw.to_le_bytes());
    }
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
    ) != (1252, 24, 135, 26)
        || format!("{:x}", hash.finalize()) != NATIVE_SHA
    {
        return Err("6D9F native shader differs from its verified desktop lowering".into());
    }
    Ok(lowered)
}

fn source_kind(range: (u64, usize), arena: (u64, usize)) -> Result<ReadKind, String> {
    let end = range.0 + range.1 as u64;
    let arena_end = arena.0 + arena.1 as u64;
    if range.0 >= arena.0 && end <= arena_end {
        Ok(ReadKind::ArenaState)
    } else if range.0 < arena_end && end > arena.0 {
        Err("6D9F selected source straddles the ordered arena".into())
    } else {
        Ok(ReadKind::Ordinary)
    }
}

fn merge_sources(
    ranges: impl IntoIterator<Item = (u64, usize)>,
    arena: (u64, usize),
) -> Result<Vec<(u64, usize)>, String> {
    let mut merged = Vec::<(u64, usize)>::new();
    for next in ranges {
        let kind = source_kind(next, arena)?;
        if let Some(prior) = merged.last_mut() {
            let prior_end = prior.0 + prior.1 as u64;
            if next.0 <= prior_end && kind == source_kind(*prior, arena)? {
                let end = (next.0 + next.1 as u64).max(prior_end);
                prior.1 = (end - prior.0) as usize;
                continue;
            }
        }
        merged.push(next);
    }
    Ok(merged)
}

fn capture_sources<F: FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>(
    proof: &mut Proof<F>,
    role: &str,
    ranges: Vec<(u64, usize)>,
    arena: (u64, usize),
) -> Result<(), String> {
    for range in ranges {
        proof.input(source_kind(range, arena)?, role, range)?;
    }
    Ok(())
}

fn reservations(
    selected: &BTreeSet<u32>,
    allocation: &Allocator6d9f<'_>,
    retired: &[u8],
) -> Result<BTreeMap<u32, (u32, u32)>, String> {
    let bucket_count = retired.len() / 4;
    if !(1..=MAX_BUCKETS as usize).contains(&bucket_count)
        || !retired.len().is_multiple_of(4)
        || allocation.counts_before.len() != retired.len()
        || allocation.cursor_before != 0
        || selected.iter().any(|&row| row as usize >= bucket_count)
    {
        return Err(
            "6D9F needs the same 5444 allocation's exact counts and zero initialized cursor".into(),
        );
    }
    let count_at = |row: u32| word(allocation.counts_before, row as usize * 4);
    let token_at = |row: u32| word(retired, row as usize * 4);
    let mut order = selected.iter().copied().collect::<Vec<_>>();
    order.sort_unstable_by_key(|&row| token_at(row));
    let mut cursor = allocation.cursor_before;
    let mut end = 0;
    let mut output = BTreeMap::new();
    for row in order {
        let count = count_at(row);
        let token = token_at(row);
        let start = (token & 0x7fff) * 16;
        // The original allocation adds N+15 to the cursor and encodes old>>4.
        // The indirect store scales that token back to a DWORD index rounded down to 16.
        if count == 0
            || token != 0x80000000 | (cursor >> 4)
            || cursor >> 4 > 0x7fff
            || start < end
            || start.checked_add(count).is_none_or(|e| e > COMPACT)
        {
            return Err(format!(
                "6D9F row {row} has a stale or overlapping allocation token"
            ));
        }
        cursor = cursor
            .checked_add(count + 15)
            .ok_or("6D9F allocator cursor overflow")?;
        end = start + count;
        output.insert(row, (start, count));
    }
    if allocation.cursor_after != cursor {
        return Err("6D9F retired cursor does not match the selected allocations".into());
    }
    for row in 0..bucket_count as u32 {
        if !selected.contains(&row) && (token_at(row) != 0 || count_at(row) != 0) {
            return Err(format!("6D9F allocator marked unselected row {row}"));
        }
    }
    Ok(output)
}

/// The caller verifies zero dispatch starts, body identity, and ordered source ownership.
/// Argument and token kinds refer to the now-retired stage's views. AppendList
/// supplies the actual completed prefix. IndirectCompactState is the separate D9 preimage.
pub fn prepare_6d9f(
    request: &Request,
    arguments_guest_va: u64,
    allocation: Allocator6d9f<'_>,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Indirect6d9fPlan, String> {
    let code = lower(request, shader)?;
    let mut proof = Proof::with_limits(read, INDIRECT_LIMITS);
    let root = ptr(request.user[0], request.user[1]);
    let root = checked(root, 0x30, 8)? + 0x20;
    let global = proof.imm("6D9F global table descriptor", (root, 16))?;
    let table = Descriptor::get(&global, 0, 16, Some(TABLE), STRUCTURED)?;
    let srt_va = checked(ptr(request.user[2], request.user[3]), 0x78, 8)?;
    let srt = proof.imm("6D9F local root", (srt_va, 0x78))?;
    let bucket_count = word(&srt, 8);
    if !(1..=MAX_BUCKETS).contains(&bucket_count) {
        return Err("6D9F bucket view exceeds the packed row index".into());
    }
    let tokens = Descriptor::get(&srt, 0, 4, Some(bucket_count), UINT)?.element(0, bucket_count)?;
    if tokens != (allocation.counts_guest_va, allocation.counts_before.len()) {
        return Err(
            "6D9F allocation token base or extent differs from the retained 5444 counts".into(),
        );
    }
    let atomic = Descriptor::get(&srt, 0x60, 1, Some(bucket_count * 16), RAW)?;
    let retired = proof.input(
        ReadKind::InitializedCounts,
        "6D9F retired allocation tokens",
        tokens,
    )?;
    let args = proof.input(
        ReadKind::InitializedArguments,
        "6D9F retired arguments",
        (arguments_guest_va, 12),
    )?;
    if request.groups != std::array::from_fn(|i| word(&args, 4 * i)) {
        return Err("6D9F arguments differ from the ordered positive group count".into());
    }
    let append = Descriptor::get(&srt, 0x20, 16, Some(RECORDS), STRUCTURED)?;
    let list = proof.input(
        ReadKind::AppendList,
        "6D9F retired append records",
        append.element(0, request.groups[0])?,
    )?;
    let jobs = list
        .chunks_exact(16)
        .map(|bytes| Job::parse(bytes, bucket_count))
        .collect::<Result<Vec<_>, _>>()?;
    let selected = jobs.iter().map(|job| job.row).collect::<BTreeSet<_>>();
    let intervals = reservations(&selected, &allocation, &retired)?;
    let compact = Descriptor::get(&srt, 0x50, 4, Some(COMPACT), UINT)?;

    let projection = Descriptor::get(&srt, 0x10, 1, Some(0x120), RAW)?;
    let extent = proof.imm("6D9F projection extent", projection.raw(0x44, 8)?)?;
    if [word(&extent, 0), word(&extent, 4)] != [0x45200000, 0x44b40000] {
        return Err("6D9F projection extent differs from 2560×1440".into());
    }
    let transform = checked(ptr(word(&srt, 0x70), word(&srt, 0x74)), 0x1a0, 8)?;
    proof.imm("6D9F projection transform", (transform, 0x1a0))?;

    let depth = TSharp(std::array::from_fn(|i| word(&srt, 0x30 + 4 * i)));
    if [
        depth.0[1] & !0xff,
        depth.0[2],
        depth.0[3],
        depth.0[4],
        depth.0[5],
        depth.0[6],
        depth.0[7],
    ] != [0xc1600000, 0x007fc0ff, 0x90190204, 0, 0x00700090, 0, 0]
    {
        return Err("6D9F depth descriptor differs from the tiled R32F pyramid".into());
    }
    let surface = depth.surface(tile::format(22).ok_or("missing R32F format")?, 10, 1)?;
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != PYRAMID_BYTES as u64
        || !depth
            .base_field()
            .is_multiple_of(u64::from(layout.base_align))
    {
        return Err("6D9F depth physical extent differs".into());
    }
    proof.input(
        ReadKind::DepthPyramid,
        "6D9F ordered R32F pyramid",
        (depth.base_field(), PYRAMID_BYTES),
    )?;

    let mesh_slots = jobs.iter().map(|job| job.mesh).collect::<BTreeSet<_>>();
    let mut instance_modes = BTreeMap::new();
    for job in &jobs {
        if instance_modes
            .insert(job.instance, job.structured)
            .is_some_and(|mode| mode != job.structured)
        {
            return Err("6D9F instance slot has conflicting memory shapes".into());
        }
    }
    if instance_modes.len() + mesh_slots.len() > 512
        || mesh_slots
            .iter()
            .any(|slot| instance_modes.contains_key(slot))
    {
        return Err("6D9F selected descriptor count exceeds the audited profile".into());
    }
    let mut instances = BTreeMap::new();
    for (slot, structured) in instance_modes {
        let bytes = proof.imm("6D9F instance descriptor", table.element(slot, 1)?)?;
        let (stride, count, format) = if structured {
            (64, None, STRUCTURED)
        } else {
            (1, Some(ARENA_BYTES), RAW)
        };
        instances.insert(slot, Descriptor::get(&bytes, 0, stride, count, format)?);
    }
    let arena = instances
        .get(&1)
        .ok_or("6D9F expected the measured raw instance arena")?
        .raw(0, ARENA_BYTES as usize)?;
    let (compact_addr, compact_size) = compact.element(0, COMPACT)?;
    if source_kind(atomic.raw(0, (bucket_count * 16) as usize)?, arena)? != ReadKind::ArenaState
        || source_kind((compact_addr, compact_size), arena)? != ReadKind::Ordinary
    {
        return Err("6D9F compact or private counters disagree with the checked arena".into());
    }

    let mut meshes = BTreeMap::new();
    for slot in mesh_slots {
        let bytes = proof.imm("6D9F mesh descriptor", table.element(slot, 1)?)?;
        let view = Descriptor::get(&bytes, 0, 1, None, RAW)?;
        let header = view.raw(0, 4)?;
        let bytes = proof.input(source_kind(header, arena)?, "6D9F mesh header", header)?;
        meshes.insert(slot, (view, word(&bytes, 0) & 0x1ffff));
    }

    let mut buckets = BTreeMap::new();
    for (row, (start, count)) in intervals {
        let atom = atomic.raw(row * 16, 4)?;
        let pre_counter = proof.rw("6D9F private counter", atom)?;
        if word(&pre_counter, 0) != 0 {
            return Err(format!("6D9F row {row} has a stale private counter"));
        }
        let dest = compact.element(start, count)?;
        let before = proof.output(
            ReadKind::IndirectCompactState,
            "6D9F compact reservation",
            dest,
        )?;
        buckets.insert(
            row,
            Bucket {
                atom: atom.0,
                compact: dest.0,
                before,
                possible: 0,
                keys: BTreeMap::new(),
            },
        );
    }
    let mut fields = BTreeSet::new();
    let mut matrices = BTreeSet::new();
    let mut aligned_instance_rows = BTreeSet::new();
    let mut candidate_total = 0;
    for job in jobs {
        let (mesh, count) = meshes[&job.mesh];
        let lanes = count.saturating_sub(job.first).min(64);
        if lanes == 0 {
            continue;
        }
        candidate_total += lanes;
        if candidate_total > COMPACT {
            return Err("6D9F selected lane count exceeds its validated budget".into());
        }
        fields.insert(mesh.raw(job.first * 16 + 12, lanes as usize * 16)?);
        let instance = instances[&job.instance];
        let matrix = if job.structured {
            let record = instance.element(job.token, 1)?;
            if record.0.is_multiple_of(64)
                && matches!(source_kind(record, arena), Ok(ReadKind::Ordinary))
            {
                aligned_instance_rows.insert(record.0);
            }
            (record.0, 48)
        } else {
            instance.raw(job.token * 16, 48)?
        };
        matrices.insert(matrix);
        let bucket = buckets
            .get_mut(&job.row)
            .ok_or("6D9F job lost its allocation")?;
        bucket.possible += lanes;
        if bucket.possible as usize > bucket.before.len() / 4 {
            return Err(format!(
                "6D9F row {} has more candidate lanes than allocated entries",
                job.row
            ));
        }
        for i in job.first..job.first + lanes {
            *bucket.keys.entry(job.key_bits | i).or_insert(0) += 1;
        }
    }
    capture_sources(
        &mut proof,
        "6D9F meshlet fields",
        merge_sources(fields, arena)?,
        arena,
    )?;
    let exact = merge_sources(matrices.iter().copied(), arena)?;
    let matrix_windows = if proof.snapshots.len() + exact.len() <= INDIRECT_LIMITS.spans {
        exact
    } else {
        // Aligned adjacent instance rows can share a snapshot using their own
        // padding. Keep exact windows for ordered arena reads.
        let padded = matrices.into_iter().map(|(address, bytes)| {
            let bridge_adjacent = aligned_instance_rows.contains(&address)
                && aligned_instance_rows.contains(&(address + 64));
            (address, if bridge_adjacent { 64 } else { bytes })
        });
        merge_sources(padded, arena)?
    };
    capture_sources(&mut proof, "6D9F instance matrices", matrix_windows, arena)?;
    let mut mapping = proof.seal()?;
    let raw = &srt[0x30..0x50];
    let mut native = raw.to_vec();
    native[11] |= 0x80; // GFX1036 RESOURCE_LEVEL.
    mapping.patch_readonly(
        Span {
            address: srt_va + 0x30,
            bytes: 32,
        },
        raw,
        &native,
    )?;
    let mut writable_regions = buckets
        .values()
        .flat_map(|b| {
            [
                Indirect6d9fWriteKind::AtomicCount,
                Indirect6d9fWriteKind::CompactEntries,
            ]
            .map(|kind| Indirect6d9fWriteRegion {
                kind,
                range: b.range(kind),
            })
        })
        .collect::<Vec<_>>();
    writable_regions.sort_unstable_by_key(|r| r.range.start);
    Ok(Indirect6d9fPlan {
        request: *request,
        code,
        mapping,
        buckets,
        writable_regions,
    })
}

impl Indirect6d9fPlan {
    pub fn writable_regions(&self) -> &[Indirect6d9fWriteRegion] {
        &self.writable_regions
    }

    fn dispatch(&self, code_va: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va,
            rsrc1: RSRC[0],
            rsrc2: RSRC[1],
            rsrc3: 0,
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: self.request.user[..6].to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        *stream.dw.last_mut().expect("dispatch initiator") = self.request.initiator;
        stream.pad();
        stream
    }

    fn readback(&self, completed: &[CompletedRun<'_>]) -> Result<Vec<Writeback>, String> {
        let raw = self.mapping.readback(completed)?;
        let mut writes = Vec::new();
        for bucket in self.buckets.values() {
            let atom = written(&raw, bucket.atom, 4)?;
            let compact = written(&raw, bucket.compact, bucket.before.len())?;
            let count = word(atom, 0);
            let prefix = bucket.checked_prefix(count, compact)?;
            if prefix != 0 {
                for (guest_va, bytes) in [(bucket.atom, atom), (bucket.compact, &compact[..prefix])]
                {
                    writes.push(Writeback {
                        guest_va,
                        bytes: bytes.to_vec(),
                    });
                }
            }
        }
        writes.sort_unstable_by_key(|w| w.guest_va);
        Ok(writes)
    }
}

pub fn execute_6d9f(device: &Device, plan: &Indirect6d9fPlan) -> Result<Vec<Writeback>, String> {
    submit(
        device,
        &plan.mapping,
        &plan.code.code,
        |address| plan.dispatch(address),
        |completed| plan.readback(completed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dwords(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn seals_sparse_matrix_reads_beyond_the_direct_stage_span_limit() {
        let mut proof = Proof::with_limits(|_, _, _: &mut [u8]| Ok(()), INDIRECT_LIMITS);
        for row in 0..=LIMITS.spans as u64 {
            proof.imm("instance matrix", (0x1000 + row * 64, 48)).unwrap();
        }
        assert!(proof.seal().is_ok());
    }

    #[test]
    fn proves_both_sides_of_allocator_retirement() {
        let mut counts = vec![0; 8];
        counts[0..8].copy_from_slice(&dwords(&[2, 18]));
        let mut tokens = vec![0; counts.len()];
        // The larger row ran first, so 33 gives next token unit 2.
        tokens[0..8].copy_from_slice(&dwords(&[0x80000002, 0x80000000]));
        let rows = BTreeSet::from([0, 1]);
        let mut allocation = Allocator6d9f {
            counts_guest_va: 0x8000,
            counts_before: &counts,
            cursor_before: 0,
            cursor_after: 50,
        };
        assert_eq!(
            reservations(&rows, &allocation, &tokens).unwrap(),
            BTreeMap::from([(0, (32, 2)), (1, (0, 18))])
        );
        allocation.cursor_after = 49;
        assert!(reservations(&rows, &allocation, &tokens).is_err());
        allocation.cursor_after = 50;
        tokens[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(reservations(&rows, &allocation, &tokens).is_err());
    }

    #[test]
    fn bounds_fenced_atomic_order_and_exact_compact_tail() {
        let bucket = Bucket {
            atom: 0x2000,
            compact: 0x3000,
            before: vec![0x5a; 12],
            possible: 2,
            keys: BTreeMap::from([(0x220001, 1), (0x880002, 1)]),
        };
        for entries in [[0x220001, 0x880002], [0x880002, 0x220001]] {
            let mut output = bucket.before.clone();
            output[..8].copy_from_slice(&dwords(&entries));
            assert_eq!(bucket.checked_prefix(2, &output).unwrap(), 8);
            assert!(bucket.checked_prefix(3, &output).is_err());
            assert!(bucket.checked_prefix(1, &output).is_err());
            output[8] ^= 1;
            assert!(bucket.checked_prefix(2, &output).is_err());
        }
        let mut output = bucket.before.clone();
        output[..8].copy_from_slice(&dwords(&[0x220001, 0x220001]));
        assert!(bucket.checked_prefix(2, &output).is_err());
    }
}
