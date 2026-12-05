//! BFE7 visibility classification and append-list bounds for measured wave64 workloads.
use super::{Output, Proof, ReadKind, Request, checked, output, ptr, word};
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const BFE7_SHADER_BYTES: usize = 4844 * 4;
const ARENA_SIZE: u32 = 0xae00000;
const LIST_ROWS: u32 = 0x8000;
const MAX_GROUPS: u32 = super::LIMITS.spans as u32 / 2;
const MAX_COUNT_ROWS: u32 = 1 << 18;
const MAX_GROUP_LANES: u32 = 1 << 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Descriptor {
    base: u64,
    stride: u16,
    count: u32,
    controls: u32,
}

impl Descriptor {
    pub(super) fn get(
        bytes: &[u8],
        at: usize,
        stride: u16,
        count: Option<u32>,
        controls: u32,
    ) -> Result<Self, String> {
        let high = word(bytes, at + 4);
        let d = Self {
            base: ptr(word(bytes, at), high & 0xffff),
            stride: (high >> 16) as u16,
            count: word(bytes, at + 8),
            controls: word(bytes, at + 12),
        };
        if d.stride != stride || count.is_some_and(|n| n != d.count) || d.controls != controls {
            return Err(format!("BFE7 descriptor shape mismatch at +{at:#x}"));
        }
        checked(d.base, d.stride as usize * d.count as usize, 4)?;
        Ok(d)
    }
    pub(super) fn element(self, index: u32, num: u32) -> Result<(u64, usize), String> {
        if num == 0 || index.checked_add(num).is_none_or(|end| end > self.count) {
            return Err("BFE7 structured index outside backing".into());
        }
        Ok((
            self.base + u64::from(index) * u64::from(self.stride),
            num as usize * self.stride as usize,
        ))
    }
    pub(super) fn raw(self, offset: u32, bytes: usize) -> Result<(u64, usize), String> {
        if self.stride != 1
            || !offset.is_multiple_of(4)
            || u64::from(offset) + bytes as u64 > u64::from(self.count)
        {
            return Err(format!(
                "BFE7 arena offset {offset:#x}+{bytes:#x} outside backing"
            ));
        }
        Ok((self.base + u64::from(offset), bytes))
    }
}

struct Row {
    counter: u64,
    lanes: u32,
    jobs_per_lane: u32,
    effect: RowEffect,
}

enum RowEffect {
    Append {
        tag: u32,
        instance_slot: u32,
        encoded_instance: u32,
        delta: u32,
    },
    Fallback {
        address: u64,
        before: u32,
    },
}

pub struct Plan {
    request: Request,
    pub(super) code: rdna2::Lowered,
    pub(super) mapping: windows::Plan,
    args: u64,
    first_record: u32,
    list: Range<u64>,
    list_before: Vec<u8>,
    count_plane: Range<u64>,
    rows: BTreeMap<u32, Row>,
    writable_ranges: Vec<Range<u64>>,
}

impl Plan {
    /// Full guest indirect DISPATCH argument triplet. The shader only writes X.
    pub fn arguments(&self) -> Range<u64> {
        self.args..self.args + 12
    }

    /// Full initialized global counter allocation, including untouched rows.
    pub fn count_plane(&self) -> Range<u64> {
        self.count_plane.clone()
    }

    /// Physical append-list capacity. Only records added by this pass are published.
    pub fn append_list(&self) -> Range<u64> {
        let base = self.list.start - u64::from(self.first_record) * 16;
        base..base + u64::from(LIST_ROWS) * 16
    }

    /// Sorted, nonoverlapping maximum writes, including each potential feedback range.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    pub(super) fn dispatch(&self, code: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va: code,
            rsrc1: 0x402c020b,
            rsrc2: 0x8e,
            rsrc3: 0,
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: self.request.user.to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        *stream.dw.last_mut().unwrap() = 0x41;
        stream.pad();
        stream
    }
    pub(super) fn readback(&self, completed: &[CompletedRun<'_>]) -> Result<Output, String> {
        let mut writes = self.mapping.readback(completed)?;
        let args = writes
            .iter()
            .find(|w| w.address == self.args && w.bytes.len() == 4)
            .ok_or("BFE7 argument word is absent")?;
        let count = word(&args.bytes, 0) as usize;
        let added = count
            .checked_sub(self.first_record as usize)
            .ok_or("BFE7 reduced the completed append count")?;
        if added > self.list_before.len() / 16 {
            return Err("BFE7 emitted count exceeds the sealed list capacity".into());
        }
        let mut seen = BTreeMap::<u32, u32>::new();
        if !self.list_before.is_empty() {
            let list = writes
                .iter_mut()
                .find(|w| w.address == self.list.start && w.bytes.len() == self.list_before.len())
                .ok_or("BFE7 reserved list span is absent")?;
            let bytes = added * 16;
            if list.bytes[bytes..] != self.list_before[bytes..] {
                return Err("BFE7 changed list bytes outside the completed prefix".into());
            }
            for record in list.bytes[..bytes].chunks_exact(16) {
                let row = (word(record, 4) >> 22) | ((word(record, 8) >> 24) << 10);
                let row_proof = self
                    .rows
                    .get(&row)
                    .ok_or("BFE7 emitted an unselected list row")?;
                row_proof.validate_record(record)?;
                *seen.entry(row).or_default() += 1;
            }
            list.bytes.truncate(bytes);
        }
        for (&slot, row) in &self.rows {
            let lanes = written_word(&writes, row.counter)?;
            let entries = seen.get(&slot).copied().unwrap_or(0);
            let global = written_word(&writes, self.count_plane.start + u64::from(slot) * 4)?;
            row.validate_counts(&writes, lanes, entries, global)
                .map_err(|e| format!("BFE7 row {slot} at {:#x}: {e}", row.counter))?;
        }
        writes.retain(|w| !w.bytes.is_empty());
        Ok(output(count, writes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_local_jobs_global_adds_and_fallback_aggregates() {
        let row = Row {
            counter: 0x1000,
            lanes: 4,
            jobs_per_lane: 2,
            effect: RowEffect::Append {
                tag: 0x1234,
                instance_slot: 0x80000005,
                encoded_instance: 0,
                delta: 0x80000004,
            },
        };
        let packed = |ordinal: u32, job: u32, slot: u32, instance: u32| {
            [
                0x1234u32,
                (17 << 22) | slot,
                instance,
                (ordinal << 16) | job,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
        };
        assert!(row.validate_record(&packed(3, 64, 0x200005, 2)).is_ok());
        assert!(row.validate_record(&packed(4, 64, 0x200005, 2)).is_err());
        assert!(row.validate_record(&packed(3, 128, 0x200005, 2)).is_err());
        assert!(row.validate_record(&packed(3, 64, 5, 2)).is_err());
        assert!(row.validate_record(&packed(3, 64, 0x200005, 4)).is_err());
        assert!(row.validate_counts(&[], 2, 4, 8).is_ok());
        assert!(row.validate_counts(&[], 2, 3, 8).is_err());
        assert!(row.validate_counts(&[], 2, 4, 4).is_err());

        let fallback = Row {
            effect: RowEffect::Fallback {
                address: 0x1004,
                before: 10,
            },
            ..row
        };
        let write = windows::Writeback {
            address: 0x1000,
            bytes: [2u32, 14].into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        assert_eq!(
            written_word(std::slice::from_ref(&write), 0x1000).unwrap(),
            2
        );
        assert!(fallback.validate_counts(&[write], 2, 0, 0).is_ok());
        assert!(fallback.validate_counts(&[], 2, 0, 0).is_err());
    }
}

fn written_word(writes: &[windows::Writeback], address: u64) -> Result<u32, String> {
    let index = writes.partition_point(|write| write.address <= address);
    let write = writes
        .get(index.wrapping_sub(1))
        .ok_or("BFE7 writeback word is absent")?;
    let start = (address - write.address) as usize;
    if write.bytes.len().saturating_sub(start) < 4 {
        return Err(format!(
            "BFE7 writeback word at {address:#x} is outside its mapping"
        ));
    }
    Ok(word(&write.bytes, start))
}

impl Row {
    fn validate_record(&self, record: &[u8]) -> Result<(), String> {
        let RowEffect::Append {
            tag,
            instance_slot,
            encoded_instance,
            ..
        } = self.effect
        else {
            return Err("BFE7 appended a fallback row".into());
        };
        let token = word(record, 8) & 0x00ff_ffff;
        let instance = if instance_slot >> 31 != 0 {
            Some(token)
        } else {
            token
                .checked_sub(encoded_instance)
                .filter(|delta| delta.is_multiple_of(4))
                .map(|delta| delta / 4)
        };
        let job = word(record, 12);
        if word(record, 0) != tag
            || word(record, 4) & 0x003f_ffff
                != (instance_slot & 0x001f_ffff) | ((instance_slot >> 31) << 21)
            || instance.is_none_or(|lane| lane >= self.lanes)
            || job >> 16 >= self.lanes
            || !job.is_multiple_of(64)
            || (job & 0xffff) >> 6 >= self.jobs_per_lane
        {
            return Err("BFE7 emitted a list record outside its metadata allowance".into());
        }
        Ok(())
    }

    fn validate_counts(
        &self,
        writes: &[windows::Writeback],
        lanes: u32,
        entries: u32,
        global: u32,
    ) -> Result<(), String> {
        if lanes > self.lanes {
            return Err("local counter exceeds the selected lane bounds".into());
        }
        let jobs = lanes * self.jobs_per_lane;
        match self.effect {
            RowEffect::Append { delta, .. } => {
                if entries != jobs || global != lanes.wrapping_mul(delta) {
                    return Err(
                        "append records or global count disagree with local atomic lanes".into(),
                    );
                }
            }
            RowEffect::Fallback { address, before } => {
                if entries != 0 || global != 0 || written_word(writes, address)? != before + jobs {
                    return Err("fallback aggregate disagrees with local atomic lanes".into());
                }
            }
        }
        Ok(())
    }
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let [groups, y, z] = request.groups;
    if !(1..=MAX_GROUPS).contains(&groups)
        || [y, z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c020a, 0x8e, 0]
        || request.user[6] != 0
    {
        return Err("BFE7 launch or wave shape mismatch".into());
    }
    if shader.len() != BFE7_SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader))
            != "3c60cbef855cf9ccc1e90fbfbd66740e410105b8197de983eb739f562fea7d96"
    {
        return Err("BFE7 original shader digest mismatch".into());
    }
    let code = (0..shader.len())
        .step_by(4)
        .map(|i| word(shader, i))
        .collect::<Vec<_>>();
    let native = rdna2::lower(&code)?;
    rdna2::verify(&code, &native)?;
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
        native.pc_relocs,
        native.image_sample_adjustments,
    ) != (5628, 45, 300, 318, 0, 0)
        || !native.islands.is_empty()
    {
        return Err("BFE7 native lowering mismatch".into());
    }
    Ok(native)
}

/// Prepare a checked BFE7 launch from ordered guest reads.
///
/// The reader must supply the current bytes for every span, including bytes from
/// the exact retired B3C1 and BE05 initializers. The caller establishes queue order.
pub fn prepare_bfe7(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    prepare(request, shader, None, read)
}

/// Prepare BFE7 after an earlier visibility pass used the same append list.
/// `first_record` must come from the earlier pass's retired argument X.
pub fn prepare_bfe7_after_append(
    request: &Request,
    shader: &[u8],
    first_record: u32,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    prepare(request, shader, Some(first_record), read)
}

fn prepare(
    request: &Request,
    shader: &[u8],
    previous_count: Option<u32>,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let code = lower(request, shader)?;
    let groups = request.groups[0];
    let first_record = previous_count.unwrap_or(0);
    if first_record > LIST_ROWS {
        return Err("BFE7 retired append count exceeds list capacity".into());
    }
    let mut proof = Proof::new(read);
    let roots = [(0, 0x30), (2, 0x1160), (4, 0x58)].map(|(i, size)| {
        let address = ptr(request.user[i], request.user[i + 1]);
        checked(address, size, 8).map(|_| (address, size))
    });
    let [root0, root2, root4] = roots;
    let root0 = proof.imm("global root", root0?)?;
    let root2 = proof.imm("shared root", root2?)?;
    let root4 = proof.imm("local root", root4?)?;
    let tr = ptr(word(&root4, 0x50), word(&root4, 0x54));
    proof.imm("view transform", (tr, 0x1a0))?;
    let arena = Descriptor::get(&root2, 0x560, 1, Some(ARENA_SIZE), 0x30005004)?;
    if arena != Descriptor::get(&root2, 0x1150, 1, Some(ARENA_SIZE), 0x30005004)? {
        return Err("BFE7 arena aliases differ".into());
    }
    let instances = Descriptor::get(&root0, 0x20, 16, Some(0x30000), 0x5204)?;
    let textures = Descriptor::get(&root0, 0x10, 32, Some(0x20000), 0x5204)?;
    let offsets = Descriptor::get(&root4, 0, 4, Some(groups), 0x5204)?;
    let args = Descriptor::get(&root4, 0x10, 32, Some(1), 0x5204)?;
    let list = Descriptor::get(&root4, 0x20, 16, Some(LIST_ROWS), 0x5204)?;
    let count_rows = word(&root4, 0x38);
    if !(1..=MAX_COUNT_ROWS).contains(&count_rows) {
        return Err("BFE7 count plane exceeds the packed row field".into());
    }
    let counts = Descriptor::get(&root4, 0x30, 4, Some(count_rows), 0x14204)?;
    let constants = Descriptor::get(&root2, 0x100, 20, Some(1), 0x5204)?;
    let offsets = proof.imm("group offsets", offsets.element(0, groups)?)?;
    let z = proof.imm("depth constants", constants.element(0, 1)?)?;
    if [word(&z, 0), word(&z, 4)] != [128, 72] {
        return Err("BFE7 global depth normalization extent differs".into());
    }
    let mut global_rows = BTreeSet::new();
    let mut append_bound = 0u32;
    let mut row_proofs = BTreeMap::new();
    let mut covered = BTreeMap::<u32, (u32, u32)>::new();
    let mut linear_slot = None;
    for i in 0..groups {
        let group_offset = word(&offsets, i as usize * 4);
        let group = proof.imm("group record", arena.raw(group_offset, 0x5c)?)?;
        let g = |offset| word(&group, offset);
        let scene = proof.imm("scene record", arena.raw(g(0), 0x3cc)?)?;
        let render = proof.imm("render record", arena.raw(g(8), 0x8c)?)?;
        let lanes = g(0x40);
        let scene_linear_slot = word(&scene, 0x39c);
        let first = (i * 64)
            .checked_sub(g(0x3c))
            .ok_or("BFE7 group base thread underflows")?;
        if !(1..=MAX_GROUP_LANES).contains(&lanes)
            || first >= lanes
            || !first.is_multiple_of(64)
            || word(&scene, 0x114) != 0x160
            || g(4) != g(0)
            || word(&scene, 4) != 6
            || word(&scene, 0x374) != 0
            || scene_linear_slot == 554
            || *linear_slot.get_or_insert(scene_linear_slot) != scene_linear_slot
            || word(&scene, 0x3a0) != 554
            || g(0x44) & 0x7fffffff >= 0x200000
            || (g(0x44) >> 31 == 0
                && g(0x48)
                    .checked_add(64 * (lanes - 1))
                    .is_none_or(|end| end >> 4 >= 1 << 24))
        {
            return Err(format!(
                "BFE7 group {i} lane partition, flags, or plane shape differs"
            ));
        }
        let active = (lanes - first).min(64);
        let coverage = covered.entry(group_offset).or_insert((lanes, 0));
        if *coverage != (lanes, first) {
            return Err("BFE7 split workgroups overlap or leave a lane gap".into());
        }
        coverage.1 += active;
        if g(0x28) != 0 {
            let descriptor = proof.imm("instance descriptor", instances.element(g(0x28), 1)?)?;
            let view = Descriptor::get(&descriptor, 0, 64, None, 0x5204)?;
            proof.imm("instance records", view.element(first, active)?)?;
        } else {
            let offset = g(0x2c)
                .checked_add(first * 64)
                .ok_or("BFE7 inline vertex offset overflows")?;
            proof.imm(
                "inline instance records",
                arena.raw(offset, active as usize * 64)?,
            )?;
        }
        // Shared shader writes are reserved once per complete descriptor record, even
        // when two or more waves select disjoint lane tiles from that same record.
        if first != 0 {
            continue;
        }
        if g(0x34) != u32::MAX {
            proof.imm(
                "lane visibility bitset",
                arena.raw(g(0x34), lanes.div_ceil(32) as usize * 4)?,
            )?;
        }
        let row_count = g(0x50);
        let first = word(&render, 0x68);
        let [lod0, lod1, lod2] = [0x6c, 0x70, 0x74].map(|at| word(&render, at));
        let cat_end = word(&render, 0x78);
        if !(1..=8).contains(&row_count)
            || lod0 > lod1
            || lod1 > lod2
            || lod2 > cat_end
            || word(&render, 0x7c) != 0
            || word(&render, 0x80) > row_count
            || first.checked_add(cat_end).is_none_or(|sum| sum > row_count)
        {
            return Err(format!(
                "BFE7 group {i} render rows are outside measured metadata"
            ));
        }
        let rows = proof.imm("row metadata", arena.raw(g(0x4c), row_count as usize * 12)?)?;
        for local_k in 0..row_count {
            let slot = word(&render, 0x88)
                .checked_add(local_k)
                .filter(|id| *id < count_rows)
                .ok_or("BFE7 global row exceeds counter slots")?;
            if !global_rows.insert(slot) {
                return Err("BFE7 exact groups reuse a global row".into());
            }
            let counter = g(0x24)
                .checked_add(24 * local_k + 4)
                .ok_or("BFE7 group row offset overflows")?;
            let old = proof.rw("row atomic preimage", arena.raw(counter, 4)?)?;
            if word(&old, 0) != 0 {
                return Err("BFE7 row counter is not freshly initialized".into());
            }
            let at = local_k as usize * 12;
            let tag = word(&rows, at);
            let max_jobs = word(&rows, at + 4) & 0xffffff;
            let count = max_jobs
                .checked_mul(lanes)
                .ok_or("BFE7 reservation overflows")?;
            let effect = if tag == 0 {
                let agg = g(0x58)
                    .checked_add(16 * local_k)
                    .ok_or("BFE7 aggregate row offset overflows")?;
                let range = arena.raw(agg, 4)?;
                let before = word(&proof.rw("fallback aggregate preimage", range)?, 0);
                if before.checked_add(count).is_none() {
                    return Err("BFE7 combined fallback aggregate could wrap".into());
                }
                RowEffect::Fallback {
                    address: range.0,
                    before,
                }
            } else {
                if max_jobs > 1024 {
                    return Err("BFE7 jobs per lane exceed the packed append record field".into());
                }
                let delta = word(&rows, at + 8);
                let tag = tag | ((word(&rows, at + 4) >> 24) << 21) | (delta & 0x80000000);
                append_bound = append_bound
                    .checked_add(count)
                    .filter(|&total| total <= LIST_ROWS - first_record)
                    .ok_or("BFE7 total reservation exceeds 16-byte list capacity")?;
                RowEffect::Append {
                    tag,
                    instance_slot: g(0x44),
                    encoded_instance: g(0x48) >> 4,
                    delta,
                }
            };
            row_proofs.insert(
                slot,
                Row {
                    counter: arena.base + u64::from(counter),
                    lanes,
                    jobs_per_lane: max_jobs,
                    effect,
                },
            );
        }
        for at in [0x0c, 0x10, 0x14, 0x18] {
            if g(at) != u32::MAX {
                proof.rw(
                    "feedback capacity preimage",
                    arena.raw(g(at), lanes as usize * 4)?,
                )?;
            }
        }
    }
    if covered.values().any(|(count, end)| count != end) {
        return Err("BFE7 group list leaves incomplete active coverage".into());
    }
    let mut patches = Vec::new();
    let linear_slot = linear_slot.ok_or("BFE7 has no selected scene")?;
    for (slot, expected, size) in [
        (
            linear_slot,
            [0xc1600000, 0x0011c01f, 0x90060204, 0, 0x00700060, 0, 0],
            0xd900,
        ),
        (
            554,
            [0xc1600000, 0x007fc0ff, 0x90190204, 0, 0x00700090, 0, 0],
            0x2aad00,
        ),
    ] {
        let location = textures.element(slot, 1)?;
        let raw = proof.imm("occlusion descriptor", location)?;
        let desc = TSharp(std::array::from_fn(|i| word(&raw, 4 * i)));
        if [
            desc.0[1] & !0xff,
            desc.0[2],
            desc.0[3],
            desc.0[4],
            desc.0[5],
            desc.0[6],
            desc.0[7],
        ] != expected
        {
            return Err(format!("BFE7 occlusion slot {slot} has unexpected view"));
        }
        let surface = desc.surface(tile::format(22).unwrap(), desc.max_mip() + 1, 1)?;
        let layout = tile::Layout::new(&surface)?;
        if layout.total_size != size as u64 {
            return Err("BFE7 occlusion footprint differs".into());
        }
        if slot == linear_slot {
            continue;
        }
        proof.input(
            ReadKind::DepthPyramid,
            "occlusion physical mip chain",
            (desc.base_field(), size),
        )?;
        // The two exact standard R32 layouts retain the same physical bytes.
        let mut native = desc.0;
        native[2] |= 1 << 31;
        let patched = native
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        patches.push((
            Span {
                address: location.0,
                bytes: 32,
            },
            raw,
            patched,
        ));
    }
    let (addr, _) = args.element(0, 1)?;
    let arg_data = proof.input(
        ReadKind::InitializedArguments,
        "initialized argument YZ",
        (addr + 4, 8),
    )?;
    if [word(&arg_data, 0), word(&arg_data, 4)] != [1, 1]
        || word(
            &proof.output(
                ReadKind::InitializedArguments,
                "initialized argument X",
                (addr, 4),
            )?,
            0,
        ) != first_record
    {
        return Err("BFE7 argument bytes differ from the ordered append count and YZ".into());
    }
    for &slot in &global_rows {
        let data = proof.output(
            ReadKind::InitializedCounts,
            "initialized global counter",
            counts.element(slot, 1)?,
        )?;
        if word(&data, 0) != 0 {
            return Err("BFE7 selected counters have a stale preimage".into());
        }
    }
    if first_record != 0 {
        proof.input(
            ReadKind::AppendList,
            "retired predecessor list prefix",
            list.element(0, first_record)?,
        )?;
    }
    let list_start = list.base + u64::from(first_record) * 16;
    let list_end = list_start + u64::from(append_bound) * 16;
    let list_before = if append_bound > 0 {
        proof.output(
            ReadKind::AppendList,
            "list prefix preimage",
            list.element(first_record, append_bound)?,
        )?
    } else {
        Vec::new()
    };
    let first_untouched = first_record + append_bound;
    let remaining = LIST_ROWS - first_untouched;
    if remaining != 0 {
        proof.input(
            ReadKind::AppendList,
            "untouched list suffix preimage",
            list.element(first_untouched, remaining)?,
        )?;
    }
    let mut mapping = proof.seal()?;
    for (location, raw, native) in patches {
        mapping.patch_readonly(location, &raw, &native)?;
    }
    Ok(Plan {
        request: *request,
        code,
        mapping,
        args: args.base,
        first_record,
        list: list_start..list_end,
        list_before,
        count_plane: counts.base..counts.base + u64::from(count_rows) * 4,
        rows: row_proofs,
        writable_ranges: proof.writable_ranges(),
    })
}
