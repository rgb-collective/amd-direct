//! One-row 70F0 visibility completion, padding, and feedback on Raphael.

use super::{
    LIMITS, Proof, ReadKind, Request, Writeback, bfe7::Descriptor, checked, feedback_292f::written,
    ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const COMPLETION_70F0_SHADER_BYTES: usize = 3040 * 4;
const SHADER_SHA: &str = "9fd4c904872f4ba01410ca79821e451dc97cc3875031bf8972681e4bb78ac66d";
// The largest measured interval is 128 wave64 tiles. The shader compares a full DWORD
// lane ID and stores it in the low 16 bits of a list entry.
const MAX_LANES: u32 = 128 * 64;
const ARENA_BYTES: u32 = 0xae00000;
const PYRAMID_BYTES: usize = 0x2aad00;
const SENTINEL: u32 = 0x00cd_ffff;

struct Interval {
    lanes: u32,
    completion: u64,
    counter: u64,
    aggregate: u64,
    list: u64,
}

pub struct Completion70f0Plan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    intervals: Vec<Interval>,
    feedback: Vec<(u64, [u32; 2])>,
    writable_ranges: Vec<Range<u64>>,
}

impl Completion70f0Plan {
    /// Sorted maximum writes for checking queue aliases.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    fn dispatch(&self, code_va: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va,
            rsrc1: 0x402c02cc, // 52 allocated VGPRs, original wave64 and 512-byte LDS.
            rsrc2: self.request.rsrc[1],
            rsrc3: 0,
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: self.request.user.to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        *stream.dw.last_mut().expect("dispatch initiator") = self.request.initiator;
        stream.pad();
        stream
    }

    fn readback(&self, completed: &[CompletedRun<'_>]) -> Result<Vec<Writeback>, String> {
        let valid = self.mapping.readback(completed)?;
        let mut writes = Vec::new();
        for interval in &self.intervals {
            let completion = word(written(&valid, interval.completion, 4)?, 0);
            let counter = written(&valid, interval.counter, 4)?;
            let aggregate = written(&valid, interval.aggregate, 4)?;
            let list = written(&valid, interval.list, interval.lanes as usize * 4)?;
            let prefix =
                interval.checked_prefix(completion, word(counter, 0), word(aggregate, 0), list)?;
            writes.push(Writeback {
                guest_va: interval.list,
                bytes: list[..prefix].to_vec(),
            });
            if word(counter, 0) != 0 {
                for (guest_va, bytes) in
                    [(interval.counter, counter), (interval.aggregate, aggregate)]
                {
                    writes.push(Writeback {
                        guest_va,
                        bytes: bytes.to_vec(),
                    });
                }
            }
        }
        for &(address, old) in &self.feedback {
            let bytes = written(&valid, address, 8)?;
            let new = [word(bytes, 0), word(bytes, 4)];
            if !valid_feedback(old, new) {
                return Err(format!(
                    "70F0 feedback at {address:#x} violates OR/MIN semantics"
                ));
            }
            if new != old {
                writes.push(Writeback {
                    guest_va: address,
                    bytes: bytes.to_vec(),
                });
            }
        }
        writes.sort_unstable_by_key(|write| write.guest_va);
        Ok(writes)
    }
}

impl Interval {
    fn checked_prefix(
        &self,
        completion: u32,
        counter: u32,
        aggregate: u32,
        list: &[u8],
    ) -> Result<usize, String> {
        let lanes = self.lanes as usize;
        if list.len() != lanes * 4 {
            return Err("70F0 lane-list readback has the wrong length".into());
        }
        let records = list.chunks_exact(4);
        let count = records
            .clone()
            .position(|record| word(record, 0) == SENTINEL)
            .unwrap_or(lanes);
        let end = (count + 16).min(lanes);
        if completion != 0
            || counter != count.div_ceil(16) as u32
            || aggregate != counter
            || records
                .clone()
                .skip(count)
                .take(end - count)
                .any(|record| word(record, 0) != SENTINEL)
            || list[end * 4..].iter().any(|&byte| byte != 0)
        {
            return Err(format!(
                "70F0 list {:#x} has inconsistent completion, round-up, aggregate or padding",
                self.list
            ));
        }
        let mut seen = vec![false; lanes];
        for record in records.take(count) {
            let lane = (word(record, 0) & 0xffff) as usize;
            if lane >= lanes || std::mem::replace(&mut seen[lane], true) {
                return Err(format!(
                    "70F0 list {:#x} repeated or exceeded lane {lane}",
                    self.list
                ));
            }
        }
        Ok(end * 4)
    }
}

fn valid_feedback([old_or, old_min]: [u32; 2], [new_or, new_min]: [u32; 2]) -> bool {
    [old_or, old_or | 0x16, old_or | 0x17].contains(&new_or) && new_min <= old_min
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let [groups, y, z] = request.groups;
    if !(1..=LIMITS.spans).contains(&(groups as usize))
        || [y, z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c02cb, 0x808e, 0]
        || request.user[6] != 0
    {
        return Err("70F0 launch differs from the measured wave64 LDS profile".into());
    }
    if shader.len() != COMPLETION_70F0_SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA
    {
        return Err("70F0 original program digest differs".into());
    }
    let original = shader
        .chunks_exact(4)
        .map(|bytes| word(bytes, 0))
        .collect::<Vec<_>>();
    let code = rdna2::lower(&original)?;
    rdna2::verify(&original, &code)?;
    if (
        code.code.len(),
        code.vgprs,
        code.mads,
        code.branches,
        code.pc_relocs,
        code.image_sample_adjustments,
    ) != (3760, 49, 288, 185, 0, 0)
        || !code.islands.is_empty()
    {
        return Err("70F0 requires an unverified native shader transformation".into());
    }
    Ok(code)
}

/// Seal the recorded 70F0 launch using the latest ordered arena, depth and
/// feedback preimages. The caller supplies bytes retired by earlier ACE stages.
pub fn prepare_70f0(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Completion70f0Plan, String> {
    let code = lower(request, shader)?;
    let mut proof = Proof::new(read);
    let root = |slot, size| {
        let addr = ptr(request.user[slot], request.user[slot + 1]);
        checked(addr, size, 8).map(|addr| (addr, size))
    };
    let global = proof.imm("70F0 global root", root(0, 0x30)?)?;
    let shared = proof.imm("70F0 shared root", root(2, 0x1160)?)?;
    let local = proof.imm("70F0 local root", root(4, 0x58)?)?;
    let arena = Descriptor::get(&shared, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&shared, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("70F0 arena aliases differ".into());
    }
    let transform = ptr(word(&local, 0x50), word(&local, 0x54));
    proof.imm("70F0 view transform", (transform, 0x1a0))?;
    let constants = Descriptor::get(&shared, 0x100, 20, Some(1), 0x5204)?;
    let limits = proof.imm("70F0 depth controls", constants.element(0, 1)?)?;
    if [word(&limits, 0), word(&limits, 4)] != [128, 72] {
        return Err("70F0 depth controls differ from the measured extent".into());
    }
    for (offset, stride, role) in [
        (0x90, 44, "70F0 feedback scale"),
        (0x4f0, 248, "70F0 foliage controls"),
    ] {
        let buffer = Descriptor::get(&shared, offset, stride, Some(1), 0x5204)?;
        proof.imm(role, buffer.element(0, 1)?)?;
    }

    let meshes = Descriptor::get(&global, 0x20, 16, Some(0x30000), 0x5204)?;
    let textures = Descriptor::get(&global, 0x10, 32, Some(0x20000), 0x5204)?;
    let objects = Descriptor::get(&shared, 0x590, 48, Some(0x4e20), 0x5204)?;
    let cameras = Descriptor::get(&shared, 0x1d0, 64, Some(0x1388), 0x5204)?;
    let entries = Descriptor::get(&shared, 0, 64, Some(1024), 0x5204)?;
    let entries = proof.imm("70F0 feedback object table", entries.element(0, 1024)?)?;
    let feedback = Descriptor::get(&local, 0x40, 8, Some(802), 0x5204)?;
    let group_count = request.groups[0];
    let groups = Descriptor::get(&local, 0, 4, Some(group_count), 0x5204)?;
    let offsets = proof.imm("70F0 dispatch group table", groups.element(0, group_count)?)?;

    let mut intervals = Vec::new();
    let mut covered = BTreeMap::new();
    let mut feedback_indices = BTreeSet::new();
    let mut dead_reads = Vec::new();
    let mut depth_slots = None;
    for group in 0..group_count {
        let offset = word(&offsets, group as usize * 4);
        let record = proof.imm("70F0 group record", arena.raw(offset, 0x5c)?)?;
        let get = |at| word(&record, at);
        let scene = proof.imm("70F0 scene record", arena.raw(get(0), 0x3cc)?)?;
        let render = proof.imm("70F0 render record", arena.raw(get(8), 0x88)?)?;
        let slots = [word(&scene, 0x39c), word(&scene, 0x3a0)];
        // Both image paths use the tiled pyramid when the second index is nonzero.
        // The first index remains a bounded, unused fallback for this scene.
        if get(0) != get(4)
            || [word(&scene, 4), word(&scene, 0x114), word(&scene, 0x374)] != [6, 0x160, 0]
            || slots[1] == 0
            || textures.element(slots[0], 1).is_err()
            || depth_slots
                .replace(slots)
                .is_some_and(|prior| prior != slots)
        {
            return Err("70F0 scene enables an unverified split or depth path".into());
        }
        let object = proof.imm("70F0 object record", objects.element(get(0x38), 1)?)?;
        proof.imm(
            "70F0 camera record",
            cameras.element(word(&object, 8) >> 16, 1)?,
        )?;

        let lanes = get(0x40);
        let first = (group * 64)
            .checked_sub(get(0x3c))
            .ok_or("70F0 lane base underflows")?;
        if !(1..=MAX_LANES).contains(&lanes)
            || first >= lanes
            || !first.is_multiple_of(64)
            || get(0x28) == 0
            || get(0x2c) != u32::MAX
        {
            return Err("70F0 lane partition or packed stream differs".into());
        }
        let active = (lanes - first).min(64);
        let previous = covered.entry(offset).or_insert((lanes, 0));
        if *previous != (lanes, first) {
            return Err("70F0 logical lane tiles overlap or leave a gap".into());
        }
        previous.1 += active;
        let view = proof.imm(
            "70F0 packed instance descriptor",
            meshes.element(get(0x28), 1)?,
        )?;
        let view = Descriptor::get(&view, 0, 16, Some(lanes), 0x5204)?;
        let packed = proof.imm("70F0 packed instance records", view.element(first, active)?)?;
        for instance in packed.chunks_exact(16) {
            let raw = word(instance, 12);
            if raw <= 0xffff || raw >> 16 >= 1024 {
                return Err(
                    "70F0 packed feedback object selector differs from the measured route".into(),
                );
            }
            let at = (raw >> 16) as usize * 64 + 24;
            let index = u16::from_le_bytes(entries[at..at + 2].try_into().unwrap());
            if index >= 802 {
                return Err("70F0 feedback index exceeds its declared table".into());
            }
            feedback_indices.insert(u32::from(index));
        }
        if first != 0 {
            continue;
        }

        let [r68, r6c, r70, r74, r78, r7c, r80, r84] =
            std::array::from_fn(|i| word(&render, 0x68 + 4 * i));
        if (r68, r6c, r70, r74, r78, r7c, r84) != (0, 1, 1, 1, 1, 0, 1)
            || r80 > 1
            || [get(0x10), get(0x14), get(0x18)] != [u32::MAX; 3]
            || get(0x0c) == u32::MAX
        {
            return Err("70F0 completion needs one active row and one list".into());
        }
        let counter_base = get(0x24);
        let arena_word = |add| {
            counter_base
                .checked_add(add)
                .ok_or_else(|| "70F0 row offset overflows".into())
                .and_then(|offset| arena.raw(offset, 4))
        };
        let completion = arena_word(24)?;
        let counter = arena_word(4)?;
        let dead_read = arena_word(28)?;
        if completion.0 / 4096 != (dead_read.0 + 3) / 4096 {
            return Err("70F0 dormant secondary count crosses the mapped completion page".into());
        }
        // The finalizer reads row 1 for other categories, whose absent list bases
        // predicate away every use. The bounded read remains in the completion page.
        dead_reads.push(dead_read.0..dead_read.0 + 4);
        let aggregate = arena.raw(get(0x58), 4)?;
        let list = arena.raw(get(0x0c), lanes as usize * 4)?;
        let weight = proof.imm("70F0 row weight", arena.raw(get(0x54), 4)?)?;
        if word(&weight, 0) != 1 {
            return Err("70F0 row weight differs from the measured unit weight".into());
        }
        for (role, range) in [
            ("70F0 completion preimage", completion),
            ("70F0 row count preimage", counter),
            ("70F0 aggregate preimage", aggregate),
            ("70F0 lane list preimage", list),
        ] {
            if proof.rw(role, range)?.iter().any(|&byte| byte != 0) {
                return Err(format!("{role} must contain the measured zero state"));
            }
        }
        intervals.push(Interval {
            lanes,
            completion: completion.0,
            counter: counter.0,
            aggregate: aggregate.0,
            list: list.0,
        });
    }
    if covered.values().any(|(lanes, end)| lanes != end) {
        return Err("70F0 group table leaves incomplete lane coverage".into());
    }

    let feedback = feedback_indices
        .into_iter()
        .map(|index| {
            let range = feedback.element(index, 1)?;
            let before = proof.output(
                ReadKind::FeedbackState,
                "70F0 ordered feedback entry",
                range,
            )?;
            Ok((range.0, [word(&before, 0), word(&before, 4)]))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let writable_ranges = proof.writable_ranges();
    if dead_reads.iter().any(|r| {
        writable_ranges
            .iter()
            .any(|w| r.start < w.end && w.start < r.end)
    }) {
        return Err("70F0 dormant count aliases a write".into());
    }

    let [_, pyramid_slot] = depth_slots.ok_or("70F0 has no checked depth slots")?;
    let location = textures.element(pyramid_slot, 1)?;
    let raw = proof.imm("70F0 sampled depth descriptor", location)?;
    let depth = TSharp(std::array::from_fn(|i| word(&raw, 4 * i)));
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
        return Err("70F0 sampled depth is outside the checked R32F pyramid profile".into());
    }
    let layout = tile::Layout::new(&depth.surface(
        tile::format(22).ok_or("R32F layout missing")?,
        10,
        1,
    )?)?;
    if layout.total_size != PYRAMID_BYTES as u64
        || !depth
            .base_field()
            .is_multiple_of(u64::from(layout.base_align))
    {
        return Err("70F0 depth mip footprint differs".into());
    }
    proof.input(
        ReadKind::DepthPyramid,
        "70F0 ordered depth pyramid",
        (depth.base_field(), PYRAMID_BYTES),
    )?;
    let mut mapping = proof.seal()?;
    let mut patched = raw.clone();
    patched[11] |= 0x80; // GFX1036 RESOURCE_LEVEL.
    mapping.patch_readonly(
        Span {
            address: location.0,
            bytes: 32,
        },
        &raw,
        &patched,
    )?;
    Ok(Completion70f0Plan {
        request: *request,
        code,
        mapping,
        intervals,
        feedback,
        writable_ranges,
    })
}

/// Return the fenced counters, original-order lists and changed feedback rows.
pub fn execute_70f0(device: &Device, plan: &Completion70f0Plan) -> Result<Vec<Writeback>, String> {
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

    #[test]
    fn padding_writes_sixteen_sentinels_after_an_aligned_live_count() {
        let interval = Interval {
            lanes: 35,
            completion: 0x1000,
            counter: 0x2000,
            aggregate: 0x3000,
            list: 0x4000,
        };
        let mut entries = (0..16)
            .rev()
            .chain([SENTINEL; 16])
            .chain([0; 3])
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(interval.checked_prefix(0, 1, 1, &entries).unwrap(), 128);
        assert!(interval.checked_prefix(1, 1, 1, &entries).is_err());
        assert!(interval.checked_prefix(0, 2, 1, &entries).is_err());
        assert!(interval.checked_prefix(0, 1, 2, &entries).is_err());
        entries[31 * 4..32 * 4].fill(0);
        assert!(interval.checked_prefix(0, 1, 1, &entries).is_err());
        assert!(valid_feedback([0x80, 10], [0x97, 9]));
        assert!(!valid_feedback([0x80, 10], [0x91, 9]));
        assert!(!valid_feedback([0x80, 10], [0x97, 11]));
    }
}
