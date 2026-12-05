//! Bounded unsplit lane-list and weighted-counter visibility on Raphael.

use super::{
    LIMITS, Proof, ReadKind, Request, Writeback, bfe7::Descriptor, checked, ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range};

pub const WEIGHTED_691B_SHADER_BYTES: usize = 3120 * 4;
// The shader packs the lane index into the low 16 bits of each list entry.
const MAX_LANES: u32 = u16::MAX as u32 + 1;
const ARENA_BYTES: u32 = 0xae00000;
const DEPTH_BYTES: usize = 0x2aad00;
const SHA: &str = "2d76844ea38dc600307924669dc1465644754356e9fafb8929b44c7bdc599b09";

struct Interval {
    counter: u64,
    aggregate: u64,
    aggregate_before: u32,
    weight: u32,
    list: u64,
    list_before: Vec<u8>,
}

pub struct Weighted691bPlan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    intervals: Vec<Interval>,
    writable_ranges: Vec<Range<u64>>,
}

impl Weighted691bPlan {
    /// Exact, sorted maximum writes for alias and publication checks.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    fn dispatch(&self, code_va: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va,
            rsrc1: 0x402c020a,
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
        let mut published = Vec::new();
        for interval in &self.intervals {
            let counter = written(&valid, interval.counter, 4)?;
            let aggregate = written(&valid, interval.aggregate, 4)?;
            let list = written(&valid, interval.list, interval.list_before.len())?;
            let prefix = interval.check(word(counter, 0), word(aggregate, 0), list)?;
            if prefix != 0 {
                for (guest_va, bytes) in [
                    (interval.counter, counter),
                    (interval.aggregate, aggregate),
                    (interval.list, &list[..prefix]),
                ] {
                    published.push(Writeback {
                        guest_va,
                        bytes: bytes.to_vec(),
                    });
                }
            }
        }
        published.sort_unstable_by_key(|span| span.guest_va);
        Ok(published)
    }
}

impl Interval {
    fn check(&self, count: u32, aggregate: u32, list: &[u8]) -> Result<usize, String> {
        let capacity = self.list_before.len() / 4;
        if count as usize > capacity
            || aggregate
                != self
                    .aggregate_before
                    .wrapping_add(count.wrapping_mul(self.weight))
        {
            return Err(format!(
                "691B counter {:#x} and weighted aggregate disagree",
                self.counter
            ));
        }
        let prefix = count as usize * 4;
        if list.get(prefix..) != Some(&self.list_before[prefix..]) {
            return Err(format!(
                "691B list {:#x} changed after the completed prefix",
                self.list
            ));
        }
        let mut seen = vec![false; capacity];
        for entry in list[..prefix].chunks_exact(4) {
            let lane = (word(entry, 0) & 0xffff) as usize;
            if lane >= capacity || std::mem::replace(&mut seen[lane], true) {
                return Err(format!(
                    "691B list {:#x} repeated or exceeded lane {lane}",
                    self.list
                ));
            }
        }
        Ok(prefix)
    }
}

fn written(writes: &[windows::Writeback], address: u64, bytes: usize) -> Result<&[u8], String> {
    let index = writes.partition_point(|write| write.address <= address);
    let write = writes
        .get(index.wrapping_sub(1))
        .ok_or("691B output span is absent")?;
    let at = usize::try_from(address - write.address).map_err(|_| "691B output offset overflow")?;
    at.checked_add(bytes)
        .and_then(|end| write.bytes.get(at..end))
        .ok_or_else(|| format!("691B output {address:#x}+{bytes:#x} exceeds its checked span"))
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let [groups, y, z] = request.groups;
    if !(1..=LIMITS.spans).contains(&(groups as usize))
        || [y, z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c0209, 0x8e, 0]
        || request.user[6] != 0
    {
        return Err("691B launch differs from the measured wave64 program".into());
    }
    if shader.len() != WEIGHTED_691B_SHADER_BYTES || format!("{:x}", Sha256::digest(shader)) != SHA
    {
        return Err("691B original program digest differs".into());
    }
    let words = shader
        .chunks_exact(4)
        .map(|b| word(b, 0))
        .collect::<Vec<_>>();
    let code = rdna2::lower(&words)?;
    rdna2::verify(&words, &code)?;
    if (
        code.code.len(),
        code.vgprs,
        code.mads,
        code.branches,
        code.pc_relocs,
        code.image_sample_adjustments,
    ) != (3840, 41, 285, 199, 0, 0)
        || !code.islands.is_empty()
    {
        return Err("691B native code needs an unverified lowering".into());
    }
    Ok(code)
}

/// Seal the recorded 691B route using current, ordered guest bytes. The caller
/// authenticates the retired pyramid and disjoint preceding queue writes.
pub fn prepare_691b(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Weighted691bPlan, String> {
    let code = lower(request, shader)?;
    let mut proof = Proof::new(read);
    let root = |slot, size| {
        let address = ptr(request.user[slot], request.user[slot + 1]);
        checked(address, size, 8).map(|address| (address, size))
    };
    let global = proof.imm("691B global root", root(0, 0x30)?)?;
    let shared = proof.imm("691B shared root", root(2, 0x1160)?)?;
    let local = proof.imm("691B local root", root(4, 0x58)?)?;
    let arena = Descriptor::get(&shared, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&shared, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("691B vertex read arena differs from the output arena".into());
    }
    let transforms = ptr(word(&local, 0x50), word(&local, 0x54));
    proof.imm("691B view transform", (transforms, 0x1a0))?;
    let limits = Descriptor::get(&shared, 0x100, 20, Some(1), 0x5204)?;
    let limits = proof.imm("691B depth controls", limits.element(0, 1)?)?;
    if [word(&limits, 0), word(&limits, 4)] != [128, 72] {
        return Err("691B depth controls differ from the measured extent".into());
    }
    let foliage = Descriptor::get(&shared, 0x4f0, 248, Some(1), 0x5204)?;
    proof.imm("691B foliage controls", foliage.element(0, 1)?)?;
    let geometry = Descriptor::get(&global, 0x20, 16, Some(0x30000), 0x5204)?;
    let textures = Descriptor::get(&global, 0x10, 32, Some(0x20000), 0x5204)?;
    let objects = Descriptor::get(&shared, 0x590, 48, Some(0x4e20), 0x5204)?;
    let cameras = Descriptor::get(&shared, 0x1d0, 64, Some(0x1388), 0x5204)?;
    let selectors = Descriptor::get(&shared, 0x3c0, 0x390, Some(0xbb8), 0x5204)?;
    Descriptor::get(&shared, 0x170, 16, Some(0x7d), 0x5204)?;
    let group_count = request.groups[0];
    let groups = Descriptor::get(&local, 0, 4, Some(group_count), 0x5204)?;
    let group_offsets = proof.imm("691B group table", groups.element(0, group_count)?)?;
    let mut intervals = Vec::new();
    let mut covered = BTreeMap::new();
    let mut depth_slots = None;
    for group in 0..group_count {
        let offset = word(&group_offsets, group as usize * 4);
        let record = proof.imm("691B group record", arena.raw(offset, 0x5c)?)?;
        let get = |at| word(&record, at);
        let scene = proof.imm("691B primary scene", arena.raw(get(0), 0x3cc)?)?;
        let render = proof.imm("691B render record", arena.raw(get(8), 0x84)?)?;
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
            return Err("691B scene enables an unverified split or depth path".into());
        }
        let object = proof.imm("691B object record", objects.element(get(0x38), 1)?)?;
        proof.imm(
            "691B camera record",
            cameras.element(word(&object, 8) >> 16, 1)?,
        )?;
        let (selector, _) = selectors.element(word(&object, 0x18) >> 16, 1)?;
        let count = proof.imm("691B selector count", (selector + 0x50, 4))?;
        if word(&count, 0) != 0 {
            return Err("691B per-view selector expansion is outside the verified profile".into());
        }

        let lanes = get(0x40);
        let first = (group * 64)
            .checked_sub(get(0x3c))
            .ok_or("691B lane base underflows")?;
        if !(1..=MAX_LANES).contains(&lanes)
            || first >= lanes
            || !first.is_multiple_of(64)
            || get(0x28) == 0
            || get(0x2c) != u32::MAX
        {
            return Err("691B lane partition or packed instance stream differs".into());
        }
        let active = (lanes - first).min(64);
        let coverage = covered.entry(offset).or_insert((lanes, 0));
        if *coverage != (lanes, first) {
            return Err("691B logical group lane tiles overlap or leave a gap".into());
        }
        coverage.1 += active;
        let instance = proof.imm("691B instance descriptor", geometry.element(get(0x28), 1)?)?;
        let instance = Descriptor::get(&instance, 0, 16, Some(lanes), 0x5204)?;
        proof.imm(
            "691B packed instance records",
            instance.element(first, active)?,
        )?;
        if first != 0 {
            continue;
        }

        let base = word(&render, 0x68);
        let endpoints = [
            0,
            word(&render, 0x6c),
            word(&render, 0x70),
            word(&render, 0x74),
            word(&render, 0x78),
        ];
        let rows = get(0x50);
        if !(1..=8).contains(&rows)
            || !endpoints.is_sorted()
            || base.checked_add(endpoints[4]).is_none_or(|end| end > rows)
            || word(&render, 0x7c) != 0
            || word(&render, 0x80) > rows
        {
            return Err("691B interval endpoints exceed the measured row layout".into());
        }
        // The measured unsplit route chooses this category directly. A transition
        // can add an adjacent category, and each has its own list and counter.
        for (category, pair) in endpoints.windows(2).enumerate() {
            let list = get(0xc + category * 4);
            if pair[0] == pair[1] || list == u32::MAX {
                continue;
            }
            if pair[1] - pair[0] != 1 {
                return Err("691B needs the measured single-row weighted interval".into());
            }
            let row = base + pair[0];
            let weight = get(0x54)
                .checked_add(row * 4)
                .ok_or("691B weight offset overflows")?;
            let counter = get(0x24)
                .checked_add(row * 24 + 4)
                .ok_or("691B counter offset overflows")?;
            let aggregate = get(0x58)
                .checked_add(row * 16)
                .ok_or("691B aggregate offset overflows")?;
            let counter = arena.raw(counter, 4)?;
            let aggregate = arena.raw(aggregate, 4)?;
            let list = arena.raw(list, lanes as usize * 4)?;
            if word(&proof.rw("691B interval counter preimage", counter)?, 0) != 0 {
                return Err("691B list interval counter was not freshly initialized".into());
            }
            intervals.push(Interval {
                counter: counter.0,
                aggregate: aggregate.0,
                aggregate_before: word(&proof.rw("691B aggregate preimage", aggregate)?, 0),
                weight: word(&proof.imm("691B row weight", arena.raw(weight, 4)?)?, 0),
                list: list.0,
                list_before: proof.rw("691B lane list preimage", list)?,
            });
        }
    }
    if covered.values().any(|(lanes, end)| lanes != end) {
        return Err("691B group table leaves incomplete lane coverage".into());
    }

    let [_, pyramid_slot] = depth_slots.ok_or("691B has no checked depth slots")?;
    let location = textures.element(pyramid_slot, 1)?;
    let raw = proof.imm("691B sampled depth descriptor", location)?;
    let depth = TSharp(std::array::from_fn(|i| word(&raw, i * 4)));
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
        return Err("691B sampled depth is not the verified tiled R32F pyramid".into());
    }
    let layout = tile::Layout::new(&depth.surface(
        tile::format(22).ok_or("R32F layout missing")?,
        10,
        1,
    )?)?;
    if layout.total_size != DEPTH_BYTES as u64
        || !depth
            .base_field()
            .is_multiple_of(u64::from(layout.base_align))
    {
        return Err("691B depth mip footprint differs".into());
    }
    proof.input(
        ReadKind::DepthPyramid,
        "691B ordered depth pyramid",
        (depth.base_field(), DEPTH_BYTES),
    )?;
    let mut mapping = proof.seal()?;
    let mut native = raw.clone();
    native[11] |= 0x80; // GFX1036 RESOURCE_LEVEL bit.
    mapping.patch_readonly(
        Span {
            address: location.0,
            bytes: 32,
        },
        &raw,
        &native,
    )?;
    Ok(Weighted691bPlan {
        request: *request,
        code,
        mapping,
        intervals,
        writable_ranges: proof.writable_ranges(),
    })
}

/// Run only the sealed launch and return the checked counter, aggregate, and
/// active list bytes in native reservation order after the Vulkan-free fence.
pub fn execute_691b(device: &Device, plan: &Weighted691bPlan) -> Result<Vec<Writeback>, String> {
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
    fn retirement_checks_weight_count_unique_lanes_and_the_original_suffix() {
        let interval = Interval {
            counter: 0x1000,
            aggregate: 0x2000,
            aggregate_before: u32::MAX - 7,
            weight: 5,
            list: 0x3000,
            list_before: vec![0x39; 12],
        };
        let record = |words: [u32; 2]| {
            let mut list = interval.list_before.clone();
            list[..4].copy_from_slice(&words[0].to_le_bytes());
            list[4..8].copy_from_slice(&words[1].to_le_bytes());
            list
        };
        let a = record([0x80070002, 0x90010001]);
        let b = record([0x90010001, 0x80070002]);
        assert_eq!(interval.check(2, 2, &a).unwrap(), 8);
        assert_eq!(interval.check(2, 2, &b).unwrap(), 8);
        assert!(interval.check(2, 3, &a).is_err());
        assert!(interval.check(4, 12, &a).is_err());
        assert!(interval.check(2, 2, &record([2, 0x190001])).is_ok());
        assert!(interval.check(2, 2, &record([2, 0x190002])).is_err());
        assert!(interval.check(2, 2, &record([1, 3])).is_err());
        let mut bad_tail = a;
        bad_tail[10] ^= 1;
        assert!(interval.check(2, 2, &bad_tail).is_err());
    }
}
