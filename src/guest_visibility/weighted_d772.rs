//! Measured D772 unsplit lane-list and weighted visibility on Raphael.

use super::{
    LIMITS, Proof, ReadKind, Request, Writeback, bfe7::Descriptor, checked, ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range};

pub const WEIGHTED_D772_SHADER_BYTES: usize = 3136 * 4;
// Both lane-list stores put the relative lane index in the low 16 bits.
const MAX_LANES: u32 = u16::MAX as u32 + 1;
const ARENA_BYTES: u32 = 0xae00000;
const DEPTH_BYTES: usize = 0x2aad00;
const SHA: &str = "efda25d30590051112210c17536e603288a49e91c55c4268565b1fdde60b920c";

const NATIVE_SHA: &str = "57a31045051c0a03063a818ce1205a1b67de3191fcedf2ee8533909ba766e608";

struct WeightedRow {
    counter: u64,
    counter_before: u32,
    aggregate: u64,
    aggregate_before: u32,
    weight: u32,
}

struct Interval {
    rows: Vec<WeightedRow>,
    list: u64,
    list_before: Vec<u8>,
}

pub struct WeightedD772Plan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    intervals: Vec<Interval>,
    writable_ranges: Vec<Range<u64>>,
}

impl WeightedD772Plan {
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
        self.checked_writes(&valid)
    }

    fn checked_writes(&self, valid: &[windows::Writeback]) -> Result<Vec<Writeback>, String> {
        let mut published = Vec::new();
        for interval in &self.intervals {
            // Only the first counter returns the list reservation index. Every
            // later row in this interval receives the same increment.
            let count = word(written(valid, interval.rows[0].counter, 4)?, 0);
            let list = written(valid, interval.list, interval.list_before.len())?;
            let prefix = interval.check_list(count, list)?;
            for row in &interval.rows {
                let counter = written(valid, row.counter, 4)?;
                let aggregate = written(valid, row.aggregate, 4)?;
                row.check(count, counter, aggregate)?;
                if prefix != 0 {
                    published.push(Writeback {
                        guest_va: row.counter,
                        bytes: counter.to_vec(),
                    });
                    published.push(Writeback {
                        guest_va: row.aggregate,
                        bytes: aggregate.to_vec(),
                    });
                }
            }
            if prefix != 0 {
                published.push(Writeback {
                    guest_va: interval.list,
                    bytes: list[..prefix].to_vec(),
                });
            }
        }
        published.sort_unstable_by_key(|span| span.guest_va);
        Ok(published)
    }
}

impl WeightedRow {
    fn check(&self, count: u32, counter: &[u8], aggregate: &[u8]) -> Result<(), String> {
        if self.counter_before.checked_add(count) != Some(word(counter, 0))
            || word(aggregate, 0)
                != self
                    .aggregate_before
                    .wrapping_add(count.wrapping_mul(self.weight))
        {
            return Err(format!(
                "D772 counter {:#x} and weighted aggregate disagree",
                self.counter
            ));
        }
        Ok(())
    }
}

impl Interval {
    fn check_list(&self, count: u32, list: &[u8]) -> Result<usize, String> {
        let capacity = self.list_before.len() / 4;
        if count as usize > capacity {
            return Err(format!(
                "D772 list {:#x} exceeds its reserved capacity",
                self.list
            ));
        }
        let prefix = count as usize * 4;
        if list.get(prefix..) != Some(&self.list_before[prefix..]) {
            return Err(format!(
                "D772 list {:#x} changed after the completed prefix",
                self.list
            ));
        }
        let mut seen = vec![false; capacity];
        for entry in list[..prefix].chunks_exact(4) {
            let lane = (word(entry, 0) & 0xffff) as usize;
            if lane >= capacity || std::mem::replace(&mut seen[lane], true) {
                return Err(format!(
                    "D772 list {:#x} repeated or exceeded lane {lane}",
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
        .ok_or("D772 output span is absent")?;
    let at = usize::try_from(address - write.address).map_err(|_| "D772 output offset overflow")?;
    at.checked_add(bytes)
        .and_then(|end| write.bytes.get(at..end))
        .ok_or_else(|| format!("D772 output {address:#x}+{bytes:#x} exceeds its checked span"))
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
        return Err("D772 launch differs from the measured wave64 program".into());
    }
    if shader.len() != WEIGHTED_D772_SHADER_BYTES || format!("{:x}", Sha256::digest(shader)) != SHA
    {
        return Err("D772 original program digest differs".into());
    }
    let words = shader
        .chunks_exact(4)
        .map(|b| word(b, 0))
        .collect::<Vec<_>>();
    let code = rdna2::lower(&words)?;
    rdna2::verify(&words, &code)?;
    let mut digest = Sha256::new();
    for word in &code.code {
        digest.update(word.to_le_bytes());
    }
    if code.code.len() != 3856
        || code.vgprs != 41
        || code.pc_relocs != 0
        || code.image_sample_adjustments != 0
        || !code.islands.is_empty()
        || format!("{:x}", digest.finalize()) != NATIVE_SHA
    {
        return Err("D772 native code needs an unverified lowering".into());
    }
    Ok(code)
}

/// Seal the recorded D772 route using current, ordered guest bytes. The caller
/// authenticates the retired pyramid and disjoint preceding queue writes.
pub fn prepare_d772(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<WeightedD772Plan, String> {
    let code = lower(request, shader)?;
    let mut proof = Proof::new(read);
    let root = |slot, size| {
        let address = ptr(request.user[slot], request.user[slot + 1]);
        checked(address, size, 8).map(|address| (address, size))
    };
    let global = proof.imm("D772 global root", root(0, 0x30)?)?;
    let shared = proof.imm("D772 shared root", root(2, 0x1160)?)?;
    let local = proof.imm("D772 local root", root(4, 0x58)?)?;
    let arena = Descriptor::get(&shared, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&shared, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("D772 vertex read arena differs from the output arena".into());
    }
    let transforms = ptr(word(&local, 0x50), word(&local, 0x54));
    proof.imm("D772 view transform", (transforms, 0x1a0))?;
    let limits = Descriptor::get(&shared, 0x100, 20, Some(1), 0x5204)?;
    let limits = proof.imm("D772 depth controls", limits.element(0, 1)?)?;
    let depth_controls = std::array::from_fn::<_, 5, _>(|i| word(&limits, i * 4));
    if !matches!(
        depth_controls,
        [128, 72, 0x3e19999a, 0x461c4000, 0x3e199a31]
            | [128, 72, 0x3d4ccccd, 0x461c4000, 0x3d4ccd10]
    ) {
        return Err("D772 depth controls differ from the measured extent".into());
    }
    let foliage = Descriptor::get(&shared, 0x4f0, 248, Some(1), 0x5204)?;
    proof.imm("D772 foliage controls", foliage.element(0, 1)?)?;
    let geometry = Descriptor::get(&global, 0x20, 16, Some(0x30000), 0x5204)?;
    let textures = Descriptor::get(&global, 0x10, 32, Some(0x20000), 0x5204)?;
    let objects = Descriptor::get(&shared, 0x590, 48, Some(0x4e20), 0x5204)?;
    let cameras = Descriptor::get(&shared, 0x1d0, 64, Some(0x1388), 0x5204)?;
    let selectors = Descriptor::get(&shared, 0x3c0, 0x390, Some(0xbb8), 0x5204)?;
    Descriptor::get(&shared, 0x170, 16, Some(0x7d), 0x5204)?;
    let group_count = request.groups[0];
    let groups = Descriptor::get(&local, 0, 4, Some(group_count), 0x5204)?;
    let group_offsets = proof.imm("D772 group table", groups.element(0, group_count)?)?;
    let mut intervals = Vec::new();
    let mut covered = BTreeMap::new();
    let mut depth_slots = None;
    for group in 0..group_count {
        let offset = word(&group_offsets, group as usize * 4);
        let record = proof.imm("D772 group record", arena.raw(offset, 0x5c)?)?;
        let get = |at| word(&record, at);
        let scene = proof.imm("D772 primary scene", arena.raw(get(0), 0x3cc)?)?;
        let render = proof.imm("D772 render record", arena.raw(get(8), 0x84)?)?;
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
            return Err("D772 scene enables an unverified split or depth path".into());
        }
        let object = proof.imm("D772 object record", objects.element(get(0x38), 1)?)?;
        proof.imm(
            "D772 camera record",
            cameras.element(word(&object, 8) >> 16, 1)?,
        )?;
        let (selector, _) = selectors.element(word(&object, 0x18) >> 16, 1)?;
        let count = proof.imm("D772 selector count", (selector + 0x50, 4))?;
        let flags = proof.imm("D772 selector flags", (selector + 0x7c, 4))?;
        if word(&count, 0) != 0 || !matches!(word(&flags, 0), 0 | u32::MAX) {
            return Err("D772 per-view selector expansion is outside the verified profile".into());
        }

        let lanes = get(0x40);
        let first = (group * 64)
            .checked_sub(get(0x3c))
            .ok_or("D772 lane base underflows")?;
        if !(1..=MAX_LANES).contains(&lanes)
            || first >= lanes
            || !first.is_multiple_of(64)
            || get(0x34) != u32::MAX
            || get(0x28) == 0
            || get(0x2c) != u32::MAX
        {
            return Err(format!(
                "D772 workgroup {group} record {offset:#x} has invalid lane range {first}..{lanes} or packed instance slots"
            ));
        }
        let active = (lanes - first).min(64);
        let coverage = covered.entry(offset).or_insert((lanes, 0));
        if *coverage != (lanes, first) {
            return Err("D772 logical group lane tiles overlap or leave a gap".into());
        }
        coverage.1 += active;
        let instance = proof.imm("D772 instance descriptor", geometry.element(get(0x28), 1)?)?;
        let instance = Descriptor::get(&instance, 0, 16, Some(lanes), 0x5204)?;
        proof.imm(
            "D772 packed instance records",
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
        if !(1..=24).contains(&rows)
            || !endpoints.is_sorted()
            || base.checked_add(endpoints[4]).is_none_or(|end| end > rows)
            || word(&render, 0x7c) != 0
            || word(&render, 0x80) != rows
        {
            return Err("D772 interval endpoints exceed the measured row layout".into());
        }
        // The measured unsplit route chooses this category directly. A transition
        // can add an adjacent category, and each has its own list and counter.
        for (category, pair) in endpoints.windows(2).enumerate() {
            let list = get(0xc + category * 4);
            if pair[0] == pair[1] || list == u32::MAX {
                continue;
            }
            if pair[1] - pair[0] > 3 {
                return Err("D772 interval exceeds the measured weighted row count".into());
            }
            let list = arena.raw(list, lanes as usize * 4)?;
            let mut rows = Vec::new();
            for row in base + pair[0]..base + pair[1] {
                let weight = get(0x54)
                    .checked_add(row * 4)
                    .ok_or("D772 weight offset overflows")?;
                let counter = get(0x24)
                    .checked_add(row * 24 + 4)
                    .ok_or("D772 counter offset overflows")?;
                let aggregate = get(0x58)
                    .checked_add(row * 16)
                    .ok_or("D772 aggregate offset overflows")?;
                let counter = arena.raw(counter, 4)?;
                let aggregate = arena.raw(aggregate, 4)?;
                let counter_before = word(&proof.rw("D772 interval counter preimage", counter)?, 0);
                if (rows.is_empty() && counter_before != 0)
                    || counter_before.checked_add(lanes).is_none()
                {
                    return Err(
                        "D772 interval counters do not provide a bounded reservation".into(),
                    );
                }
                rows.push(WeightedRow {
                    counter: counter.0,
                    counter_before,
                    aggregate: aggregate.0,
                    aggregate_before: word(&proof.rw("D772 aggregate preimage", aggregate)?, 0),
                    weight: word(&proof.imm("D772 row weight", arena.raw(weight, 4)?)?, 0),
                });
            }
            intervals.push(Interval {
                rows,
                list: list.0,
                list_before: proof.rw("D772 lane list preimage", list)?,
            });
        }
    }
    if covered.values().any(|(lanes, end)| lanes != end) {
        return Err("D772 group table leaves incomplete lane coverage".into());
    }

    let [_, pyramid_slot] = depth_slots.ok_or("D772 has no checked depth slots")?;
    let location = textures.element(pyramid_slot, 1)?;
    let raw = proof.imm("D772 sampled depth descriptor", location)?;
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
        return Err("D772 sampled depth is not the verified tiled R32F pyramid".into());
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
        return Err("D772 depth mip footprint differs".into());
    }
    proof.input(
        ReadKind::DepthPyramid,
        "D772 ordered depth pyramid",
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
    Ok(WeightedD772Plan {
        request: *request,
        code,
        mapping,
        intervals,
        writable_ranges: proof.writable_ranges(),
    })
}

/// Run only the sealed launch and return the checked counter, aggregate, and
/// active list bytes in native reservation order after the Vulkan-free fence.
pub fn execute_d772(device: &Device, plan: &WeightedD772Plan) -> Result<Vec<Writeback>, String> {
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
    fn checks_both_weighted_rows_and_preserves_unused_list_bytes() {
        let interval = Interval {
            rows: vec![
                WeightedRow {
                    counter: 0x1000,
                    counter_before: 0,
                    aggregate: 0x2000,
                    aggregate_before: u32::MAX - 7,
                    weight: 5,
                },
                WeightedRow {
                    counter: 0x1018,
                    counter_before: 3,
                    aggregate: 0x2010,
                    aggregate_before: 13,
                    weight: 7,
                },
            ],
            list: 0x3000,
            list_before: vec![0x39; 12],
        };
        let data = |words: [u32; 2]| {
            let mut list = interval.list_before.clone();
            list[..4].copy_from_slice(&words[0].to_le_bytes());
            list[4..8].copy_from_slice(&words[1].to_le_bytes());
            list
        };
        let a = data([0x80070002, 0x90010001]);
        let b = data([0x90010001, 0x80070002]);
        assert_eq!(interval.check_list(2, &a).unwrap(), 8);
        assert_eq!(interval.check_list(2, &b).unwrap(), 8);
        assert!(
            interval.rows[0]
                .check(2, &2u32.to_le_bytes(), &2u32.to_le_bytes())
                .is_ok()
        );
        assert!(
            interval.rows[1]
                .check(2, &5u32.to_le_bytes(), &27u32.to_le_bytes())
                .is_ok()
        );
        assert!(
            interval.rows[1]
                .check(2, &4u32.to_le_bytes(), &27u32.to_le_bytes())
                .is_err()
        );
        assert!(
            interval.rows[1]
                .check(2, &5u32.to_le_bytes(), &28u32.to_le_bytes())
                .is_err()
        );
        assert!(interval.check_list(4, &a).is_err());
        assert!(interval.check_list(2, &data([2, 0x190002])).is_err());
        assert!(interval.check_list(2, &data([1, 3])).is_err());
        let mut bad_tail = a;
        bad_tail[10] ^= 1;
        assert!(interval.check_list(2, &bad_tail).is_err());
    }
}
