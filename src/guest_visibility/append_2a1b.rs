//! Ordered 2A1B visibility classification, fifth-list feedback, and append-list bounds.
use super::{
    IndexedInstanceReceipt, IndexedVisibilityOutput, Output, Proof, ReadKind, Request,
    bfe7::Descriptor,
    checked,
    feedback_292f::{validate_feedback, written},
    output, ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const APPEND_2A1B_SHADER_BYTES: usize = 5572 * 4;
const SHADER_SHA: &str = "b8dbfba6d1bd03ee75619e842b20f022742ec1156f4a59e1c7f304297c08ea45";
const MAX_GROUPS: u32 = super::LIMITS.spans as u32 / 2;
const LIST_ROWS: u32 = 32768;
const MAX_COUNT_ROWS: u32 = 1 << 18;
const PYRAMID_SLOT: u32 = 554;
const PYRAMID_BYTES: usize = 2_796_800;
const ARENA_BYTES: u32 = 182_452_224;

enum RowEffect {
    FeedbackOnly,
    Fallback {
        address: u64,
        before: u32,
        per_lane: u32,
    },
    Append {
        address: u64,
        index: u32,
        tag: u32,
        instance_slot: u32,
        jobs: u32,
        count_delta: u32,
    },
}

struct Row {
    counter: u64,
    effect: RowEffect,
}

struct Category {
    list: u64,
    before: Vec<u8>,
    rows: Vec<Row>,
}

struct Views {
    arena: Descriptor,
    instances: Descriptor,
    objects: Descriptor,
    feedback_rows: Descriptor,
    feedback: Descriptor,
    counts: Descriptor,
}

pub struct Append2a1bPlan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    args: u64,
    first_record: u32,
    count_plane: Range<u64>,
    append_list: Range<u64>,
    append_before: Vec<u8>,
    categories: Vec<Category>,
    feedback_before: BTreeMap<u64, [u32; 2]>,
    writable_ranges: Vec<Range<u64>>,
}

impl Append2a1bPlan {
    /// Full guest indirect argument triplet. This shader writes only X.
    pub fn arguments(&self) -> Range<u64> {
        self.args..self.args + 12
    }

    pub fn count_plane(&self) -> Range<u64> {
        self.count_plane.clone()
    }

    pub fn append_list(&self) -> Range<u64> {
        self.append_list.clone()
    }

    /// Exact maximum write spans for queue alias checks.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    fn dispatch(&self, address: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va: address,
            rsrc1: 0x402c024c,
            rsrc2: self.request.rsrc[1],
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

    fn readback(
        &self,
        completed: &[CompletedRun<'_>],
        collect_receipts: bool,
    ) -> Result<IndexedVisibilityOutput, String> {
        let writes = self.mapping.readback(completed)?;
        let get = |a, n| written(&writes, a, n);
        let dword = |a| get(a, 4).map(|b| word(b, 0));
        let mut published = Vec::new();
        let mut indexed_receipts = Vec::new();
        let mut append_rows = BTreeMap::new();
        let mut expected = 0usize;
        for category in &self.categories {
            let count = dword(category.rows[0].counter)?;
            let full_list = get(category.list, category.before.len())?;
            let lanes = category.validate_list(count, full_list)?;
            for row in &category.rows {
                let actual_count = dword(row.counter)?;
                if actual_count != count {
                    return Err(format!(
                        "2A1B local row counter differs at {:#x}",
                        row.counter
                    ));
                }
                if count != 0 {
                    publish(&mut published, row.counter, get(row.counter, 4)?);
                }
                match row.effect {
                    RowEffect::FeedbackOnly => {}
                    RowEffect::Fallback {
                        address,
                        before,
                        per_lane,
                    } => {
                        if dword(address)? != before + count * per_lane {
                            return Err(format!("2A1B fallback total differs at {address:#x}"));
                        }
                        if count * per_lane != 0 {
                            publish(&mut published, address, get(address, 4)?);
                        }
                    }
                    RowEffect::Append {
                        address,
                        index,
                        tag,
                        instance_slot,
                        jobs,
                        count_delta,
                    } => {
                        if dword(address)? != count * count_delta {
                            return Err(format!("2A1B indexed total differs at {address:#x}"));
                        }
                        if count * count_delta != 0 {
                            publish(&mut published, address, get(address, 4)?);
                        }
                        expected += jobs as usize * lanes.len();
                        if append_rows
                            .insert(index, (tag, instance_slot, jobs, lanes.clone()))
                            .is_some()
                        {
                            return Err("2A1B output used the same append row twice".into());
                        }
                    }
                }
            }
            if count != 0 {
                publish(
                    &mut published,
                    category.list,
                    &full_list[..count as usize * 4],
                );
                if collect_receipts {
                    indexed_receipts.extend(
                        category.rows.iter().map(|row| {
                            IndexedInstanceReceipt::new(row.counter, category.list, count)
                        }),
                    );
                }
            }
        }

        let x = dword(self.args)? as usize;
        let added = x
            .checked_sub(self.first_record as usize)
            .ok_or("2A1B argument moved behind its retired append prefix")?;
        if added != expected || added > self.append_before.len() / 16 {
            return Err(format!(
                "2A1B added {added} records at X={x}, expected {expected} checked jobs"
            ));
        }
        if !self.append_before.is_empty() {
            let append_va = self.append_list.start + u64::from(self.first_record) * 16;
            let list = get(append_va, self.append_before.len())?;
            let end = added * 16;
            if list[end..] != self.append_before[end..] {
                return Err("2A1B changed unused append-list entries".into());
            }
            let mut seen = BTreeSet::new();
            for record in list[..end].chunks_exact(16) {
                let [tag, slot, token, ordinal_job] = std::array::from_fn(|i| word(record, 4 * i));
                let row = (slot >> 22) | ((token >> 24) << 10);
                let &(wanted_tag, wanted_slot, jobs, ref lanes) = append_rows
                    .get(&row)
                    .ok_or("2A1B append record references an unselected row")?;
                let lane = token & 0x00ff_ffff;
                let ordinal = (ordinal_job >> 16) as usize;
                let job = (ordinal_job & 0xffff) / 64;
                if tag != wanted_tag
                    || (slot & 0x3fffff) != wanted_slot
                    || ordinal_job & 63 != 0
                    || job >= jobs
                    || lanes.get(ordinal) != Some(&lane)
                    || !seen.insert((row, lane, job))
                {
                    return Err(format!(
                        "2A1B invalid append row {row}, lane {lane}, job {job}"
                    ));
                }
            }
            if added != 0 {
                publish(&mut published, self.args, get(self.args, 4)?);
                publish(&mut published, append_va, &list[..end]);
            }
        }

        for (&address, &before) in &self.feedback_before {
            let bytes = get(address, 8)?;
            let after = [word(bytes, 0), word(bytes, 4)];
            validate_feedback(address, before, after)?;
            if before != after {
                publish(&mut published, address, bytes);
            }
        }
        published.sort_unstable_by_key(|w| w.address);
        Ok(IndexedVisibilityOutput {
            raw: output(x, published),
            indexed_receipts,
        })
    }
}

fn publish(writes: &mut Vec<windows::Writeback>, address: u64, bytes: &[u8]) {
    writes.push(windows::Writeback {
        address,
        bytes: bytes.to_vec(),
    });
}

impl Category {
    fn validate_list(&self, count: u32, list: &[u8]) -> Result<Vec<u32>, String> {
        let lanes = self.before.len() / 4;
        if count as usize > lanes {
            return Err(format!(
                "2A1B list at {:#x} exceeds {lanes} lanes",
                self.list
            ));
        }
        let prefix = count as usize * 4;
        if list[prefix..] != self.before[prefix..] {
            return Err(format!("2A1B changed lane-list tail at {:#x}", self.list));
        }
        let mut seen = 0u32;
        let mut result = Vec::with_capacity(count as usize);
        for entry in list[..prefix].chunks_exact(4) {
            let lane = word(entry, 0) & 0xffff;
            if lane as usize >= lanes || seen & (1 << lane) != 0 {
                return Err(format!(
                    "2A1B duplicated or exceeded lane {lane} at {:#x}",
                    self.list
                ));
            }
            seen |= 1 << lane;
            result.push(lane);
        }
        Ok(result)
    }
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let [groups, y, z] = request.groups;
    // Every group has a distinct bounded offset-table entry and at least two
    // checked input windows. The shared proof also enforces both byte budgets.
    if !(1..=MAX_GROUPS).contains(&groups)
        || [y, z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c024b, 0x808e, 0]
        || request.user[6] != 0
    {
        return Err("2A1B needs a bounded unsplit wave64 launch".into());
    }
    if shader.len() != APPEND_2A1B_SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA
    {
        return Err("2A1B original program digest mismatch".into());
    }
    let original = shader
        .chunks_exact(4)
        .map(|b| word(b, 0))
        .collect::<Vec<_>>();
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
        native.pc_relocs,
        native.image_sample_adjustments,
    ) != (6420, 49, 316, 367, 0, 0)
        || !native.islands.is_empty()
    {
        return Err("2A1B lowering differs from its verified wave64 program".into());
    }
    Ok(native)
}

fn capture_category(
    proof: &mut Proof<impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>,
    views: &Views,
    group: &[u8],
    render: &[u8],
    list_offset: u32,
    rows: Range<u32>,
    ordinary: bool,
    append_bound: &mut u32,
) -> Result<Category, String> {
    let g = |at| word(group, at);
    let lanes = g(0x40);
    let list = views.arena.raw(list_offset, lanes as usize * 4)?;
    let before = proof.rw("2A1B arena lane-list preimage", list)?;
    let mut captured = Vec::new();
    for k in rows {
        let offset = g(0x24)
            .checked_add(24 * k + 4)
            .ok_or("2A1B local counter offset overflows")?;
        let counter = views.arena.raw(offset, 4)?;
        if proof.rw("2A1B local counter preimage", counter)? != [0; 4] {
            return Err("2A1B requires fresh zero arena row counters".into());
        }
        let effect = if ordinary {
            let offset = g(0x4c)
                .checked_add(12 * k)
                .ok_or("2A1B metadata offset overflows")?;
            let meta = proof.imm("2A1B draw-compaction row", views.arena.raw(offset, 12)?)?;
            let [tag, reservation, delta] = std::array::from_fn(|i| word(&meta, 4 * i));
            let jobs = reservation & 0xffffff;
            if tag == 0 {
                let offset = g(0x58)
                    .checked_add(16 * k)
                    .ok_or("2A1B fallback offset overflows")?;
                let range = views.arena.raw(offset, 4)?;
                let before = word(&proof.rw("2A1B fallback aggregate preimage", range)?, 0);
                if jobs
                    .checked_mul(lanes)
                    .and_then(|add| before.checked_add(add))
                    .is_none()
                {
                    return Err("2A1B fallback aggregate would wrap".into());
                }
                RowEffect::Fallback {
                    address: range.0,
                    before,
                    per_lane: jobs,
                }
            } else {
                let index = word(render, 0x88)
                    .checked_add(k)
                    .ok_or("2A1B indexed row overflows")?;
                let range = views.counts.element(index, 1)?;
                let prior = proof.output(
                    ReadKind::InitializedCounts,
                    "2A1B initialized count row",
                    range,
                )?;
                if jobs > 1024 || delta.checked_mul(lanes).is_none() || prior != [0; 4] {
                    return Err(
                        "2A1B indexed count or job metadata differs from measured append shape"
                            .into(),
                    );
                }
                *append_bound = append_bound
                    .checked_add(jobs * lanes)
                    .filter(|&bound| bound <= LIST_ROWS)
                    .ok_or("2A1B possible reservations exceed the append pool")?;
                RowEffect::Append {
                    address: range.0,
                    index,
                    tag: tag | ((reservation >> 24) << 21) | (delta & 0x80000000),
                    instance_slot: (g(0x44) & 0x1fffff) | 0x200000,
                    jobs,
                    count_delta: delta,
                }
            }
        } else {
            RowEffect::FeedbackOnly
        };
        captured.push(Row {
            counter: counter.0,
            effect,
        });
    }
    Ok(Category {
        list: list.0,
        before,
        rows: captured,
    })
}

fn capture_group(
    proof: &mut Proof<impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>,
    views: &Views,
    offset: u32,
    index: u32,
    categories: &mut Vec<Category>,
    feedback_before: &mut BTreeMap<u64, [u32; 2]>,
    append_bound: &mut u32,
) -> Result<(), String> {
    let group = proof.imm("2A1B group record", views.arena.raw(offset, 0x5c)?)?;
    let g = |at| word(&group, at);
    let lanes = g(0x40);
    let row_count = g(0x50);
    if g(0) != g(4)
        || g(0x3c) != index * 64
        || !(1..=32).contains(&lanes)
        || !(1..=32).contains(&row_count)
        || g(0x28) == 0
        || g(0x2c) != u32::MAX
        || g(0x44) & !0x1fffff != 0x80000000
        || g(0x48) != 0
    {
        return Err(format!(
            "2A1B group {index} differs from the measured structured instance topology"
        ));
    }
    let scene = proof.imm("2A1B scene record", views.arena.raw(g(0), 0x3cc)?)?;
    if [
        word(&scene, 4),
        word(&scene, 0x114),
        word(&scene, 0x11c),
        word(&scene, 0x184),
        word(&scene, 0x374),
        word(&scene, 0x378),
        word(&scene, 0x3a0),
    ] != [6, 0x160, 0, 4, 0, 0x81fe, PYRAMID_SLOT]
        || !matches!(word(&scene, 0x368), 0x3f80_0000 | 0x3f4c_cccd)
    {
        return Err(format!(
            "2A1B group {index} scene controls or pyramid selector differ"
        ));
    }
    let render = proof.imm("2A1B render record", views.arena.raw(g(8), 0x8c)?)?;
    let raw = proof.imm(
        "2A1B instance descriptor",
        views.instances.element(g(0x28), 1)?,
    )?;
    let view = Descriptor::get(&raw, 0, 64, Some(lanes), 0x5204)?;
    proof.imm("2A1B instance vertices", view.element(0, lanes)?)?;
    if g(0x34) != u32::MAX {
        proof.imm("2A1B lane visibility mask", views.arena.raw(g(0x34), 4)?)?;
    }
    let object = proof.imm("2A1B object record", views.objects.element(g(0x38), 1)?)?;
    let row = proof.imm(
        "2A1B feedback row",
        views
            .feedback_rows
            .element(word(&object, 0x24) & 0xffff, 1)?,
    )?;
    let threshold = f32::from_bits(word(&row, 0x34));
    if !threshold.is_finite() {
        return Err("2A1B feedback threshold is nonfinite".into());
    }
    if threshold > 0.0 {
        let range = views.feedback.element(word(&row, 0x40), 1)?;
        if let std::collections::btree_map::Entry::Vacant(entry) = feedback_before.entry(range.0) {
            let before = proof.output(
                ReadKind::FeedbackState,
                "2A1B feedback OR/MIN preimage",
                range,
            )?;
            entry.insert([word(&before, 0), word(&before, 4)]);
        }
    }

    let start = word(&render, 0x68);
    let ends: [u32; 4] = std::array::from_fn(|i| word(&render, 0x6c + i * 4));
    let fifth = g(0x1c);
    if fifth == u32::MAX {
        if word(&render, 0x7c) != 0
            || !ends.is_sorted()
            || start.checked_add(ends[3]).is_none_or(|end| end > row_count)
        {
            return Err(format!(
                "2A1B group {index} has invalid ordinary row categories"
            ));
        }
        for (category, (lo, hi)) in [0, ends[0], ends[1], ends[2]]
            .into_iter()
            .zip(ends)
            .enumerate()
        {
            let list = g(0xc + 4 * category);
            if lo != hi && list != u32::MAX {
                categories.push(capture_category(
                    proof,
                    views,
                    &group,
                    &render,
                    list,
                    start + lo..start + hi,
                    true,
                    append_bound,
                )?);
            }
        }
    } else {
        if ends != [0; 4]
            || word(&render, 0x7c) != 2
            || start != 1
            || row_count != 1
            || (0xc..0x1c).step_by(4).any(|at| g(at) != u32::MAX)
        {
            return Err(format!(
                "2A1B group {index} lacks the verified fifth-list topology"
            ));
        }
        // Both row indices are past the metadata count, so only counters and
        // the fifth list are reachable.
        categories.push(capture_category(
            proof,
            views,
            &group,
            &render,
            fifth,
            1..3,
            false,
            append_bound,
        )?);
    }
    Ok(())
}

/// Prepare the authenticated 2A1B dispatch from ordered state after BE05, B3C1, and 292F.
pub fn prepare_2a1b(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Append2a1bPlan, String> {
    prepare_2a1b_after_append(request, shader, 0, read)
}

/// Prepare from the retired append cursor. The selected D15 count rows must
/// still be zero and the complete existing raw append prefix remains read-only.
pub fn prepare_2a1b_after_append(
    request: &Request,
    shader: &[u8],
    first_record: u32,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Append2a1bPlan, String> {
    if first_record > LIST_ROWS {
        return Err("2A1B retired cursor exceeds the append pool".into());
    }
    let code = lower(request, shader)?;
    let groups = request.groups[0];
    let mut proof = Proof::new(read);
    let mut root = |role, i: usize, len| {
        let address = ptr(request.user[i], request.user[i + 1]);
        proof.imm(role, (checked(address, len, 8)?, len))
    };
    let global = root("global root", 0, 0x30)?;
    let pass = root("pass root", 2, 0x1160)?;
    let local = root("local root", 4, 0x58)?;
    let transform = ptr(word(&local, 0x50), word(&local, 0x54));
    proof.imm("view transform", (checked(transform, 0x1a0, 8)?, 0x1a0))?;
    let arena = Descriptor::get(&pass, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&pass, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("2A1B read and write arena descriptors differ".into());
    }
    let count_rows = word(&local, 0x38);
    if !(1..=MAX_COUNT_ROWS).contains(&count_rows) {
        return Err("2A1B D15 capacity exceeds the packed row index".into());
    }
    let views = Views {
        arena,
        instances: Descriptor::get(&global, 0x20, 16, Some(0x30000), 0x5204)?,
        objects: Descriptor::get(&pass, 0x590, 48, Some(0x4e20), 0x5204)?,
        feedback_rows: Descriptor::get(&pass, 0x190, 76, Some(0x1f40), 0x5204)?,
        feedback: Descriptor::get(&local, 0x40, 8, Some(802), 0x5204)?,
        counts: Descriptor::get(&local, 0x30, 4, Some(count_rows), 0x14204)?,
    };
    let offsets = Descriptor::get(&local, 0, 4, Some(groups), 0x5204)?;
    let args = Descriptor::get(&local, 0x10, 32, Some(1), 0x5204)?
        .element(0, 1)?
        .0;
    let list = Descriptor::get(&local, 0x20, 16, Some(LIST_ROWS), 0x5204)?;
    let screen = Descriptor::get(&pass, 0x90, 44, Some(1), 0x5204)?;
    proof.imm("screen constants", screen.element(0, 1)?)?;
    let depth = Descriptor::get(&pass, 0x100, 20, Some(1), 0x5204)?;
    let depth = proof.imm("pyramid normalization", depth.element(0, 1)?)?;
    if [word(&depth, 0), word(&depth, 4)] != [128, 72] {
        return Err("2A1B pyramid normalization differs".into());
    }

    let offset_data = proof.imm("group offsets", offsets.element(0, groups)?)?;
    let mut categories = Vec::new();
    let mut feedback_before = BTreeMap::new();
    let mut append_bound = 0u32;
    for group in 0..groups {
        capture_group(
            &mut proof,
            &views,
            word(&offset_data, group as usize * 4),
            group,
            &mut categories,
            &mut feedback_before,
            &mut append_bound,
        )?;
    }

    let image_table = Descriptor::get(&global, 0x10, 32, Some(0x20000), 0x5204)?;
    let image = image_table.element(PYRAMID_SLOT, 1)?;
    let raw = proof.imm("pyramid descriptor", image)?;
    let desc = TSharp(std::array::from_fn(|i| word(&raw, i * 4)));
    if [
        desc.0[1] & !0xff,
        desc.0[2],
        desc.0[3],
        desc.0[4],
        desc.0[5],
        desc.0[6],
        desc.0[7],
    ] != [0xc1600000, 0x007fc0ff, 0x90190204, 0, 0x00700090, 0, 0]
    {
        return Err("2A1B expected the measured format22 1024×512 ten-mip pyramid".into());
    }
    let surface = desc.surface(
        tile::format(22).ok_or("R32_FLOAT format unavailable")?,
        10,
        1,
    )?;
    if !tile::same_on_every_gfx10(desc.tile_mode())
        || tile::Layout::new(&surface)?.total_size != PYRAMID_BYTES as u64
    {
        return Err("2A1B pyramid guest and native physical layouts differ".into());
    }
    let address = checked(desc.base_field(), PYRAMID_BYTES, 256)?;
    proof.input(
        ReadKind::DepthPyramid,
        "ordered physical pyramid",
        (address, PYRAMID_BYTES),
    )?;

    let yz = proof.input(
        ReadKind::InitializedArguments,
        "2A1B initialized arguments Y/Z",
        (args + 4, 8),
    )?;
    let x = proof.output(
        ReadKind::InitializedArguments,
        "2A1B initialized argument X",
        (args, 4),
    )?;
    if word(&x, 0) != first_record || [word(&yz, 0), word(&yz, 4)] != [1, 1] {
        return Err("2A1B argument triplet differs from its retired append state".into());
    }
    let end = first_record
        .checked_add(append_bound)
        .filter(|&end| end <= LIST_ROWS)
        .ok_or("2A1B retired prefix and possible records exceed the append pool")?;
    if first_record != 0 {
        proof.input(
            ReadKind::AppendList,
            "2A1B retained append prefix",
            list.element(0, first_record)?,
        )?;
    }
    let append_before = if append_bound == 0 {
        Vec::new()
    } else {
        proof.output(
            ReadKind::AppendList,
            "2A1B append reservation preimage",
            list.element(first_record, append_bound)?,
        )?
    };
    if end < LIST_ROWS {
        proof.input(
            ReadKind::AppendList,
            "2A1B untouched list tail",
            list.element(end, LIST_ROWS - end)?,
        )?;
    }

    let mut mapping = proof.seal()?;
    let mut native = desc.0;
    native[2] |= 1 << 31;
    let native = native
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    mapping.patch_readonly(
        Span {
            address: image.0,
            bytes: 32,
        },
        &raw,
        &native,
    )?;
    let (count_va, count_bytes) = views.counts.element(0, count_rows)?;
    let (list_va, list_bytes) = list.element(0, LIST_ROWS)?;
    Ok(Append2a1bPlan {
        request: *request,
        code,
        mapping,
        args,
        first_record,
        count_plane: count_va..count_va + count_bytes as u64,
        append_list: list_va..list_va + list_bytes as u64,
        append_before,
        categories,
        feedback_before,
        writable_ranges: proof.writable_ranges(),
    })
}

/// Execute the sealed 2A1B dispatch and preserve the original order of its append records.
pub fn execute_2a1b(device: &Device, plan: &Append2a1bPlan) -> Result<Output, String> {
    execute_indexed(device, plan, false).map(|out| out.raw)
}

/// Executes 2A1B and reports each validated count-word and lane-list pairing.
pub fn execute_2a1b_with_receipts(
    device: &Device,
    plan: &Append2a1bPlan,
) -> Result<IndexedVisibilityOutput, String> {
    execute_indexed(device, plan, true)
}

fn execute_indexed(
    device: &Device,
    plan: &Append2a1bPlan,
    collect_receipts: bool,
) -> Result<IndexedVisibilityOutput, String> {
    submit(
        device,
        &plan.mapping,
        &plan.code.code,
        |address| plan.dispatch(address),
        |completed| plan.readback(completed, collect_receipts),
    )
}

#[cfg(test)]
mod indexed_receipt_tests {
    use super::*;
    use crate::guest_visibility::indexed_receipt_fixture as fixture;

    #[test]
    fn indexed_receipts_follow_2a1b_verified_category_prefix() {
        let [first, second, list, args] = [
            Span {
                address: fixture::BASE,
                bytes: 4,
            },
            Span {
                address: fixture::BASE + 0x18,
                bytes: 4,
            },
            Span {
                address: fixture::LIST,
                bytes: 28,
            },
            Span {
                address: fixture::BASE + 0x200,
                bytes: 4,
            },
        ];
        let (mapping, mut page) = fixture::staging(&[first, second, list, args]);
        let plan = Append2a1bPlan {
            request: fixture::request(),
            code: rdna2::lower(&[0xbf81_0000]).unwrap(),
            mapping,
            args: args.address,
            first_record: 0,
            count_plane: 0..0,
            append_list: 0..0,
            append_before: Vec::new(),
            categories: vec![Category {
                list: list.address,
                before: vec![0; list.bytes as usize],
                rows: [first, second]
                    .map(|span| Row {
                        counter: span.address,
                        effect: RowEffect::FeedbackOnly,
                    })
                    .into(),
            }],
            feedback_before: BTreeMap::new(),
            writable_ranges: Vec::new(),
        };
        let readback = |bytes: &[u8], receipts| {
            plan.readback(
                &[CompletedRun {
                    address: fixture::BASE,
                    bytes,
                }],
                receipts,
            )
        };

        let empty = readback(&page, true).unwrap();
        assert!(empty.indexed_receipts.is_empty());
        assert!(empty.raw.writes.is_empty());
        fixture::write(&mut page, first.address, 3);
        fixture::write(&mut page, second.address, 3);
        let entries = [0xffff_0000u32, 0xffff_0004, 0xffff_0006];
        for (index, entry) in entries.into_iter().enumerate() {
            fixture::write(&mut page, list.address + 4 * index as u64, entry);
        }

        let with_receipts = readback(&page, true).unwrap();
        let legacy = readback(&page, false).unwrap();
        assert!(legacy.indexed_receipts.is_empty());
        assert_eq!(with_receipts.raw.indirect_groups, [0, 1, 1]);
        assert_eq!(
            fixture::writes(&with_receipts.raw),
            fixture::writes(&legacy.raw)
        );
        assert_eq!(
            with_receipts.indexed_receipts,
            [first, second].map(|span| IndexedInstanceReceipt::new(span.address, list.address, 3))
        );
        let entries = entries.map(u32::to_le_bytes).concat();
        assert_eq!(
            fixture::writes(&with_receipts.raw),
            [
                (first.address, 3u32.to_le_bytes().as_slice()),
                (second.address, 3u32.to_le_bytes().as_slice()),
                (list.address, entries.as_slice())
            ]
        );

        let mut bad_counter = page;
        fixture::write(&mut bad_counter, second.address, 2);
        assert!(
            readback(&bad_counter, true)
                .err()
                .unwrap()
                .contains("counter differs")
        );
        let mut bad_tail = page;
        fixture::write(&mut bad_tail, list.address + 12, 0xffff_0002);
        assert!(
            readback(&bad_tail, true)
                .err()
                .unwrap()
                .contains("lane-list tail")
        );
    }
}
