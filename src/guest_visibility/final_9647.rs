//! Final 9647 visibility pass using checked inline instances and ordered append state.
use super::{
    Output, Proof, ReadKind, Request, bfe7::Descriptor, checked, feedback_292f::written, output,
    ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun};
use crate::{isa::rdna2, pm4};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const FINAL_9647_SHADER_BYTES: usize = 2916 * 4;
const SHA: &str = "6a761d4d5da1416e88ef7ee41d668281ce1bc0e484865cd13c920c2874688623";
const GROUP_LANES: u32 = 64;
const INSTANCE_BYTES: u32 = 64;
const MAX_RECORD_LANES: u32 = u16::MAX as u32 + 1;
const LIST_ROWS: u32 = 32768;
// Packed record word 1 supplies ten row bits and word 2 supplies eight.
const MAX_COUNT_ROWS: u32 = 1 << 18;
const ARENA_BYTES: u32 = 182_452_224;

struct Row {
    local_counter: u64,
    effect: RowEffect,
}

enum RowEffect {
    Append {
        global_counter: u64,
        global_index: u32,
        tag: u32,
        delta: u32,
    },
    Aggregate {
        address: u64,
        before: u32,
        jobs: u32,
    },
}

struct Group {
    instance_offset: u32,
    list: u64,
    list_before: Vec<u8>,
    rows: Vec<Row>,
}

pub struct Final9647Plan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    first_record: u32,
    args: u64,
    count_plane: Range<u64>,
    append_list: Range<u64>,
    append_before: Vec<u8>,
    groups: Vec<Group>,
    writable_ranges: Vec<Range<u64>>,
}

impl Final9647Plan {
    /// Address range of the full indirect argument triplet.
    pub fn arguments(&self) -> Range<u64> {
        self.args..self.args + 12
    }

    pub fn count_plane(&self) -> Range<u64> {
        self.count_plane.clone()
    }

    pub fn append_list(&self) -> Range<u64> {
        self.append_list.clone()
    }

    /// Sorted nonoverlapping maximum write spans for queue alias checks.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    fn dispatch(&self, code_va: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va,
            // Eighteen VGPRs fit the original twenty-register allocation.
            rsrc1: self.request.rsrc[0],
            rsrc2: self.request.rsrc[1],
            rsrc3: self.request.rsrc[2],
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: self.request.user.to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        *stream.dw.last_mut().unwrap() = self.request.initiator;
        stream.pad();
        stream
    }

    fn readback(&self, completed: &[CompletedRun<'_>]) -> Result<Output, String> {
        let retired = self.mapping.readback(completed)?;
        let bytes_at = |address, length| written(&retired, address, length);
        let mut writes = Vec::new();
        let mut allowed = BTreeMap::new();
        let mut expected = 0;
        for (index, group) in self.groups.iter().enumerate() {
            let before = &group.list_before;
            let list = bytes_at(group.list, before.len())?;
            let first_counter = bytes_at(group.rows[0].local_counter, 4)?;
            let count = word(first_counter, 0);
            let prefix = group.validate_list(count, list)?;
            for row in &group.rows {
                let local = bytes_at(row.local_counter, 4)?;
                if word(local, 0) != count {
                    return Err("9647 local counters disagree".into());
                }
                if count != 0 {
                    publish(&mut writes, row.local_counter, local);
                }
                match row.effect {
                    RowEffect::Append {
                        global_counter,
                        global_index,
                        tag,
                        delta,
                    } => {
                        let global = bytes_at(global_counter, 4)?;
                        if word(global, 0) != count * delta {
                            return Err(format!(
                                "9647 inconsistent global counter for row {global_index}"
                            ));
                        }
                        if count != 0 && delta != 0 {
                            publish(&mut writes, global_counter, global);
                        }
                        allowed.insert(global_index, (tag, index, prefix));
                        expected += count;
                    }
                    RowEffect::Aggregate {
                        address,
                        before,
                        jobs,
                    } => {
                        let aggregate = bytes_at(address, 4)?;
                        if word(aggregate, 0) != before + count * jobs {
                            return Err(format!(
                                "9647 aggregate {address:#x} disagrees with the selected lanes"
                            ));
                        }
                        if count != 0 {
                            publish(&mut writes, address, aggregate);
                        }
                    }
                }
            }
            if !prefix.is_empty() {
                publish(&mut writes, group.list, prefix);
            }
        }

        let x = word(bytes_at(self.args, 4)?, 0);
        let added = x
            .checked_sub(self.first_record)
            .ok_or("9647 reduced the existing append count")?;
        if added != expected || added as usize > self.append_before.len() / 16 {
            return Err("9647 indirect X does not match the checked appended record count".into());
        }
        let base = self.append_list.start + u64::from(self.first_record) * 16;
        let append = bytes_at(base, self.append_before.len())?;
        let used_bytes = added as usize * 16;
        if append[used_bytes..] != self.append_before[used_bytes..] {
            return Err("9647 wrote outside its retired append-list prefix".into());
        }
        let mut seen = BTreeSet::new();
        for record in append[..used_bytes].chunks_exact(16) {
            let [tag, slot, token, job] = std::array::from_fn(|i| word(record, 4 * i));
            let row = (slot >> 22) | ((token >> 24) << 10);
            let &(expected_tag, group, list) = allowed
                .get(&row)
                .ok_or("9647 appended a record for an unselected row")?;
            let ordinal = (job >> 16) as usize;
            if tag != expected_tag
                || slot & 0x3f_ffff != 1
                || job & 0xffff != 0
                || ordinal >= list.len() / 4
            {
                return Err(format!(
                    "9647 invalid packed record for row {row} ordinal {ordinal}"
                ));
            }
            let lane = word(list, 4 * ordinal) & 0xffff;
            let inline = (self.groups[group].instance_offset + INSTANCE_BYTES * lane) / 16;
            if token & 0xff_ffff != inline || !seen.insert((row, lane)) {
                return Err(format!(
                    "9647 invalid inline token for row {row} lane {lane}"
                ));
            }
        }
        if added != 0 {
            publish(&mut writes, self.args, bytes_at(self.args, 4)?);
            publish(&mut writes, base, &append[..used_bytes]);
        }
        writes.sort_unstable_by_key(|w| w.address);
        Ok(output(x as usize, writes))
    }
}

fn publish(writes: &mut Vec<windows::Writeback>, address: u64, bytes: &[u8]) {
    writes.push(windows::Writeback {
        address,
        bytes: bytes.to_vec(),
    });
}

impl Group {
    fn validate_list<'a>(&self, count: u32, list: &'a [u8]) -> Result<&'a [u8], String> {
        let lanes = self.list_before.len() / 4;
        if count as usize > lanes {
            return Err(format!(
                "9647 lane list at {:#x} exceeded its capacity",
                self.list
            ));
        }
        let (prefix, tail) = list.split_at(count as usize * 4);
        if tail != &self.list_before[count as usize * 4..] {
            return Err("9647 changed bytes beyond a lane-list prefix".into());
        }
        let mut seen = BTreeSet::new();
        for entry in prefix.chunks_exact(4) {
            let lane = word(entry, 0) & 0xffff;
            if lane as usize >= lanes || !seen.insert(lane) {
                return Err(format!("9647 invalid or duplicated lane {lane}"));
            }
        }
        Ok(prefix)
    }
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    // Every wave must contribute at least one candidate lane to the
    // bounded append reservation. The offset table proves actual coverage.
    if !(1..=LIST_ROWS).contains(&request.groups[0])
        || request.groups[1..] != [1, 1]
        || request.threads != [GROUP_LANES, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c0204, 0x8e, 0]
        || request.user[6] != 0
    {
        return Err("9647 launch differs from the verified wave64 profile".into());
    }
    if shader.len() != FINAL_9647_SHADER_BYTES || format!("{:x}", Sha256::digest(shader)) != SHA {
        return Err("9647 original shader digest mismatch".into());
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
    ) != (2996, 18, 6, 234, 0, 0)
        || !native.islands.is_empty()
    {
        return Err("9647 native lowering differs from its verified wave64 program".into());
    }
    Ok(native)
}

fn capture_group(
    proof: &mut Proof<impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>,
    arena: Descriptor,
    counts: Descriptor,
    group: &[u8],
    render: &[u8],
    global_rows: &mut BTreeSet<u32>,
) -> Result<Group, String> {
    let g = |offset| word(group, offset);
    let r = |offset| word(render, offset);
    let rows = g(0x50);
    if !(1..=2).contains(&rows)
        || [r(0x68), r(0x6c), r(0x70), r(0x74), r(0x78), r(0x7c)] != [0, rows, rows, rows, rows, 0]
        || r(0x44) != 0
        || r(0x80) != rows
        || r(0x84) != rows
    {
        return Err("9647 requires the checked one-category row layout".into());
    }
    let lanes = g(0x40);
    let list = arena.raw(g(0xc), lanes as usize * 4)?;
    let list_before = proof.rw("9647 arena lane-list preimage", list)?;
    let meta = proof.imm(
        "9647 arena row metadata",
        arena.raw(g(0x4c), rows as usize * 12)?,
    )?;
    let mut selected = Vec::new();
    for row in 0..rows {
        let at = row as usize * 12;
        let [tag, reservation, delta] = std::array::from_fn(|i| word(&meta, at + 4 * i));
        let jobs = reservation & 0xff_ffff;
        let counter = g(0x24)
            .checked_add(24 * row + 4)
            .ok_or("9647 arena row address overflows")?;
        let local = arena.raw(counter, 4)?;
        if proof.rw("9647 arena row counter preimage", local)? != [0; 4] {
            return Err("9647 requires fresh local counters".into());
        }
        let effect = if tag == 0 {
            if rows != 1 || !matches!(reservation, 2 | 4) {
                return Err("9647 requires a checked one-row aggregate fallback".into());
            }
            let offset = g(0x58)
                .checked_add(row * 16)
                .ok_or("9647 fallback aggregate offset overflows")?;
            let range = arena.raw(offset, 4)?;
            let before = word(&proof.rw("9647 fallback aggregate preimage", range)?, 0);
            if before.checked_add(jobs * lanes).is_none() {
                return Err("9647 fallback aggregate would wrap".into());
            }
            RowEffect::Aggregate {
                address: range.0,
                before,
                jobs,
            }
        } else {
            if jobs != 1 || delta.checked_mul(lanes).is_none() {
                return Err(
                    "9647 requires one checked append record per selected row and lane".into(),
                );
            }
            let global_index = r(0x88)
                .checked_add(row)
                .ok_or("9647 global row index overflows")?;
            if !global_rows.insert(global_index) {
                return Err("9647 global append row belongs to multiple arena groups".into());
            }
            let global = counts.element(global_index, 1)?;
            if proof.output(
                ReadKind::InitializedCounts,
                "9647 initialized count row",
                global,
            )? != [0; 4]
            {
                return Err("9647 requires ordered zero global counters".into());
            }
            RowEffect::Append {
                global_counter: global.0,
                global_index,
                tag: tag | ((reservation >> 24) << 21) | (delta & 0x8000_0000),
                delta,
            }
        };
        selected.push(Row {
            local_counter: local.0,
            effect,
        });
    }
    Ok(Group {
        instance_offset: g(0x2c),
        list: list.0,
        list_before,
        rows: selected,
    })
}

/// Prepare after a verified append predecessor. The trusted ordered reader supplies
/// its exact raw append prefix and current arguments, along with the selected arena windows.
pub fn prepare_9647_after_append(
    request: &Request,
    shader: &[u8],
    first_record: u32,
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Final9647Plan, String> {
    let code = lower(request, shader)?;
    let mut proof = Proof::new(read);
    let mut read_root = |name, i: usize, bytes| {
        let addr = ptr(request.user[i], request.user[i + 1]);
        proof.imm(name, (checked(addr, bytes, 8)?, bytes))
    };
    read_root("9647 global root", 0, 0x30)?;
    let pass = read_root("9647 shared root", 2, 0x1160)?;
    let local = read_root("9647 local root", 4, 0x40)?;
    let arena = Descriptor::get(&pass, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&pass, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("9647 arena aliases differ".into());
    }
    let group_count = request.groups[0];
    let offsets = Descriptor::get(&local, 0, 4, Some(group_count), 0x5204)?;
    let args = Descriptor::get(&local, 0x10, 32, Some(1), 0x5204)?
        .element(0, 1)?
        .0;
    let list = Descriptor::get(&local, 0x20, 16, Some(LIST_ROWS), 0x5204)?;
    let count_rows = word(&local, 0x38);
    if !(1..=MAX_COUNT_ROWS).contains(&count_rows) {
        return Err("9647 count plane exceeds the packed row index".into());
    }
    let counts = Descriptor::get(&local, 0x30, 4, Some(count_rows), 0x14204)?;
    let tables = proof.imm("9647 group-offset table", offsets.element(0, group_count)?)?;
    let mut groups = Vec::new();
    let mut covered = BTreeMap::new();
    let mut global_rows = BTreeSet::new();
    let mut capacity = 0;
    for i in 0..group_count {
        let group_offset = word(&tables, i as usize * 4);
        let group = proof.imm("9647 group record", arena.raw(group_offset, 0x5c)?)?;
        let g = |offset| word(&group, offset);
        let scene = proof.imm("9647 scene record", arena.raw(g(0), 0x118)?)?;
        let render = proof.imm("9647 render record", arena.raw(g(8), 0x8c)?)?;
        let lanes = g(0x40);
        let first = (i * GROUP_LANES)
            .checked_sub(g(0x3c))
            .ok_or("9647 wave base underflow")?;
        if !(1..=MAX_RECORD_LANES).contains(&lanes)
            || first >= lanes
            || !first.is_multiple_of(GROUP_LANES)
            || g(0) != g(4)
            || word(&scene, 0x114) != 0x160
            || g(0x28) != 0
            || g(0x2c) == u32::MAX
            || g(0x2c) != g(0x48)
            || !g(0x2c).is_multiple_of(16)
            || g(0x34) == u32::MAX
            || g(0x44) != 1
            || g(0xc) == u32::MAX
            || (0x10..=0x1c).step_by(4).any(|offset| g(offset) != u32::MAX)
        {
            return Err(format!(
                "9647 group {i} differs from the checked inline one-list topology"
            ));
        }
        let active = (lanes - first).min(GROUP_LANES);
        let coverage = covered.entry(group_offset).or_insert((lanes, 0));
        if *coverage != (lanes, first) {
            return Err("9647 split workgroups overlap or leave a coverage gap".into());
        }
        coverage.1 += active;
        let geometry = g(0x2c)
            .checked_add(first * INSTANCE_BYTES)
            .ok_or("9647 inline geometry offset overflows")?;
        proof.imm(
            "9647 inline instance records",
            arena.raw(geometry, (active * INSTANCE_BYTES) as usize)?,
        )?;
        if first == 0 {
            proof.imm(
                "9647 instance visibility masks",
                arena.raw(g(0x34), lanes.div_ceil(32) as usize * 4)?,
            )?;
            let sealed =
                capture_group(&mut proof, arena, counts, &group, &render, &mut global_rows)?;
            let append_rows = sealed
                .rows
                .iter()
                .filter(|row| matches!(row.effect, RowEffect::Append { .. }))
                .count() as u32;
            capacity += lanes * append_rows;
            groups.push(sealed);
        }
    }
    if covered.values().any(|(lanes, end)| lanes != end) {
        return Err("9647 final split wave leaves incomplete instance coverage".into());
    }

    if capacity == 0 {
        return Err("9647 has no checked append rows".into());
    }
    let end = first_record
        .checked_add(capacity)
        .filter(|&last| last <= LIST_ROWS)
        .ok_or("9647 current append prefix and bounded additions exceed the list pool")?;
    let yz = proof.input(
        ReadKind::InitializedArguments,
        "9647 ordered argument Y/Z",
        (args + 4, 8),
    )?;
    let x = proof.output(
        ReadKind::InitializedArguments,
        "9647 retired argument X",
        (args, 4),
    )?;
    if word(&x, 0) != first_record || [word(&yz, 0), word(&yz, 4)] != [1, 1] {
        return Err("9647 argument triplet differs from the verified append predecessor".into());
    }
    if first_record != 0 {
        proof.input(
            ReadKind::AppendList,
            "9647 retained existing append prefix",
            list.element(0, first_record)?,
        )?;
    }
    let append_before = proof.output(
        ReadKind::AppendList,
        "9647 append reservation",
        list.element(first_record, capacity)?,
    )?;
    if end < LIST_ROWS {
        proof.input(
            ReadKind::AppendList,
            "9647 untouched append suffix",
            list.element(end, LIST_ROWS - end)?,
        )?;
    }
    let mapping = proof.seal()?;
    let (counts_va, counts_bytes) = counts.element(0, count_rows)?;
    let (list_va, list_bytes) = list.element(0, LIST_ROWS)?;
    Ok(Final9647Plan {
        request: *request,
        code,
        mapping,
        first_record,
        args,
        count_plane: counts_va..counts_va + counts_bytes as u64,
        append_list: list_va..list_va + list_bytes as u64,
        append_before,
        groups,
        writable_ranges: proof.writable_ranges(),
    })
}

/// Fence the exact 9647 program and return its raw verified append order.
pub fn execute_9647(device: &Device, plan: &Final9647Plan) -> Result<Output, String> {
    submit(
        device,
        &plan.mapping,
        &plan.code.code,
        |va| plan.dispatch(va),
        |done| plan.readback(done),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_readback_publishes_fallback_only_to_arena() {
        const ARGS: u64 = 0x1000;
        const FALLBACK_COUNTER: u64 = 0x1004;
        const AGGREGATE: u64 = 0x1008;
        const FALLBACK_LIST: u64 = 0x1010;
        const APPEND_COUNTER: u64 = 0x1030;
        const GLOBAL_COUNTER: u64 = 0x1034;
        const APPEND_LANES: u64 = 0x1040;
        const APPEND_START: u64 = 0x1100;
        const INSTANCE_OFFSET: u32 = 0x5000;
        const GLOBAL_INDEX: u32 = 5;
        const TAG: u32 = 0x6ac0;

        let mut proof = Proof::new(|_, address, bytes: &mut [u8]| {
            bytes.fill(0);
            if address == AGGREGATE {
                bytes.copy_from_slice(&3u32.to_le_bytes());
            }
            Ok(())
        });
        for (address, size) in [
            (ARGS, 4),
            (FALLBACK_COUNTER, 4),
            (AGGREGATE, 4),
            (FALLBACK_LIST, 12),
            (APPEND_COUNTER, 4),
            (GLOBAL_COUNTER, 4),
            (APPEND_LANES, 16),
            (APPEND_START + 16, 32),
        ] {
            proof
                .rw("supplemental plan fixture", (address, size))
                .unwrap();
        }
        proof
            .imm("retired append prefix", (APPEND_START, 16))
            .unwrap();
        let mapping = proof.seal().unwrap();
        let mut bytes = vec![0; 4096];
        mapping.stage(0, &mut bytes).unwrap();
        let plan = Final9647Plan {
            request: Request {
                groups: [1, 1, 1],
                threads: [64, 1, 1],
                initiator: 0x41,
                rsrc: [0x402c0204, 0x8e, 0],
                user: [0; 7],
            },
            code: rdna2::lower(&[0xbf81_0000]).unwrap(),
            mapping,
            first_record: 1,
            args: ARGS,
            count_plane: GLOBAL_COUNTER..GLOBAL_COUNTER + 4,
            append_list: APPEND_START..APPEND_START + 48,
            append_before: vec![0; 32],
            writable_ranges: proof.writable_ranges(),
            groups: vec![
                Group {
                    instance_offset: INSTANCE_OFFSET,
                    list: FALLBACK_LIST,
                    list_before: vec![0; 12],
                    rows: vec![Row {
                        local_counter: FALLBACK_COUNTER,
                        effect: RowEffect::Aggregate {
                            address: AGGREGATE,
                            before: 3,
                            jobs: 4,
                        },
                    }],
                },
                Group {
                    instance_offset: INSTANCE_OFFSET,
                    list: APPEND_LANES,
                    list_before: vec![0; 16],
                    rows: vec![Row {
                        local_counter: APPEND_COUNTER,
                        effect: RowEffect::Append {
                            global_counter: GLOBAL_COUNTER,
                            global_index: GLOBAL_INDEX,
                            tag: TAG,
                            delta: 2,
                        },
                    }],
                },
            ],
        };
        let set_word = |bytes: &mut [u8], address: u64, value: u32| {
            let start = (address - ARGS) as usize;
            bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
        };
        let check = |bytes: &[u8]| {
            plan.readback(&[CompletedRun {
                address: ARGS,
                bytes,
            }])
        };
        for (address, value) in [
            (ARGS, 2),
            (FALLBACK_COUNTER, 2),
            (AGGREGATE, 11),
            (FALLBACK_LIST, 2),
            (FALLBACK_LIST + 4, 1),
            (APPEND_COUNTER, 1),
            (GLOBAL_COUNTER, 2),
            (APPEND_LANES, 3),
            (APPEND_START + 16, TAG),
            (APPEND_START + 20, (GLOBAL_INDEX << 22) | 1),
            (
                APPEND_START + 24,
                (INSTANCE_OFFSET + 3 * INSTANCE_BYTES) / 16,
            ),
        ] {
            set_word(&mut bytes, address, value);
        }
        let result = check(&bytes).unwrap();
        assert_eq!(result.indirect_groups, [2, 1, 1]);
        assert_eq!(
            result
                .writes
                .iter()
                .map(|w| (w.guest_va, w.bytes.len()))
                .collect::<Vec<_>>(),
            [
                (ARGS, 4),
                (FALLBACK_COUNTER, 4),
                (AGGREGATE, 4),
                (FALLBACK_LIST, 8),
                (APPEND_COUNTER, 4),
                (GLOBAL_COUNTER, 4),
                (APPEND_LANES, 4),
                (APPEND_START + 16, 16),
            ]
        );
        for (address, value) in [
            (ARGS, 4), // Fallback lanes wrongly counted as append records.
            (AGGREGATE, 10),
            (FALLBACK_LIST + 4, 2), // Duplicate lane.
            (FALLBACK_LIST + 8, 1), // Write past the checked prefix.
            (APPEND_START, 1),      // Overwrite the predecessor's receipt.
            (APPEND_START + 20, 1), // Append a record for an unauthorized row.
        ] {
            let mut altered = bytes.clone();
            set_word(&mut altered, address, value);
            assert!(
                check(&altered).is_err(),
                "mutation at {address:#x} accepted"
            );
        }
    }
}
