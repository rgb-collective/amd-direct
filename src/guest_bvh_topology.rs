//! Authenticated F961 radix-tree construction over the ordered 01C4 Morton table.

pub use crate::guest_cull::windows::{Span, Writeback};
use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_bvh_bounds::Request,
    guest_cull::windows::{Access, CompletedRun, Limits, Plan as Windows, Snapshot},
    isa::rdna2,
    pm4,
};
use sha2::{Digest, Sha256};
use std::{array, time::Duration};

pub const SHADER_DWORDS: usize = 508;
pub const WORK_BYTES: usize = 0x118;
pub const MAX_LEAVES: u32 = 13_494;

const NATIVE_DWORDS: usize = 524;
const NATIVE_VGPRS: u32 = 18;
const ORIGINAL_SHA: &str = "67077abbf8b7ec693fef4e15baf758f2502d1b47ad01b4a441535d3176544ff2";
const NATIVE_SHA: &str = "fe2c6fab7d76aaf945e17a12d44b2c5468c9c71157881336eb07e7a3da573606";
const VA_LIMIT: u64 = 1 << 48;
const PAGE: u64 = 4096;
const GUARD: [u8; 4] = [0xa7; 4];
const LIMITS: Limits = Limits {
    spans: 10,
    captured_bytes: 0x10_0000,
    mapped_bytes: 0x10_0000,
};
const LOOKUP_OFFSET: u64 = 0x11c;
const RECORD_MASK: u32 = 0x3fff_ffff;
const RIGHT_CHILD: u32 = 0x4000_0000;
const TIMEOUT: Duration = Duration::from_secs(2);
type Record = [u32; 4];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Views {
    pub work: Span,
    pub lookup: Span,
    pub morton: Span,
    pub parent_root: Span,
    /// Defined leaf remaps, internal nodes, and parent links after the root DWORD.
    pub writes: [Span; 3],
}

pub struct Plan {
    request: Request,
    views: Views,
    windows: Windows,
    native: rdna2::Lowered,
    expected: [Vec<u8>; 3],
}

impl Plan {
    pub fn views(&self) -> &Views {
        &self.views
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn pointer(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
}

fn encoded(words: impl Iterator<Item = u32>) -> Vec<u8> {
    words.flat_map(u32::to_le_bytes).collect()
}

fn end(span: Span) -> u64 {
    span.address + span.bytes
}

fn overlaps(a: Span, b: Span) -> bool {
    a.address < end(b) && b.address < end(a)
}

fn span(address: u64, bytes: u64) -> Result<Span, String> {
    if address < PAGE
        || !address.is_multiple_of(4)
        || bytes == 0
        || address.checked_add(bytes).is_none_or(|end| end > VA_LIMIT)
        || (address < 1 << 32 && address + bytes > 1 << 32)
    {
        return Err("F961 view lies outside its checked guest aperture".into());
    }
    Ok(Span { address, bytes })
}

fn authenticate_shader(shader: &[u32]) -> Result<(), String> {
    if shader.len() != SHADER_DWORDS || digest(shader) != ORIGINAL_SHA {
        return Err("F961 original shader differs from the authenticated code".into());
    }
    Ok(())
}

fn digest(shader: &[u32]) -> String {
    let mut hash = Sha256::new();
    for word in shader {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn launch_work(request: &Request) -> Result<Span, String> {
    let user = request.user_data;
    if !(2..=MAX_LEAVES).contains(&request.groups[0])
        || request.groups[1..] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.rsrc != [0x402c_0084, 0x96, 0]
        || request.initiator != 0x61
        || user[1] > 0xffff
        || user[3] >> 16 != 4
        || !(1..=16).contains(&user[4])
        || user[5..=10] != [0x5204, 0, 0, 0, 0, 0]
    {
        return Err("F961 launch or inline lookup descriptor differs from mode zero".into());
    }
    span(
        u64::from(user[0]) | u64::from(user[1]) << 32,
        WORK_BYTES as u64,
    )
}

fn bindings(request: &Request, work: Span, raw: &[u8]) -> Result<Views, String> {
    let leaves = u64::from(request.groups[0]);
    let internals = leaves - 1;
    let user = request.user_data;
    if raw.len() != WORK_BYTES
        || u64::from(word(raw, 0x80)) != leaves
        || u64::from(word(raw, 0x7c)) != internals
        || pointer(raw, 0x48) != pointer(raw, 0xa8)
    {
        return Err(
            "F961 original work record differs from its Morton allocation or counts".into(),
        );
    }
    let lookup = span(
        u64::from(user[2]) | u64::from(user[3] & 0xffff) << 32,
        u64::from(user[4]) * 4,
    )?;
    let remap = span(pointer(raw, 0x40), leaves * 4)?;
    let morton = span(pointer(raw, 0x48), leaves * 16)?;
    let parents = span(pointer(raw, 0x60), (leaves + internals) * 4)?;
    let nodes = span(pointer(raw, 0x50), internals * 12)?;
    let data = span(
        remap.address,
        remap.bytes + morton.bytes + parents.bytes + nodes.bytes,
    )?;
    if lookup.address != work.address + LOOKUP_OFFSET
        || end(remap) != morton.address
        || end(morton) != parents.address
        || end(parents) != nodes.address
        || overlaps(data, work)
        || overlaps(data, lookup)
    {
        return Err(
            "F961 original work, lookup or typed Morton/output ranges overlap or differ".into(),
        );
    }
    Ok(Views {
        work,
        lookup,
        morton,
        parent_root: Span {
            address: parents.address,
            bytes: 4,
        },
        writes: [
            remap,
            nodes,
            Span {
                address: parents.address + 4,
                bytes: parents.bytes - 4,
            },
        ],
    })
}

/// Resolves typed ranges from the authenticated shader and original ordered work upload.
/// The caller must prove the work, lookup, root sentinel, and completed 01C4 producer.
pub fn validate(request: &Request, shader: &[u32], work: &[u8]) -> Result<Views, String> {
    authenticate_shader(shader)?;
    bindings(request, launch_work(request)?, work)
}

fn key([low, high, local, object]: Record) -> Record {
    [high, low, object, local]
}

fn checked_records(morton: &[u8], lookup: &[u8], count: usize) -> Result<Vec<Record>, String> {
    let offsets: Vec<_> = words(lookup).map(|value| value as usize).collect();
    if offsets.first() != Some(&0)
        || offsets.last().is_none_or(|&last| last >= count)
        || offsets.windows(2).any(|window| window[0] >= window[1])
    {
        return Err("F961 lookup entries do not describe a strict partition of the leaves".into());
    }
    let mut records = Vec::with_capacity(count);
    let mut found = vec![false; count];
    for raw in morton.chunks_exact(16) {
        let record = array::from_fn(|index| word(raw, index * 4));
        let [low, high, local, object] = record;
        let object = object as usize;
        let Some(&start) = offsets.get(object) else {
            return Err("F961 sorted Morton record refers to an unbound lookup row".into());
        };
        let stop = offsets.get(object + 1).copied().unwrap_or(count);
        if (low | high) > RECORD_MASK
            || local as usize >= stop - start
            || records
                .last()
                .is_some_and(|previous| key(*previous) >= key(record))
            || std::mem::replace(&mut found[start + local as usize], true)
        {
            return Err(
                "F961 Morton rows are not the exact ordered object/triangle permutation".into(),
            );
        }
        records.push(record);
    }
    if records.len() != count || found.contains(&false) {
        return Err("F961 sorted Morton table has incomplete leaf coverage".into());
    }
    Ok(records)
}

fn common_prefix(left: Record, right: Record) -> u32 {
    let mut prefix = 0;
    for (a, b) in key(left).into_iter().zip(key(right)) {
        let leading = (a ^ b).leading_zeros();
        prefix += leading;
        if leading != 32 {
            break;
        }
    }
    prefix
}

// Independent recursive radix partition, used only to check the native result.
fn expected_writes(rows: &[Record], lookup: &[u8]) -> Result<[Vec<u8>; 3], String> {
    const UNSET: u32 = u32::MAX;
    let leaves = rows.len();
    let internals = leaves - 1;
    let mut nodes = vec![[UNSET; 3]; internals];
    let mut parents = vec![UNSET; leaves + internals];
    parents[0] = 0;
    let mut pending = vec![(0, 0, internals)];
    while let Some((node, first, last)) = pending.pop() {
        let shared = common_prefix(rows[first], rows[last]);
        let left_count =
            rows[first..=last].partition_point(|&row| common_prefix(rows[first], row) > shared);
        if left_count == 0 || left_count > last - first || nodes[node][0] != UNSET {
            return Err(
                "F961 radix readback profile could not establish the tree partition".into(),
            );
        }
        let split = first + left_count - 1;
        let mut children = [0; 2];
        for (side, (low, high, index)) in [(first, split, split), (split + 1, last, split + 1)]
            .into_iter()
            .enumerate()
        {
            let leaf = low == high;
            children[side] = 2 * index as u32 + u32::from(leaf);
            let link = index + if leaf { internals } else { 0 };
            if parents[link] != UNSET {
                return Err(
                    "F961 radix readback profile encountered duplicate parent links".into(),
                );
            }
            parents[link] = 8 * node as u32 | if side == 1 { RIGHT_CHILD } else { 0 };
            if !leaf {
                pending.push((index, low, high));
            }
        }
        nodes[node] = [children[0], children[1], 16 * (last - first + 1) as u32];
    }
    if parents.contains(&UNSET) || nodes.iter().any(|node| node.contains(&UNSET)) {
        return Err("F961 radix readback profile lacks a defined node or parent".into());
    }
    // MUBUF puts VDATA first. The shader stores the sorted lane v6 in
    // the slot indexed by the original triangle v3.
    let mut remap = vec![UNSET; leaves];
    for (sorted, row) in rows.iter().enumerate() {
        let original = word(lookup, 4 * row[3] as usize) + row[2];
        remap[original as usize] = sorted as u32;
    }
    Ok([
        encoded(remap.into_iter()),
        encoded(nodes.into_iter().flatten()),
        encoded(parents.into_iter().skip(1)),
    ])
}

fn snapshot(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    view: Span,
) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; view.bytes as usize];
    read(view.address, &mut bytes).map_err(|reason| {
        format!(
            "F961 ordered input {:#x}+{:#x}: {reason}",
            view.address, view.bytes
        )
    })?;
    Ok(bytes)
}

fn view_snapshot(view: Span, bytes: &[u8], access: Access) -> Snapshot<'_> {
    Snapshot {
        address: view.address,
        bytes,
        access,
    }
}

/// The ordered reader supplies only current guest bytes, including the completed sort result.
pub fn prepare(
    request: &Request,
    shader: &[u32],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    authenticate_shader(shader)?;
    let work = launch_work(request)?;
    let raw_work = snapshot(&mut read, work)?;
    let views = bindings(request, work, &raw_work)?;
    let lookup = snapshot(&mut read, views.lookup)?;
    let morton = snapshot(&mut read, views.morton)?;
    let rows = checked_records(&morton, &lookup, request.groups[0] as usize)?;
    let parent_root = snapshot(&mut read, views.parent_root)?;
    if parent_root != [0; 4] {
        return Err("F961 retired root parent initializer is missing or stale".into());
    }
    let expected = expected_writes(&rows, &lookup)?;

    let preimages = views.writes.map(|view| snapshot(&mut read, view));
    let [remap, nodes, parents] = preimages;
    let [remap, nodes, parents] = [remap?, nodes?, parents?];
    let before = [
        view_snapshot(work, &raw_work, Access::ReadOnly),
        view_snapshot(views.lookup, &lookup, Access::ReadOnly),
        view_snapshot(views.morton, &morton, Access::ReadOnly),
        view_snapshot(views.parent_root, &parent_root, Access::ReadOnly),
        view_snapshot(views.writes[0], &remap, Access::ReadWrite),
        view_snapshot(views.writes[1], &nodes, Access::ReadWrite),
        view_snapshot(views.writes[2], &parents, Access::ReadWrite),
    ];
    // Fixed-address private work and data retain their guest pointer words. The
    // adjacent guard DWORDs force padding into the mapped runs at page boundaries.
    let data_first = views.writes[0].address;
    let data_end = end(views.writes[1]);
    let guards = [span(data_first - 4, 4)?, span(data_end, 4)?];
    let actual = [work, views.lookup, views.morton, views.parent_root];
    if guards
        .into_iter()
        .any(|guard| actual.into_iter().any(|input| overlaps(guard, input)))
    {
        return Err("F961 data guards overlap immutable bindings".into());
    }
    let mut snapshots = before.to_vec();
    snapshots.extend(guards.map(|guard| view_snapshot(guard, &GUARD, Access::ReadOnly)));
    let windows = Windows::new(&snapshots, &views.writes, &actual, LIMITS)?;
    let native = rdna2::lower(shader)?;
    rdna2::verify(shader, &native)?;
    if native.code.len() != NATIVE_DWORDS
        || native.vgprs != NATIVE_VGPRS
        || native.branches != 22
        || native.mads != 0
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
        || !native.islands.is_empty()
        || digest(&native.code) != NATIVE_SHA
    {
        return Err("F961 native code differs from its authenticated lowering".into());
    }
    Ok(Plan {
        request: *request,
        views,
        windows,
        native,
        expected,
    })
}

fn checked_writeback(
    plan: &Plan,
    completed: &[CompletedRun<'_>],
) -> Result<[Writeback; 3], String> {
    let merged = plan.windows.readback(completed)?;
    let mut writes = Vec::with_capacity(3);
    for (range, expected) in plan.views.writes.into_iter().zip(&plan.expected) {
        let source = merged
            .iter()
            .find(|write| {
                write.address <= range.address
                    && end(range) <= write.address + write.bytes.len() as u64
            })
            .ok_or("F961 native output does not cover the typed write range")?;
        let start = (range.address - source.address) as usize;
        let actual = &source.bytes[start..start + range.bytes as usize];
        if actual != expected {
            return Err(format!(
                "F961 native topology differs at typed range {:#x}+{:#x}",
                range.address, range.bytes
            ));
        }
        writes.push(Writeback {
            address: range.address,
            bytes: actual.to_vec(),
        });
    }
    writes
        .try_into()
        .map_err(|_| "F961 native output has an unexpected write count".into())
}

/// Runs the original Wave64 program and returns only its three defined guest writes.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
) -> Result<[Writeback; 3], String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting F961 context reset".into());
    }
    let mut pages = Vec::with_capacity(plan.windows.pages().len());
    for (index, region) in plan.windows.pages().enumerate() {
        let writable = plan
            .views
            .writes
            .into_iter()
            .any(|write| overlaps(write, region));
        let mut bo = if writable {
            device.alloc_at(region.bytes, DOMAIN_GTT, Some(region.address))
        } else {
            device.alloc_gpu_read_only_at(region.bytes, region.address)
        }?;
        plan.windows.stage(index, bo.try_bytes()?)?;
        pages.push(bo);
    }
    let code = device.alloc_shader(&plan.native.code)?;
    let request = &plan.request;
    let threads = request.threads[0];
    let groups = request.groups[0].div_ceil(threads);
    let tail = request.groups[0] - (groups - 1) * threads;
    let dispatch = pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc[0] & !0x3ff | (pm4::rsrc1(plan.native.vgprs, false) & 0x3f),
        rsrc2: request.rsrc[1],
        rsrc3: request.rsrc[2],
        threads: request.threads,
        groups: [groups, 1, 1],
        user_data: request.user_data[..11].to_vec(),
        wave32: false,
    };
    let mut stream = pm4::Stream::default();
    dispatch.emit_partial(&mut stream, [tail, 1, 1])?;
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut retained = vec![&ib, &code];
    retained.extend(pages.iter());
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &retained, TIMEOUT)?;
    if !matches!(wait, Wait::Done(_)) || context.query_reset_flags()? != 0 {
        return Err("F961 native dispatch failed to complete cleanly".into());
    }
    let completed = pages
        .iter_mut()
        .map(|bo| {
            Ok(CompletedRun {
                address: bo.va,
                bytes: bo.try_bytes()?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    checked_writeback(plan, &completed)
}
