//! A2C2 triangle payloads and optional F961-remapped leaf references.

use super::{
    Callables, Captures, INDEX_CALLABLE_DWORDS, POSITION_CALLABLE_DWORDS, Request as Launch,
    check_span, digest, lower, pointer, set_pointer, snapshot_geometry, word,
};
pub use crate::guest_cull::windows::{Span, Writeback};
use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_cull::windows::{Access, CompletedRun, Limits, Plan as Windows, Snapshot},
    isa::rdna2,
    pm4,
};
use std::{collections::BTreeMap, time::Duration};

pub const SHADER_DWORDS: usize = 160;
pub const WORK_BYTES: usize = 0x118;
const MAX_LEAVES: u32 = 13_494;
const MAX_SLICE: u32 = 10_870;
const SHA: &str = "8e9122750f332d9b2ab909f9e6c79de7b16c3579bfdbea239029c1a1c1a9f483";
const NATIVE_SHA: &str = "9ede4239717294e4040715b94a25d3aeb3bc5dfe6b943c6703d421ed90b31dd1";
const RETIRED_REMAP: u32 = 0x8000_0000;
const OBJECT_MASK: u32 = 0x3fff_ffff;
const POSITION_ROW: u64 = 64;
const POSITION_BYTES: u64 = 36;
const MARKER_OFFSET: u64 = 60;
const LINK_BYTES: u64 = 8;
const LIMITS: Limits = Limits {
    spans: 9 * MAX_SLICE as usize + 2048 + 16,
    captured_bytes: 4 * 1024 * 1024,
    mapped_bytes: 8 * 1024 * 1024,
};
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub launch: Launch,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadKind {
    Work = 0,
    Geometry = 1,
    F961Remap = 2,
    PositionPreimage = 3,
    ObjectPreimage = 4,
    LinkPreimage = 5,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Views {
    pub work: Span,
    pub geometry_flags: Span,
    pub positions: Span,
    pub object_ids: Span,
    pub remap: Option<Span>,
    pub link_storage: Option<Span>,
}

pub struct Plan {
    request: Request,
    views: Views,
    reachable_writes: Vec<Span>,
    link_checks: BTreeMap<u64, [u32; 2]>,
    position_preimage: Vec<u8>,
    windows: Windows,
    caller: rdna2::Lowered,
    callables: Callables,
}

impl Plan {
    pub fn views(&self) -> &Views {
        &self.views
    }

    pub fn writes(&self) -> &[Span] {
        &self.reachable_writes
    }
}

fn span(address: u64, bytes: u64) -> Result<Span, String> {
    check_span(address, bytes as usize, 4)?;
    if bytes == 0 {
        return Err("A2C2 cannot bind an empty view".into());
    }
    Ok(Span { address, bytes })
}

fn pointer_at(work: &[u8], at: usize) -> u64 {
    pointer(word(work, at), word(work, at + 4))
}

fn overlaps(a: Span, b: Span) -> bool {
    a.address < b.address + b.bytes && b.address < a.address + a.bytes
}

fn disjoint(spans: &[Span]) -> Result<(), String> {
    for (index, a) in spans.iter().copied().enumerate() {
        if spans[..index].iter().any(|&b| overlaps(a, b)) {
            return Err("A2C2 typed work or data allocations overlap".into());
        }
    }
    Ok(())
}

fn validate_launch(request: &Request, shader: &[u32]) -> Result<Span, String> {
    let launch = &request.launch;
    let u = launch.user_data;
    if shader.len() != SHADER_DWORDS || digest(shader) != SHA {
        return Err("A2C2 original program differs from the authenticated code".into());
    }
    if !(1..=MAX_SLICE).contains(&launch.groups[0])
        || launch.groups[1..] != [1, 1]
        || launch.threads != [64, 1, 1]
        || launch.rsrc != [0x402c_0306, 0xa0, 0]
        || launch.initiator != 0x61
        || request.flags & 0x4000_0000 != 0
        || u[13] != 0
        || u[12] != u[14]
        || u[12]
            .checked_add(launch.groups[0])
            .is_none_or(|end| end > MAX_LEAVES)
        || u[..12].iter().skip(1).step_by(2).any(|&hi| hi > 0xffff)
    {
        return Err("A2C2 launch differs from the observed partial-wave profile".into());
    }
    span(pointer(u[0], u[1]), WORK_BYTES as u64)
}

fn buffer(work: &[u8], offset: usize, stride: u32, count: u32) -> Result<Span, String> {
    if word(work, offset + 4) >> 16 != stride
        || word(work, offset + 8) != count
        || word(work, offset + 12) != 0x5204
    {
        return Err(format!(
            "A2C2 work V# at +{offset:#x} differs from the checked layout"
        ));
    }
    let address = pointer(word(work, offset), word(work, offset + 4) & 0xffff);
    span(address, u64::from(count) * u64::from(stride))
}

fn slice(pool: Span, first: u32, count: u32, stride: u64) -> Span {
    let offset = u64::from(first) * stride;
    let bytes = u64::from(count) * stride;
    debug_assert!(offset + bytes <= pool.bytes);
    Span {
        address: pool.address + offset,
        bytes,
    }
}

/// The work header must come from the same completed guest generation as the original
/// D53E slice. The dispatcher matches that receipt and the F961 remap independently.
pub fn describe(request: &Request, shader: &[u32], work: &[u8]) -> Result<Views, String> {
    let work_span = validate_launch(request, shader)?;
    describe_work(request, work_span, work)
}

fn describe_work(request: &Request, work_span: Span, work: &[u8]) -> Result<Views, String> {
    let u = request.launch.user_data;
    let count = request.launch.groups[0];
    if work.len() != WORK_BYTES {
        return Err("A2C2 work header has the wrong size".into());
    }
    let leaves = word(work, 0x80);
    if !(2..=MAX_LEAVES).contains(&leaves)
        || word(work, 0x84) != leaves
        || word(work, 0x7c) != leaves - 1
        || u[12] + count > leaves
    {
        return Err("A2C2 work counts differ from the typed leaf slice".into());
    }
    let objects = word(work, 0xb8);
    let object = request.flags & OBJECT_MASK;
    if !(1..=16).contains(&objects) || object >= objects {
        return Err("A2C2 object is outside the immutable geometry table".into());
    }
    let geometry = buffer(work, 0xb0, 0x78, objects)?;
    let object_address = geometry.address + u64::from(object) * 0x78;
    if pointer(u[10], u[11]) != object_address
        || pointer(u[4], u[5]) != object_address + 8
        || pointer(u[8], u[9]) != object_address + 16
    {
        return Err("A2C2 callables do not address the selected geometry row".into());
    }
    let position_pool = buffer(work, 0xc0, POSITION_ROW as u32, leaves)?;
    let object_pool = buffer(work, 0xe0, 4, leaves)?;
    let mut active = vec![work_span, geometry, position_pool, object_pool];
    let (remap, link_storage) = if request.flags & RETIRED_REMAP != 0 {
        let remap = span(pointer_at(work, 0x40), u64::from(leaves) * 4)?;
        let links = span(pointer_at(work, 0xa0), u64::from(leaves) * LINK_BYTES)?;
        active.extend([remap, links]);
        (Some(slice(remap, u[14], count, 4)), Some(links))
    } else {
        (None, None)
    };
    disjoint(&active)?;
    Ok(Views {
        work: work_span,
        geometry_flags: span(object_address + 4, 4)?,
        positions: slice(position_pool, u[12], count, POSITION_ROW),
        object_ids: slice(object_pool, u[12], count, 4),
        remap,
        link_storage,
    })
}

fn take(
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    kind: ReadKind,
    range: Span,
) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; range.bytes as usize];
    read(kind, range.address, &mut bytes).map_err(|error| {
        format!(
            "A2C2 {kind:?} {:#x}+{:#x}: {error}",
            range.address, range.bytes
        )
    })?;
    Ok(bytes)
}

fn links(
    request: &Request,
    work: &[u8],
    geometry_flags: u32,
    remap: &[u8],
    storage: Span,
) -> Result<BTreeMap<u64, [u32; 2]>, String> {
    let first = request.launch.user_data[12];
    let leaves = word(work, 0x80);
    let mut output = BTreeMap::new();
    for index in 0..request.launch.groups[0] {
        let sorted = word(remap, 4 * index as usize);
        if sorted >= leaves {
            return Err("A2C2 retired F961 remap exceeds the leaf pool".into());
        }
        let expected = [
            (word(work, 0x84) + 4 + first + index) << 3,
            (geometry_flags << 30) | RETIRED_REMAP | index,
        ];
        if output
            .insert(storage.address + u64::from(sorted) * LINK_BYTES, expected)
            .is_some()
        {
            return Err("A2C2 retired F961 remap is not injective in the typed slice".into());
        }
    }
    Ok(output)
}

fn adjacent_links(expected: &BTreeMap<u64, [u32; 2]>) -> Vec<Span> {
    let mut runs: Vec<Span> = Vec::new();
    for &address in expected.keys() {
        if let Some(last) = runs
            .last_mut()
            .filter(|last| last.address + last.bytes == address)
        {
            last.bytes += LINK_BYTES;
        } else {
            runs.push(Span {
                address,
                bytes: LINK_BYTES,
            });
        }
    }
    runs
}

/// Read ordered source and preimages by role. The returned plan writes only the selected
/// C0/E0 rows and, in bit31 mode, the F961-remapped indices of A0.
pub fn prepare(
    request: &Request,
    shader: &[u32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let work_span = validate_launch(request, shader)?;
    let caller = lower(shader, false, [176, 28, 0, 3], NATIVE_SHA)?;
    let work = take(&mut read, ReadKind::Work, work_span)?;
    let views = describe_work(request, work_span, &work)?;
    let flags = take(&mut read, ReadKind::Geometry, views.geometry_flags)?;
    let mut geometry: Captures = vec![
        (views.work.address, work),
        (views.geometry_flags.address, flags),
    ];
    let u = request.launch.user_data;
    let mut geo_read = |va, bytes: &mut [u8]| read(ReadKind::Geometry, va, bytes);
    let callables = Callables::capture(&mut geo_read, pointer(u[2], u[3]), pointer(u[6], u[7]))?;
    snapshot_geometry(
        &mut geometry,
        &mut geo_read,
        pointer(u[4], u[5]),
        pointer(u[8], u[9]),
        request.launch.groups[0],
    )?;
    let mut link_checks = BTreeMap::new();
    if let Some((remap, storage)) = views.remap.zip(views.link_storage) {
        let remap_bytes = take(&mut read, ReadKind::F961Remap, remap)?;
        link_checks = links(
            request,
            &geometry[0].1,
            word(&geometry[1].1, 0),
            &remap_bytes,
            storage,
        )?;
        geometry.push((remap.address, remap_bytes));
    }
    let mut preimages = vec![
        (
            views.positions,
            take(&mut read, ReadKind::PositionPreimage, views.positions)?,
        ),
        (
            views.object_ids,
            take(&mut read, ReadKind::ObjectPreimage, views.object_ids)?,
        ),
    ];
    let mut reachable_writes = vec![views.object_ids];
    for index in 0..u64::from(request.launch.groups[0]) {
        let address = views.positions.address + POSITION_ROW * index;
        reachable_writes.push(Span {
            address,
            bytes: POSITION_BYTES,
        });
        reachable_writes.push(Span {
            address: address + MARKER_OFFSET,
            bytes: 4,
        });
    }
    let mut storage_writes = vec![views.positions, views.object_ids];
    for run in adjacent_links(&link_checks) {
        preimages.push((run, take(&mut read, ReadKind::LinkPreimage, run)?));
        reachable_writes.push(run);
        storage_writes.push(run);
    }
    reachable_writes.sort_unstable_by_key(|span| span.address);
    if reachable_writes
        .windows(2)
        .any(|pair| overlaps(pair[0], pair[1]))
    {
        return Err("A2C2 typed writes overlap".into());
    }

    let mut protected: Vec<_> = geometry
        .iter()
        .map(|(address, bytes)| Span {
            address: *address,
            bytes: bytes.len() as u64,
        })
        .collect();
    protected.extend([
        span(callables.index_va, INDEX_CALLABLE_DWORDS as u64 * 4)?,
        span(callables.position_va, POSITION_CALLABLE_DWORDS as u64 * 4)?,
    ]);
    let mut snapshots: Vec<_> = geometry
        .iter()
        .map(|(address, bytes)| Snapshot {
            address: *address,
            bytes,
            access: Access::ReadOnly,
        })
        .collect();
    snapshots.extend(preimages.iter().map(|(range, bytes)| Snapshot {
        address: range.address,
        bytes,
        access: Access::ReadWrite,
    }));
    let windows = Windows::new(&snapshots, &storage_writes, &protected, LIMITS)?;
    Ok(Plan {
        request: *request,
        views,
        reachable_writes,
        link_checks,
        position_preimage: std::mem::take(&mut preimages[0].1),
        windows,
        caller,
        callables,
    })
}

fn check_output(plan: &Plan, completed: &[CompletedRun<'_>]) -> Result<Vec<Writeback>, String> {
    plan.windows.readback(completed)?;
    let read = |address, bytes: u64| {
        let run = completed
            .iter()
            .find(|run| {
                run.address <= address && address + bytes <= run.address + run.bytes.len() as u64
            })
            .ok_or("A2C2 typed bytes are outside the completed runs")?;
        let start = (address - run.address) as usize;
        Ok::<_, String>(&run.bytes[start..start + bytes as usize])
    };
    let positions = read(plan.views.positions.address, plan.views.positions.bytes)?;
    let before = plan.position_preimage.chunks_exact(POSITION_ROW as usize);
    let ids = read(plan.views.object_ids.address, plan.views.object_ids.bytes)?;
    for (index, ((row, prior), id)) in positions
        .chunks_exact(POSITION_ROW as usize)
        .zip(before)
        .zip(ids.chunks_exact(4))
        .enumerate()
    {
        if !row[..POSITION_BYTES as usize]
            .chunks_exact(4)
            .all(|word_bytes| f32::from_bits(word(word_bytes, 0)).is_finite())
            || row[POSITION_BYTES as usize..MARKER_OFFSET as usize]
                != prior[POSITION_BYTES as usize..MARKER_OFFSET as usize]
            || word(row, MARKER_OFFSET as usize) != 9
            || word(id, 0) != plan.request.flags & OBJECT_MASK
        {
            return Err(format!(
                "A2C2 invalid triangle output or metadata at row {index}"
            ));
        }
    }
    for (&address, expected) in &plan.link_checks {
        let row = read(address, LINK_BYTES)?;
        if [word(row, 0), word(row, 4)] != *expected {
            return Err(format!("A2C2 leaf reference differs at {address:#x}"));
        }
    }
    plan.reachable_writes
        .iter()
        .map(|range| {
            Ok(Writeback {
                address: range.address,
                bytes: read(range.address, range.bytes)?.to_vec(),
            })
        })
        .collect()
}

/// Runs the original geometry traversal with a partial final wave and retires exact spans.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
) -> Result<Vec<Writeback>, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting A2C2 context reset".into());
    }
    let mut pages = Vec::with_capacity(plan.windows.pages().len());
    for (index, region) in plan.windows.pages().enumerate() {
        let mut bo = if plan
            .reachable_writes
            .iter()
            .copied()
            .any(|range| overlaps(range, region))
        {
            device.alloc_at(region.bytes, DOMAIN_GTT, Some(region.address))
        } else {
            device.alloc_gpu_read_only_at(region.bytes, region.address)
        }?;
        plan.windows.stage(index, bo.try_bytes()?)?;
        pages.push(bo);
    }
    let code = device.alloc_shader(&plan.caller.code)?;
    let index_code = device.alloc_shader(&plan.callables.index.code)?;
    let position_code = device.alloc_shader(&plan.callables.position.code)?;
    let launch = &plan.request.launch;
    let mut user_data = launch.user_data.to_vec();
    user_data.push(plan.request.flags);
    set_pointer(&mut user_data[2..4], index_code.va)?;
    set_pointer(&mut user_data[6..8], position_code.va)?;
    let groups = launch.groups[0].div_ceil(64);
    let tail = launch.groups[0] - (groups - 1) * 64;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: launch.rsrc[0] & !0x3ff | (pm4::rsrc1(28, false) & 0x3f),
        rsrc2: launch.rsrc[1],
        rsrc3: launch.rsrc[2],
        threads: launch.threads,
        groups: [groups, 1, 1],
        user_data,
        wave32: false,
    }
    .emit_partial(&mut stream, [tail, 1, 1])?;
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut retained = vec![&ib, &code, &index_code, &position_code];
    retained.extend(pages.iter());
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &retained, TIMEOUT)?;
    if !matches!(wait, Wait::Done(_)) || context.query_reset_flags()? != 0 {
        return Err("A2C2 rejected incomplete native compute".into());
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
    check_output(plan, &completed)
}
