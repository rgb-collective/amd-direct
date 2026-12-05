//! Replay the F3FF tile-list shader with its ordered all-zero DCC source.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub use crate::guest_worklist::Request;

pub const SHADER_DWORDS: usize = 120;
pub const SRT_BYTES: usize = 0x68;
pub const CONTROL_BYTES: usize = 0x18;
pub const ARGUMENT_BYTES: usize = 0x2c;
pub const METADATA_BYTES: usize = 0x3c000;

const SHADER_SHA: [u8; 32] = [
    0x72, 0xae, 0xc3, 0x3c, 0x8b, 0x60, 0x4f, 0x95, 0xf4, 0xc3, 0xb6, 0x17, 0x29, 0x54, 0xf5, 0x8c,
    0xb0, 0xc5, 0xc5, 0x6a, 0xa7, 0x76, 0x34, 0x34, 0xea, 0x3e, 0x94, 0xcc, 0x53, 0x62, 0xd1, 0xce,
];
const NATIVE_SHA: [u8; 32] = [
    0x4e, 0xa1, 0xcb, 0x9f, 0x7f, 0x20, 0xe7, 0xd3, 0x7c, 0xb6, 0x23, 0x57, 0x12, 0x56, 0x5c, 0x0e,
    0x38, 0xdb, 0x60, 0xf6, 0xaf, 0xdc, 0x6a, 0xc2, 0x19, 0x18, 0xd2, 0xc2, 0xa5, 0xeb, 0x44, 0xeb,
];
const GROUPS: [u32; 3] = [320, 180, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c_0081, 0x988, 0];
const CONTROLS: [u32; 6] = [2560, 1440, GROUPS[0], GROUPS[1], 0x7f, 0x180];
const COLOR_BYTES: u64 = 0x3980000;
const LIST_ROWS: u32 = GROUPS[0] * GROUPS[1];
const LIST_OFFSET: usize = 0x30;
const ARGUMENT_OFFSETS: [usize; 2] = [0x40, 0x50];
const TABLE_OFFSETS: [usize; 3] = [0x2b0, 0xaa0, 0x1e0];
const TABLE_FORMAT: u32 = 0x5204;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 0x10000;
const GUARD: u8 = 0xa7;
const COLOR_RESIDENT: usize = 0x4000000;
const METADATA_RESIDENT: usize = 0x100000;
const POISON_COLOR: [u32; 4] = [0x91f6_7c45, 0xd659_a4f1, 0xff02_828f, 0x40e2_0baf];
const TIMEOUT: Duration = Duration::from_secs(3);

/// Spans independently proved by the caller's completed DCC and 7163 producers.
/// The argument envelopes cover the two 12-byte records and intervening padding in each buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderedInputs {
    pub metadata: Range<u64>,
    pub arguments: [Range<u64>; 2],
}

/// Exact guest spans reached by preparation. The color allocation is used only to check aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Views {
    pub local: Range<u64>,
    pub controls: Range<u64>,
    pub table_descriptors: [Range<u64>; 3],
    pub tables: [Range<u64>; 3],
    pub color: Range<u64>,
    pub metadata: Range<u64>,
    pub arguments: [Range<u64>; 2],
    pub list: Range<u64>,
}

/// Immutable native replay plan. The F3FF zero-DCC path has no guest writes.
pub struct Plan {
    views: Views,
    code: rdna2::Lowered,
    local: [u8; SRT_BYTES],
    controls: [u8; CONTROL_BYTES],
    table_descriptors: [[u32; 4]; 3],
    tables: [Vec<u8>; 3],
    metadata: Vec<u8>,
    arguments: [[u8; ARGUMENT_BYTES]; 2],
    list: Vec<u8>,
}

impl Plan {
    pub fn views(&self) -> &Views {
        &self.views
    }
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|index| {
        let start = offset + index * 4;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn put_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (dest, word) in bytes[offset..offset + 4 * words.len()]
        .chunks_exact_mut(4)
        .zip(words)
    {
        dest.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn checked_range(va: u64, size: u64, align: u64) -> Result<Range<u64>, String> {
    if let Some(end) = va.checked_add(size).filter(|&end| end <= VA_LIMIT)
        && va >= 4096
        && size != 0
        && va.is_multiple_of(align)
    {
        return Ok(va..end);
    }
    Err("F3FF has an invalid guest address or extent".into())
}

fn buffer_view(
    descriptor: [u32; 4],
    stride: u32,
    records: u32,
    format: u32,
) -> Result<Range<u64>, String> {
    let [lo, hi, count, control] = descriptor;
    if hi >> 16 != stride || count != records || control != format {
        return Err("F3FF V# differs from its checked typed extent".into());
    }
    checked_range(address([lo, hi & 0xffff]), u64::from(stride * records), 4)
}

fn shared_descriptor_range(base: u64, offset: usize) -> Result<Range<u64>, String> {
    let va = base
        .checked_add(offset as u64)
        .filter(|_| base >= 4096 && base.is_multiple_of(8))
        .ok_or("F3FF shared descriptor address is invalid")?;
    checked_range(va, 16, 8)
}

fn image_ranges(texture: TSharp) -> Result<(Range<u64>, Range<u64>), String> {
    let [_, high, width_height, view, array, levels, meta_lo, meta_hi] = texture.0;
    // Keep the original R_X_64KB RGBA32_UINT image and compressed, pipe-aligned metadata
    // controls. Only the allocation address fields can move.
    if [
        high & !0xff,
        width_height,
        view,
        array,
        levels,
        meta_lo & 0x00ff_ffff,
    ] != [
        0xc4b0_0000,
        0x0167_c27f,
        0x91b0_0fac,
        0,
        0x0070_0000,
        0x006b_0000,
    ] {
        return Err("F3FF T# differs from the checked zero-DCC image".into());
    }
    let format = tile::format(75).ok_or("F3FF RGBA32_UINT format is unavailable")?;
    let layout = tile::Layout::new(&texture.surface(format, 1, 1)?)?;
    if layout.total_size != COLOR_BYTES || layout.base_align as usize != GUARD_BYTES {
        return Err("F3FF color layout differs from the checked footprint".into());
    }
    let color = checked_range(
        texture.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    let metadata = checked_range(
        (u64::from(meta_hi) << 16) | (u64::from(meta_lo >> 24) << 8),
        METADATA_BYTES as u64,
        GUARD_BYTES as u64,
    )?;
    Ok((color, metadata))
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || shader.len() != SHADER_DWORDS * 4
        || Sha256::digest(shader)[..] != SHADER_SHA
    {
        return Err("F3FF program or launch differs from the checked profile".into());
    }
    let original: Vec<_> = shader
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    let mut digest = Sha256::new();
    for word in &lowered.code {
        digest.update(word.to_le_bytes());
    }
    if lowered.vgprs != 5 || digest.finalize()[..] != NATIVE_SHA {
        return Err("F3FF lowering differs from the checked Radeon program".into());
    }
    Ok(lowered)
}

/// Snapshot the exact rooted resources after the caller verifies the original
/// release/wait/acquire ordering, DCC zero producer, and both 7163 argument buffers.
/// Dynamic indexing remains in the original GPU shader. Only the measured all-zero
/// DCC case is admitted, where the image load proves there are no active indices.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    ordered: &OrderedInputs,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let code = lower(request, shader)?;
    let local_range = checked_range(
        address([request.user_data[2], request.user_data[3]]),
        SRT_BYTES as u64,
        8,
    )?;
    let mut local = [0; SRT_BYTES];
    read(local_range.start, &mut local)?;
    let controls_range = checked_range(address(words(&local, 0x60)), CONTROL_BYTES as u64, 4)?;
    let (color, metadata) = image_ranges(TSharp(words(&local, 0x10)))?;
    let list_range = buffer_view(words(&local, LIST_OFFSET), 4, LIST_ROWS, TABLE_FORMAT)?;
    let [first, second] = ARGUMENT_OFFSETS.map(|off| words(&local, off));
    let argument_allocations = [
        buffer_view(first, 1, 64, 0x3000_5004)?,
        buffer_view(second, 1, 64, 0x3000_5004)?,
    ];
    let argument_ranges = argument_allocations
        .each_ref()
        .map(|range| range.start..range.start + ARGUMENT_BYTES as u64);
    if ordered.metadata != metadata || ordered.arguments != argument_ranges {
        return Err("F3FF image or arguments do not match the completed producers".into());
    }

    let shared = address([request.user_data[0], request.user_data[1]]);
    let [objects, flags, selectors] = TABLE_OFFSETS;
    let table_descriptor_ranges = [
        shared_descriptor_range(shared, objects)?,
        shared_descriptor_range(shared, flags)?,
        shared_descriptor_range(shared, selectors)?,
    ];
    let mut table_descriptors = [[0u32; 4]; 3];
    for (range, descriptor) in table_descriptor_ranges.iter().zip(&mut table_descriptors) {
        let mut data = [0; 16];
        read(range.start, &mut data)?;
        *descriptor = words(&data, 0);
    }
    let [objects, flags, selectors] = table_descriptors;
    let table_allocations = [
        buffer_view(objects, 48, 20_000, TABLE_FORMAT)?,
        buffer_view(flags, 12, 4_096, TABLE_FORMAT)?,
        buffer_view(selectors, 8, 257, TABLE_FORMAT)?,
    ];
    // The final indexed fetches are U16 at +32, U32 at +8, and U32 at +0.
    let [objects, flags, selectors] = table_allocations.each_ref();
    let table_ranges = [
        objects.start..objects.end - 14,
        flags.clone(),
        selectors.start..selectors.end - 4,
    ];
    let ranges = [
        &local_range,
        &controls_range,
        &color,
        &metadata,
        &list_range,
    ]
    .into_iter()
    .chain(&table_descriptor_ranges)
    .chain(&argument_allocations)
    .chain(&table_allocations)
    .collect::<Vec<_>>();
    for (index, range) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|prior| prior.start < range.end && range.start < prior.end)
        {
            return Err("F3FF has overlapping roots, images or buffer bindings".into());
        }
    }

    let mut controls = [0; CONTROL_BYTES];
    read(controls_range.start, &mut controls)?;
    if words::<6>(&controls, 0) != CONTROLS {
        return Err("F3FF controls differ from the checked image and list geometry".into());
    }
    let mut metadata_bytes = vec![0; METADATA_BYTES];
    read(metadata.start, &mut metadata_bytes)?;
    if metadata_bytes.iter().any(|&key| key != 0) {
        return Err("F3FF requires every completed DCC key to be zero".into());
    }

    let mut arguments = [[0; ARGUMENT_BYTES]; 2];
    for (range, bytes) in argument_ranges.iter().zip(&mut arguments) {
        read(range.start, bytes)?;
        if [0, 0x20].map(|offset| words::<3>(bytes, offset)) != [[0, 1, 1]; 2] {
            return Err("F3FF requires unchanged completed 7163 argument records".into());
        }
    }
    let mut list = vec![0; (list_range.end - list_range.start) as usize];
    read(list_range.start, &mut list)?;
    let mut tables = table_ranges
        .each_ref()
        .map(|range| vec![0; (range.end - range.start) as usize]);
    for (range, table) in table_ranges.iter().zip(&mut tables) {
        read(range.start, table)?;
    }
    Ok(Plan {
        views: Views {
            local: local_range,
            controls: controls_range,
            table_descriptors: table_descriptor_ranges,
            tables: table_ranges,
            color,
            metadata,
            arguments: argument_ranges,
            list: list_range,
        },
        code,
        local,
        controls,
        table_descriptors,
        tables,
        metadata: metadata_bytes,
        arguments,
        list,
    })
}

struct Guarded<'d> {
    buffer: Buffer<'d>,
    size: usize,
}

impl<'d> Guarded<'d> {
    fn allocate(device: &'d Device, size: usize) -> Result<Self, String> {
        let mut buffer = device.alloc((size + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
        checked_range(buffer.va, buffer.size, GUARD_BYTES as u64)?;
        buffer.try_bytes()?.fill(GUARD);
        Ok(Self { buffer, size })
    }

    fn stage(device: &'d Device, bytes: &[u8]) -> Result<Self, String> {
        let mut allocation = Self::allocate(device, bytes.len())?;
        allocation.body()?.copy_from_slice(bytes);
        Ok(allocation)
    }

    fn va(&self) -> u64 {
        self.buffer.va + GUARD_BYTES as u64
    }

    fn body(&mut self) -> Result<&mut [u8], String> {
        Ok(&mut self.buffer.try_bytes()?[GUARD_BYTES..GUARD_BYTES + self.size])
    }

    fn check(&mut self, role: &str, expected: Option<&[u8]>) -> Result<(), String> {
        let data = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.size;
        if data[..GUARD_BYTES]
            .iter()
            .chain(&data[end..])
            .any(|&byte| byte != GUARD)
            || expected.is_some_and(|bytes| data[GUARD_BYTES..end] != *bytes)
        {
            return Err(format!("native F3FF modified its checked {role} backing"));
        }
        Ok(())
    }
}

fn bind_buffer(root: &mut [u8], offset: usize, mut view: [u32; 4], va: u64) {
    let [lo, hi] = address_words(va);
    view[0] = lo;
    view[1] = (view[1] & !0xffff) | hi;
    put_words(root, offset, &view);
}

/// Execute the verified original shader with private BOs. Zero metadata supplies
/// all sampled texels on this Radeon profile. Nonzero poison in the color BO makes
/// an accidental read through expanded storage observable in the unchanged-output check.
pub fn execute(device: &Device, plan: &Plan) -> Result<Duration, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut arguments = [
        Guarded::stage(device, &plan.arguments[0])?,
        Guarded::stage(device, &plan.arguments[1])?,
    ];
    let mut list = Guarded::stage(device, &plan.list)?;
    let mut tables = plan
        .tables
        .iter()
        .map(|table| Guarded::stage(device, table))
        .collect::<Result<Vec<_>, _>>()?;

    let mut color = Guarded::allocate(device, COLOR_RESIDENT)?;
    let mut poison = [0; 16];
    put_words(&mut poison, 0, &POISON_COLOR);
    for texel in color.body()?.chunks_exact_mut(poison.len()) {
        texel.copy_from_slice(&poison);
    }
    let mut metadata = Guarded::allocate(device, METADATA_RESIDENT)?;
    let native_metadata = metadata.body()?;
    native_metadata.fill(0xff);
    native_metadata[..METADATA_BYTES].copy_from_slice(&plan.metadata);

    let mut shared_bytes = [GUARD; 0xab0];
    for ((offset, descriptor), table) in TABLE_OFFSETS
        .into_iter()
        .zip(plan.table_descriptors)
        .zip(&tables)
    {
        bind_buffer(&mut shared_bytes, offset, descriptor, table.va());
    }
    let mut shared = Guarded::stage(device, &shared_bytes)?;
    let mut local = Guarded::allocate(device, 0xa0)?;
    let mut local_bytes = [0; 0xa0];
    local_bytes[..SRT_BYTES].copy_from_slice(&plan.local);
    local_bytes[0x88..].copy_from_slice(&plan.controls);
    put_words(&mut local_bytes, 0x60, &address_words(local.va() + 0x88));

    let mut image = words::<8>(&plan.local, 0x10);
    image[0] = (color.va() >> 8) as u32;
    image[1] = (image[1] & !0xff) | (color.va() >> 40) as u32;
    image[6] = (image[6] & 0x00ff_ffff) | (((metadata.va() >> 8) as u32 & 0xff) << 24);
    image[7] = (metadata.va() >> 16) as u32;
    put_words(&mut local_bytes, 0x10, &image);
    bind_buffer(
        &mut local_bytes,
        LIST_OFFSET,
        words(&plan.local, LIST_OFFSET),
        list.va(),
    );
    for (index, (offset, argument)) in ARGUMENT_OFFSETS.into_iter().zip(&arguments).enumerate() {
        let descriptor = words(&plan.local, offset);
        bind_buffer(&mut local_bytes, offset, descriptor, argument.va());
        // Preserve the adjoining 7163 SRT layout in the checked native envelope.
        bind_buffer(
            &mut local_bytes,
            SRT_BYTES + index * 16,
            descriptor,
            argument.va(),
        );
    }
    local.body()?.copy_from_slice(&local_bytes);

    let code = device.alloc_shader(&plan.code.code)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0] & !0x3ff | (pm4::rsrc1(plan.code.vgprs, false) & 0x3f),
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: [address_words(shared.va()), address_words(local.va())].concat(),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut buffers = vec![
        &ib,
        &code,
        &shared.buffer,
        &local.buffer,
        &list.buffer,
        &color.buffer,
        &metadata.buffer,
    ];
    buffers.extend(arguments.iter().chain(&tables).map(|buffer| &buffer.buffer));
    let completed = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &buffers, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let duration = match completed? {
        Wait::Done(duration) if reset == 0 => duration,
        status => return Err(format!("native F3FF failed ({status:?}, reset {reset:#x})")),
    };

    for (argument, before) in arguments.iter_mut().zip(&plan.arguments) {
        argument.check("7163 argument", Some(before))?;
    }
    list.check("tile list", Some(&plan.list))?;
    for (table, before) in tables.iter_mut().zip(&plan.tables) {
        table.check("shared table", Some(before))?;
    }
    shared.check("shared descriptors", Some(&shared_bytes))?;
    local.check("local descriptors and controls", Some(&local_bytes))?;
    metadata.check("DCC metadata guard", None)?;
    color.check("source color guard", None)?;
    let keys = metadata.body()?;
    if keys[..METADATA_BYTES] != plan.metadata
        || keys[METADATA_BYTES..].iter().any(|&key| key != 0xff)
    {
        return Err("native F3FF modified its DCC metadata".into());
    }
    if color
        .body()?
        .chunks_exact(poison.len())
        .any(|texel| texel != poison)
    {
        return Err("native F3FF modified its controlled source color".into());
    }
    Ok(duration)
}
