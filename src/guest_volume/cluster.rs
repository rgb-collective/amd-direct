//! Classifies the captured scene's lights into the guest's cluster buffer.

use super::{
    INITIATOR, Output, Request, THREADS, address, checked_range, dwords, exact_span, native,
    overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const CLUSTER_DWORDS: usize = 1256;
pub const CLUSTER_SRT_BYTES: usize = 0x38;
pub const CLUSTER_RSRC: [u32; 3] = [0x402c_014d, 0x138c, 0];

const SHA256: [u8; 32] = [
    0xfc, 0x23, 0x0e, 0xa9, 0x7f, 0x1b, 0xd0, 0x87, 0xc8, 0x80, 0xf3, 0xd9, 0xc7, 0x7c, 0x61, 0x3a,
    0xf9, 0xe4, 0x43, 0x0d, 0x23, 0x81, 0xfc, 0x38, 0x7e, 0xe3, 0x70, 0xb1, 0x7c, 0xc5, 0xf0, 0x1c,
];
const GLOBAL_BYTES: usize = 0x170;
const CONSTANTS_BYTES: usize = 0x7fc;
const TABLE_BYTES: usize = 0x1010;
const MAX_LIGHTS: u32 = 248;
const CLUSTER_WORDS: u32 = 20 * 20 * 120 * 8;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa5;

pub struct ClusterViews {
    pub inputs: [Range<u64>; 2],
    pub active_input_bytes: [u32; 2],
    pub output: Range<u64>,
}

struct Plan {
    views: ClusterViews,
    constant_descriptor: [u32; 4],
    constants: [u8; CONSTANTS_BYTES],
    table: [u8; TABLE_BYTES],
}

fn typed_range(
    descriptor: [u32; 4],
    stride: u32,
    records: u32,
    format: u32,
) -> Result<Range<u64>, String> {
    let [low, high, count, flags] = descriptor;
    if high >> 16 != stride || count != records || flags != format {
        return Err("cluster buffer differs from its captured stride, bounds or format".into());
    }
    checked_range(
        address(low, high & 0xffff),
        u64::from(count) * u64::from(stride),
        u64::from(stride),
    )
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != [5, 5, 30]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != CLUSTER_RSRC
        || shader.len() != CLUSTER_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("cluster shader or launch differs from the captured profile".into());
    }
    let user = request.user_data;
    let root = checked_range(address(user[4], user[5]), CLUSTER_SRT_BYTES as u64, 8)?;
    exact_span(srt, &root)?;
    let shared = checked_range(address(user[2], user[3]), GLOBAL_BYTES as u64, 8)?;
    let bounds = buffer_range(dwords(srt.bytes), 0x200, MAX_LIGHTS)?;
    let positions = typed_range(dwords(&srt.bytes[0x10..]), 8, 2 * MAX_LIGHTS, 0x47fac)?;
    let output = typed_range(dwords(&srt.bytes[0x20..]), 4, CLUSTER_WORDS, 0x14204)?;
    let table_address = checked_range(
        address(srt_word(srt.bytes, 0x30), srt_word(srt.bytes, 0x34)),
        TABLE_BYTES as u64,
        8,
    )?;
    let mut descriptor = [0; 16];
    read(shared.start + 0x160, &mut descriptor)?;
    let constant_descriptor = dwords(&descriptor);
    let constant_range = buffer_range(constant_descriptor, CONSTANTS_BYTES, 1)?;
    let ranges = [
        &root,
        &shared,
        &bounds,
        &positions,
        &output,
        &table_address,
        &constant_range,
    ];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("cluster dispatch needs disjoint buffers and immutable parameters".into());
        }
    }
    let mut table = [0; TABLE_BYTES];
    read(table_address.start, &mut table)?;
    if dwords::<4>(&table[0x1000..]) != [0; 4] {
        return Err("cluster dispatch enables an unverified auxiliary grid or record table".into());
    }
    let mut constants = [0; CONSTANTS_BYTES];
    read(constant_range.start, &mut constants)?;
    let light_count = srt_word(&constants, 0x6f0);
    let scale = f32::from_bits(srt_word(&constants, 0x6f8));
    if srt_word(&constants, 0x6ec) != 20
        || light_count > MAX_LIGHTS
        || !scale.is_finite()
        || scale <= 0.0
        || dwords::<3>(&constants[0x6dc..])
            .iter()
            .any(|&word| !f32::from_bits(word).is_finite())
    {
        return Err(
            "cluster dispatch has incompatible dimensions, light count or coordinates".into(),
        );
    }
    Ok(Plan {
        views: ClusterViews {
            inputs: [bounds, positions],
            active_input_bytes: [light_count * 0x200, light_count * 2 * 8],
            output,
        },
        constant_descriptor,
        constants,
        table,
    })
}

fn srt_word(bytes: &[u8], offset: usize) -> u32 {
    dwords::<1>(&bytes[offset..])[0]
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<ClusterViews, String> {
    Ok(plan(request, shader, srt, read)?.views)
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    inputs: &[GuestSpan<'_>],
    before: GuestSpan<'_>,
) -> Result<Output, String> {
    let plan = plan(request, shader, srt, read)?;
    let [bounds, positions] = inputs else {
        return Err("cluster dispatch needs both checked ordered uploads".into());
    };
    exact_span(*bounds, &plan.views.inputs[0])?;
    exact_span(*positions, &plan.views.inputs[1])?;
    exact_span(before, &plan.views.output)?;
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let native = rdna2::lower(&words)?;
    rdna2::verify(&words, &native)?;
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
    ) != (1592, 57, 106, 34)
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
    {
        return Err("cluster shader lowering differs from the checked program".into());
    }

    let bounds = stage(device, bounds.bytes, 4)?;
    let positions = stage(device, positions.bytes, 8)?;
    let constants = stage(device, &plan.constants, 4)?;
    let table = stage(device, &plan.table, 8)?;
    let end = GUARD_BYTES + before.bytes.len();
    let mut output = device.alloc((end + GUARD_BYTES) as u64, DOMAIN_GTT)?;
    checked_range(output.va, output.size, 4)?;
    let memory = output.try_bytes()?;
    memory.fill(GUARD);
    memory[GUARD_BYTES..end].copy_from_slice(before.bytes);
    let mut shared = [0; GLOBAL_BYTES];
    put_words(
        &mut shared[0x160..],
        &rebase_vsharp(plan.constant_descriptor, constants.va),
    );
    let shared = stage(device, &shared, 8)?;
    let mut root = [0; CLUSTER_SRT_BYTES];
    for (offset, base) in [
        (0, bounds.va),
        (0x10, positions.va),
        (0x20, output.va + GUARD_BYTES as u64),
    ] {
        put_words(
            &mut root[offset..offset + 16],
            &rebase_vsharp(dwords(&srt.bytes[offset..]), base),
        );
    }
    put_words(&mut root[0x30..], &address_words(table.va));
    let root = stage(device, &root, 8)?;
    let user = [0, shared.va, root.va]
        .into_iter()
        .flat_map(address_words)
        .collect();
    native::submit(
        device,
        request,
        &native,
        user,
        &[
            &root, &shared, &bounds, &positions, &constants, &table, &output,
        ],
    )?;
    let after = output.try_bytes()?;
    if after[..GUARD_BYTES]
        .iter()
        .chain(&after[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("cluster shader changed an allocation guard".into());
    }
    Ok(Output {
        guest_va: before.guest_va,
        guest_bytes: after[GUARD_BYTES..end].to_vec(),
    })
}
