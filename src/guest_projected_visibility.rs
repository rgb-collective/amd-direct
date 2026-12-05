//! Exact 78BAB projection with a proven dormant sample path.
//! The caller obtains ordered immutable snapshots and owns guest writeback.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType};
pub use crate::guest_depth_pyramid::Request;
use crate::guest_depth_pyramid::submit_depth_dispatch;
use crate::{gfx, isa::rdna2};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_BYTES: usize = 144 * 4;
const SHA: [u8; 32] = [
    0x94, 0x4e, 0xa5, 0xd0, 0xc7, 0x34, 0xc6, 0x31, 0x62, 0x6d, 0xd4, 0x5c, 0xa4, 0xfd, 0xa7, 0xe0,
    0x2c, 0xa6, 0x41, 0xd5, 0x97, 0x6c, 0x6b, 0xf2, 0x47, 0x6a, 0x22, 0xcf, 0xbd, 0xb6, 0x95, 0xe0,
];
const GUEST_LIMIT: u64 = 1 << 48;
const OUTPUT_RECORDS: u32 = 8196;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa5;

pub struct Plan {
    request: Request,
    readable: Vec<Range<u64>>,
    destination: Range<u64>,
    lowered: rdna2::Lowered,
    positions: Vec<u8>,
    input_records: u32,
    entity_select_low: u32,
    scene_data: [u32; 5],
    origin: [u32; 2],
    extent: [u32; 2],
    final_scale: u32,
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.destination.clone()
    }

    pub fn reads(&self) -> &[Range<u64>] {
        &self.readable
    }
}

#[derive(Clone, Copy)]
struct View {
    base: u64,
    stride: u32,
    records: u32,
}

impl View {
    fn parse(
        [low, high, records, control]: [u32; 4],
        stride: u32,
        flags: u32,
    ) -> Result<Self, String> {
        if high >> 16 != stride || control != flags || records == 0 {
            return Err("78BAB buffer does not match measured stride, controls or records".into());
        }
        let base = pointer(low, high & 0xffff);
        checked_range(base, u64::from(stride) * u64::from(records), 4)?;
        Ok(Self {
            base,
            stride,
            records,
        })
    }

    fn access(self, offset: u64, bytes: usize) -> Result<u64, String> {
        let size = u64::from(self.stride) * u64::from(self.records);
        if offset > u32::MAX.into() || offset > size || bytes as u64 > size - offset {
            return Err("78BAB selected buffer window exceeds its exact descriptor".into());
        }
        let address = self.base + offset;
        checked_range(address, bytes as u64, 4)?;
        Ok(address)
    }
}

fn pointer(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn checked_range(va: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    if va == 0 || va >= GUEST_LIMIT || va % alignment != 0 || size == 0 || size > GUEST_LIMIT - va {
        return Err("78BAB resource exceeds the aligned 48-bit range".into());
    }
    Ok(va..va + size)
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn capture<const N: usize>(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    reads: &mut Vec<Range<u64>>,
    address: u64,
    alignment: u64,
) -> Result<[u8; N], String> {
    let range = checked_range(address, N as u64, alignment)?;
    let mut bytes = [0; N];
    read(address, &mut bytes)?;
    reads.push(range);
    Ok(bytes)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// With width 1 the normalization (2, 10 and the reciprocal of 10) has
/// ample room to saturate both clamp lanes, independent of packed position.
/// The enclosure includes the multiply and add rounding of the lowered MADs.
fn prove_clipped(
    scene: [u32; 5],
    origin: [u32; 2],
    extent: [u32; 2],
    final_scale: u32,
) -> Result<(), String> {
    let [width, cx, cy, u, v] = scene.map(f32::from_bits);
    let scale = f32::from_bits(final_scale);
    if width != 1.0 || ![u, v, scale].into_iter().all(f32::is_finite) || !scale.is_sign_positive() {
        return Err("78BAB requires the proven clipped normalization and final scale".into());
    }
    for ((origin, center), extent) in origin
        .map(f32::from_bits)
        .into_iter()
        .zip([cx, cy])
        .zip(extent.map(f32::from_bits))
    {
        if ![origin, center, extent].into_iter().all(f32::is_finite)
            || origin.abs() > 8192.0
            || center.abs() > 8192.0
            || extent.abs() > 512.0
        {
            return Err("78BAB transform leaves the proven all-clipped operand range".into());
        }
        // The loaded halfword times 0x37800080 is in [0, 1.000001].
        let scaled = f64::from(extent) * 1.000_001;
        let delta = f64::from(origin) - f64::from(center);
        let lo = delta + scaled.min(0.0) - 1.0;
        let hi = delta + scaled.max(0.0) + 1.0;
        if lo <= 512.0 && hi >= -512.0 {
            return Err("78BAB packed position domain can reach an unproved sample branch".into());
        }
    }
    Ok(())
}

pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.initiator != 0x41
        || request.threads != [64, 1, 1]
        || !(1..=256).contains(&request.groups[0])
        || request.groups[1..] != [1, 1]
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c0142, 0x90, 0]
        || shader.len() != SHADER_BYTES
        || Sha256::digest(shader).as_slice() != SHA
    {
        return Err("78BAB shader or wave64 launch differs from the measured profile".into());
    }

    let u = request.user_data;
    let scene = pointer(u[2], u[3]);
    let local = pointer(u[4], u[5]);
    let scale_root = pointer(u[6], u[7]);
    checked_range(scene, 0x5a0, 8)?;
    let mut readable = Vec::with_capacity(12);
    let root = capture::<0x50>(&mut read, &mut readable, local, 8)?;
    let object = View::parse(words(&root), 1, 0x3000_5004)?;
    let input = View::parse(words(&root[0x10..]), 16, 0x5204)?;
    let output = View::parse(words(&root[0x40..]), 4, 0x5204)?;
    if object.records != 68 || output.records != OUTPUT_RECORDS {
        return Err("78BAB local buffer capabilities differ from measured descriptors".into());
    }
    let record_count = (64 * request.groups[0]).min(output.records);
    let destination = checked_range(output.base, u64::from(record_count) * 4, 4)?;

    let entities = View::parse(
        words(&capture::<16>(&mut read, &mut readable, scene + 0x590, 4)?),
        48,
        0x5204,
    )?;
    let transforms = View::parse(
        words(&capture::<16>(&mut read, &mut readable, scene + 0x1d0, 4)?),
        64,
        0x5204,
    )?;
    let table = View::parse(
        words(&capture::<16>(&mut read, &mut readable, scene + 0x4f0, 4)?),
        0xf8,
        0x5204,
    )?;
    if [entities.records, transforms.records, table.records] != [20000, 5000, 1] {
        return Err("78BAB scene capabilities differ from measured descriptors".into());
    }

    let [selector] = words(&capture::<4>(
        &mut read,
        &mut readable,
        object.access(0x14, 4)?,
        4,
    )?);
    let row = u64::from(
        selector
            .checked_mul(48)
            .ok_or("78BAB entity offset wraps shader u32")?,
    );
    let [entity] = words(&capture::<4>(
        &mut read,
        &mut readable,
        entities.access(row + 8, 4)?,
        4,
    )?);
    let row = u64::from(entity >> 16) * 64;
    let origin = words(&capture::<8>(
        &mut read,
        &mut readable,
        transforms.access(row, 8)?,
        4,
    )?);
    let extent = words(&capture::<8>(
        &mut read,
        &mut readable,
        transforms.access(row + 0xc, 8)?,
        4,
    )?);
    let scene_data = words(&capture::<20>(
        &mut read,
        &mut readable,
        table.access(0x80, 20)?,
        4,
    )?);
    let scale_base = u64::from_le_bytes(capture::<8>(&mut read, &mut readable, scale_root, 8)?);
    checked_range(scale_base, 0x44, 4)?;
    let [final_scale] = words(&capture::<4>(
        &mut read,
        &mut readable,
        scale_base + 0x40,
        4,
    )?);
    prove_clipped(scene_data, origin, extent, final_scale)?;

    let input_records = input.records.min(record_count);
    let input_len = (input_records as usize - 1) * 16 + 4;
    let input_range = checked_range(input.base, input_len as u64, 4)?;
    if readable
        .iter()
        .chain([&input_range])
        .any(|span| overlaps(span, &destination))
    {
        return Err("78BAB destination overlaps an immutable shader input".into());
    }
    let mut positions = vec![0u8; input_len];
    read(input.base, &mut positions)?;
    readable.push(input_range);
    // Keep OOB_SELECT=0 structured semantics at replay. Any excess lanes
    // return zero from D0, and the whole-domain clipping proof covers zero.
    let code = shader
        .chunks_exact(4)
        .map(|word| words::<1>(word)[0])
        .collect::<Vec<_>>();
    let lowered = rdna2::lower(&code)?;
    rdna2::verify(&code, &lowered)?;
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.mads,
        lowered.branches,
    ) != (224, 12, 6, 2)
    {
        return Err("78BAB lower no longer matches the proven 224-DWORD GFX1036 shader".into());
    }

    Ok(Plan {
        request: *request,
        readable,
        destination,
        lowered,
        positions,
        input_records,
        entity_select_low: entity & 0xffff,
        scene_data,
        origin,
        extent,
        final_scale,
    })
}

fn put_words(bytes: &mut [u8], offset: usize, values: &[u32]) {
    for (item, value) in bytes[offset..].chunks_exact_mut(4).zip(values) {
        item.copy_from_slice(&value.to_le_bytes());
    }
}

fn address(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn descriptor(va: u64, stride: u32, records: u32, control: u32) -> [u32; 4] {
    [
        va as u32,
        (stride << 16) | (va >> 32) as u32,
        records,
        control,
    ]
}

fn alloc<'d>(device: &'d Device, data: &[u8]) -> Result<Buffer<'d>, String> {
    let buffer = device.alloc_initialized(data, DOMAIN_GTT)?;
    checked_range(buffer.va, buffer.size, 256)?;
    Ok(buffer)
}

pub fn execute(device: &Device, plan: &Plan) -> Result<Vec<u8>, String> {
    gfx::raphael_ring(device, IpType::Compute)?;
    let mut input = device.alloc(
        u64::from(plan.input_records) * 16 + 2 * GUARD_BYTES as u64,
        DOMAIN_GTT,
    )?;
    checked_range(input.va, input.size, 256)?;
    input.try_bytes()?.fill(GUARD);
    input.try_bytes()?[GUARD_BYTES..][..plan.positions.len()].copy_from_slice(&plan.positions);
    let mut output = device.alloc(
        u64::from(OUTPUT_RECORDS) * 4 + 2 * GUARD_BYTES as u64,
        DOMAIN_GTT,
    )?;
    checked_range(output.va, output.size, 256)?;
    output.try_bytes()?.fill(GUARD);
    let mut local = [0u8; 0x50];
    let object = alloc(device, &[0u8; 68])?;
    let mut entity = [0u8; 48];
    put_words(&mut entity, 8, &[plan.entity_select_low]);
    let entity = alloc(device, &entity)?;
    let mut transform = [0u8; 64];
    put_words(&mut transform, 0, &plan.origin);
    put_words(&mut transform, 0xc, &plan.extent);
    let transform = alloc(device, &transform)?;
    let mut common = [0u8; 0xf8];
    put_words(&mut common, 0x80, &plan.scene_data);
    let common = alloc(device, &common)?;
    let mut scene = [0u8; 0x5a0];
    put_words(&mut scene, 0x590, &descriptor(entity.va, 48, 1, 0x5204));
    put_words(&mut scene, 0x1d0, &descriptor(transform.va, 64, 1, 0x5204));
    put_words(&mut scene, 0x4f0, &descriptor(common.va, 0xf8, 1, 0x5204));
    let scene = alloc(device, &scene)?;
    // These selectors only address the three authenticated compacted rows.
    put_words(&mut local, 0, &descriptor(object.va, 1, 68, 0x3000_5004));
    put_words(
        &mut local,
        0x10,
        &descriptor(
            input.va + GUARD_BYTES as u64,
            16,
            plan.input_records,
            0x5204,
        ),
    );
    put_words(
        &mut local,
        0x40,
        &descriptor(output.va + GUARD_BYTES as u64, 4, OUTPUT_RECORDS, 0x5204),
    );
    let local = alloc(device, &local)?;
    let global = alloc(device, &[0u8; 16])?;
    let mut scale = [0u8; 0x44];
    put_words(&mut scale, 0x40, &[plan.final_scale]);
    let scale = alloc(device, &scale)?;
    let mut scale_root = [0u8; 8];
    put_words(&mut scale_root, 0, &address(scale.va));
    let scale_root = alloc(device, &scale_root)?;
    let user_data = [global.va, scene.va, local.va, scale_root.va]
        .into_iter()
        .flat_map(address)
        .collect();
    submit_depth_dispatch(
        device,
        &device.first_ring(IpType::Compute)?,
        &plan.request,
        &plan.lowered,
        user_data,
        &[
            &global,
            &scene,
            &local,
            &scale_root,
            &scale,
            &object,
            &entity,
            &transform,
            &common,
            &input,
            &output,
        ],
    )?;

    let input_check = input.try_bytes()?;
    if input_check[GUARD_BYTES..][..plan.positions.len()] != plan.positions
        || input_check[..GUARD_BYTES]
            .iter()
            .chain(&input_check[GUARD_BYTES + plan.positions.len()..])
            .any(|&byte| byte != GUARD)
    {
        return Err("native 78BAB touched immutable input or its guards".into());
    }
    let output = output.try_bytes()?;
    let end = GUARD_BYTES + (plan.destination.end - plan.destination.start) as usize;
    if output[GUARD_BYTES..end].iter().any(|&byte| byte != 0)
        || output[..GUARD_BYTES]
            .iter()
            .chain(&output[end..])
            .any(|&byte| byte != GUARD)
    {
        return Err(
            "native 78BAB differs from the proven clipped output or changed its guards".into(),
        );
    }
    Ok(output[GUARD_BYTES..end].to_vec())
}
