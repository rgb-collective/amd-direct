//! Native replay of CS2711's bounded RGB10A2 image clear.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 24;
pub const STORAGE_BYTES: usize = 0x40000;

const SHADER_SHA256: &str = "e808a3d6c0a301dadaad0b9314b01a72e2f6c0466f7f36a8dc369893290bfa75";
const NATIVE_SHA256: &str = "97e1c1732a0dcaa874ec9d2e1c014f75f17cc2419559e036bd2e092bdfe00678";
const GROUPS: [u32; 3] = [32, 32, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c_0041, 0x98c, 0];
const INITIATOR: u32 = 0x41;
const FORMAT: u32 = 50;
const SIDE: u32 = 256;
const TEXEL: [u8; 4] = 0x2008_0200u32.to_le_bytes();
const SRT_BYTES: usize = 0x28;
const VA_LIMIT: u64 = 1 << 48;

pub struct Plan {
    destination: Range<u64>,
    descriptor: TSharp,
    edge: u32,
    layout: tile::Layout,
    unused_user_data: [u32; 4],
    code: Vec<u32>,
}

impl Plan {
    pub fn destination(&self) -> Range<u64> {
        self.destination.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|index| u32::from_le_bytes(bytes[index * 4..][..4].try_into().unwrap()))
}

fn checked_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if address == 0 || !address.is_multiple_of(alignment) || address > VA_LIMIT - bytes {
        return Err(format!(
            "invalid CS2711 storage range {address:#x}+{bytes:#x}"
        ));
    }
    Ok(address..address + bytes)
}

fn pointer([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn lower(shader: &[u8]) -> Result<Vec<u32>, String> {
    if shader.len() != SHADER_DWORDS * 4 || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA256
    {
        return Err("CS2711 shader differs from the authenticated original".into());
    }
    let original = words::<SHADER_DWORDS>(shader);
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    let bytes: Vec<_> = native
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    if (
        native.code.len(),
        native.vgprs,
        native.branches,
        native.pc_relocs,
        native.image_sample_adjustments,
    ) != (40, 6, 1, 0, 0)
        || !native.islands.is_empty()
        || format!("{:x}", Sha256::digest(bytes)) != NATIVE_SHA256
    {
        return Err("CS2711 native lowering differs from the verified program".into());
    }
    Ok(native.code)
}

/// Resolve the exact writable T# and the scalar at its SRT child +4.
/// The ordered caller must provide the original tiled preimage at execution.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("CS2711 requires the authenticated 32×32 wave64 launch".into());
    }
    let code = lower(shader)?;
    let [u0, u1, u2, u3, root_lo, root_hi, _, _] = request.user_data;
    let root = checked_range(pointer([root_lo, root_hi]), SRT_BYTES as u64, 8)?;
    let mut srt = [0; SRT_BYTES];
    read(root.start, &mut srt)?;
    let raw = words::<8>(&srt);
    if raw[1] & !0xff != 0xc320_0000 || raw[2..] != [0x003f_c03f, 0x9010_0fac, 0, 0x0070_0000, 0, 0]
    {
        return Err("CS2711 requires the original uncompressed 256² S_256B RGB10A2 T#".into());
    }
    let descriptor = TSharp(raw);
    let destination = checked_range(descriptor.base_field(), STORAGE_BYTES as u64, 256)?;
    let child = checked_range(pointer(words(&srt[0x20..])), 8, 4)?;
    let scalar = child.start + 4;
    if overlap(&root, &destination) || overlap(&root, &child) || overlap(&child, &destination) {
        return Err("CS2711 image, SRT and child backing must be disjoint".into());
    }
    let mut edge_bytes = [0; 4];
    read(scalar, &mut edge_bytes)?;
    let edge = u32::from_le_bytes(edge_bytes);
    if edge > SIDE {
        return Err("CS2711 edge exceeds the original 256×256 image".into());
    }

    let format = tile::format(FORMAT).ok_or("missing CS2711 RGB10A2 format")?;
    let surface = tile::Surface::new_2d(tile::S_256B, format, SIDE, SIDE, 1, 1);
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != STORAGE_BYTES as u64 || layout.base_align != 256 {
        return Err("CS2711 does not resolve to the original 256 KiB storage".into());
    }
    Ok(Plan {
        destination,
        descriptor,
        edge,
        layout,
        unused_user_data: [u0, u1, u2, u3],
        code,
    })
}

const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xe3;
const IMAGE_END: usize = GUARD_BYTES + STORAGE_BYTES;
const SRT_OFFSET: usize = IMAGE_END + GUARD_BYTES;
const CHILD_OFFSET: usize = SRT_OFFSET + SRT_BYTES;
const ALLOCATION_BYTES: usize = SRT_OFFSET + GUARD_BYTES;

fn dispatch(plan: &Plan, code_va: u64, local: u64) -> pm4::Stream {
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        wave32: false,
        user_data: plan
            .unused_user_data
            .into_iter()
            .chain([local as u32, (local >> 32) as u32])
            .collect(),
    }
    .emit(&mut stream);
    *stream.dw.last_mut().unwrap() = INITIATOR;
    stream.pad();
    stream
}

fn verify_output(plan: &Plan, before: &[u8], after: &[u8]) -> Result<(), String> {
    let mut expected = before.to_vec();
    for y in 0..plan.edge {
        for x in 0..plan.edge {
            let offset = plan.layout.offset(0, x, y, 0) as usize;
            expected[offset..][..TEXEL.len()].copy_from_slice(&TEXEL);
        }
    }
    if let Some(offset) = after.iter().zip(&expected).position(|(a, b)| a != b) {
        return Err(format!(
            "CS2711 image differs from its expected stores at byte {offset:#x}"
        ));
    }
    Ok(())
}

/// Run the original bounded image store on private storage and verify the entire output.
pub fn execute(device: &Device, plan: &Plan, before: &[u8]) -> Result<Vec<u8>, String> {
    if before.len() != STORAGE_BYTES {
        return Err(format!(
            "CS2711 requires exactly {STORAGE_BYTES} destination bytes"
        ));
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let code = device.alloc_shader(&plan.code)?;
    let mut resources = device.alloc(ALLOCATION_BYTES as u64, DOMAIN_GTT)?;
    let base = checked_range(resources.va, ALLOCATION_BYTES as u64, GUARD_BYTES as u64)?.start;
    let local = base + SRT_OFFSET as u64;
    let child = base + CHILD_OFFSET as u64;
    let mut descriptor = plan
        .descriptor
        .retargeted(base + GUARD_BYTES as u64, tile::S_256B)
        .0;
    descriptor[2] |= 1 << 31; // Native descriptor resource level.

    let mut tail = [GUARD; ALLOCATION_BYTES - IMAGE_END];
    for (bytes, word) in tail[GUARD_BYTES..][..32]
        .chunks_exact_mut(4)
        .zip(descriptor)
    {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let child_offset = CHILD_OFFSET - IMAGE_END;
    tail[child_offset - 8..child_offset].copy_from_slice(&child.to_le_bytes());
    tail[child_offset + 4..][..4].copy_from_slice(&plan.edge.to_le_bytes());
    let storage = resources.try_bytes()?;
    storage[..GUARD_BYTES].fill(GUARD);
    storage[GUARD_BYTES..IMAGE_END].copy_from_slice(before);
    storage[IMAGE_END..ALLOCATION_BYTES].copy_from_slice(&tail);

    let stream = dispatch(plan, code.va, local);
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let result = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &resources],
        Duration::from_secs(2),
    );
    let reset = context.query_reset_flags()?;
    let wait = result?;
    if reset != 0 || matches!(wait, Wait::TimedOut) {
        return Err(format!(
            "CS2711 native dispatch did not complete: {wait:?}, reset={reset:#x}"
        ));
    }
    let storage = resources.try_bytes()?;
    if storage[..GUARD_BYTES].iter().any(|&byte| byte != GUARD)
        || storage[IMAGE_END..ALLOCATION_BYTES] != tail
    {
        return Err("CS2711 modified private guards or immutable shader bindings".into());
    }
    let after = &storage[GUARD_BYTES..IMAGE_END];
    verify_output(plan, before, after)?;
    Ok(after.to_vec())
}
