//! Fenced replay of the captured 22×22 grid of BC1 atlas stamps.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_image_copy::{
    INITIATOR, RSRC1, RSRC2, RSRC3, SRT_BYTES, THREADS, validate_shader,
};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::{gfx, guest_buffer_dispatch, pm4, tile};
use std::{ops::Range, time::Duration};

pub use crate::guest_image_copy::Request;

const GRID: u32 = 22;
const STAMP: u32 = 66;
const SOURCE_SIDE: u32 = 330;
const DESTINATION_SIDE: u32 = GRID * STAMP;
pub const COPY_COUNT: usize = (GRID * GRID) as usize;
const SOURCE_BYTES: usize = 892_416;
const DESTINATION_BYTES: usize = 17_145_856;
const ELEMENT_BYTES: usize = 8;
const GUARD_BYTES: usize = 64 * 1024;
const GUARD: u8 = 0xd5;
const TIMEOUT: Duration = Duration::from_secs(3);
const VA_LIMIT: u64 = 1 << 48;
const PARTIAL_TG_EN: u32 = 1 << 1;
const NATIVE_INITIATOR: u32 =
    pm4::INIT_COMPUTE_SHADER_EN | pm4::INIT_FORCE_START_AT_000 | pm4::INIT_ORDER_MODE;
const NATIVE_THREADS: [u32; 3] = [(2 << 16) | 8, (2 << 16) | 8, (1 << 16) | 1];
const NATIVE_GROUPS: [u32; 3] = [9, 9, 1];
const SOURCE_TSHARP: [u32; 7] = [0x43e0_0000, 0x0052_4052, 0x9010_022c, 0, 0x0070_0000, 0, 0];
const DESTINATION_TSHARP: [u32; 7] = [0xc3e0_0000, 0x016a_c16a, 0x9050_022c, 0, 0x0070_0000, 0, 0];

#[derive(Clone, Copy)]
pub struct Copy<'a> {
    pub request: Request,
    pub srt: GuestSpan<'a>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub source: Range<u64>,
    pub destination: Range<u64>,
}

struct Plan {
    views: Views,
    roots: [TSharp; 2],
    source: tile::Layout,
    destination: tile::Layout,
    origins: [[u32; 2]; COPY_COUNT],
}

fn checked_range(address: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(size)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("BC1 atlas range exceeds the GPU address space")?;
    if address == 0 || size == 0 || !address.is_multiple_of(alignment) {
        return Err("BC1 atlas range has an invalid address, size, or alignment".into());
    }
    Ok(address..end)
}

fn exact_span(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err("BC1 atlas needs exact ordered read-only backing".into());
    }
    Ok(())
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn texture(
    bytes: &[u8],
    words: [u32; 7],
    side: u32,
    storage: usize,
) -> Result<(TSharp, tile::Layout, Range<u64>), String> {
    let raw = TSharp(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    }));
    let mut controls: [u32; 7] = raw.0[1..].try_into().unwrap();
    controls[0] &= !0xff;
    if controls != words {
        return Err("BC1 atlas T# differs from the measured metadata-free image".into());
    }
    let format = tile::format(62).ok_or("BC1 atlas R32G32_UINT format is unavailable")?;
    let layout = tile::Layout::new(&raw.surface(format, 1, 1)?)?;
    let mip = &layout.mips[0];
    if [mip.width, mip.height, mip.depth] != [side, side, 1]
        || mip.in_tail
        || layout.total_size != storage as u64
        || !tile::same_on_every_gfx10(layout.surface.mode)
    {
        return Err("BC1 atlas physical layout differs from the measured footprint".into());
    }
    let range = checked_range(
        raw.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    Ok((raw, layout, range))
}

fn plan(copies: &[Copy<'_>]) -> Result<Plan, String> {
    if copies.len() != COPY_COUNT || copies[0].srt.bytes.len() != SRT_BYTES {
        return Err("BC1 atlas requires the full 484-copy grid and first SRT".into());
    }
    let original_srt = copies[0].srt.bytes;
    let (dst, destination, destination_range) = texture(
        &original_srt[..32],
        DESTINATION_TSHARP,
        DESTINATION_SIDE,
        DESTINATION_BYTES,
    )?;
    let (src, source, source_range) = texture(
        &original_srt[32..],
        SOURCE_TSHARP,
        SOURCE_SIDE,
        SOURCE_BYTES,
    )?;
    if overlap(&source_range, &destination_range) {
        return Err("BC1 atlas source and destination allocations overlap".into());
    }
    let mut seen = [false; COPY_COUNT];
    let mut origins = [[0; 2]; COPY_COUNT];
    for (entry, origin) in copies.iter().zip(&mut origins) {
        let request = entry.request;
        let [lo, hi, x, y, sx, sy, dst_mip, src_mip] = request.user_data;
        if request.dimensions != [STAMP, STAMP, 1]
            || request.threads != THREADS
            || request.initiator != INITIATOR
            || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
            || [sx, sy, dst_mip, src_mip] != [0; 4]
            || !x.is_multiple_of(STAMP)
            || !y.is_multiple_of(STAMP)
            || x >= DESTINATION_SIDE
            || y >= DESTINATION_SIDE
        {
            return Err("BC1 atlas dispatch differs from a measured atlas grid tile".into());
        }
        let srt_address = u64::from(lo) | u64::from(hi) << 32;
        let srt_range = checked_range(srt_address, SRT_BYTES as u64, 8)?;
        exact_span(entry.srt, &srt_range)?;
        if entry.srt.bytes != original_srt
            || overlap(&srt_range, &source_range)
            || overlap(&srt_range, &destination_range)
        {
            return Err("BC1 atlas copies must share exact disjoint image bindings".into());
        }
        let cell = (x / STAMP * GRID + y / STAMP) as usize;
        if std::mem::replace(&mut seen[cell], true) {
            return Err("BC1 atlas dispatch covers a duplicate grid tile".into());
        }
        *origin = [x, y];
    }
    // There are exactly as many distinct in-bounds origins as cells in the grid.
    Ok(Plan {
        views: Views {
            source: source_range,
            destination: destination_range,
        },
        roots: [dst, src],
        source,
        destination,
        origins,
    })
}

/// Authenticate every original dispatch before accepting a grouped atlas copy. The caller
/// verifies effective compute start is zero and that the copies are contiguous with no
/// intervening effects. `source` must be the completed ordered encoder generation.
pub fn validate(shader: &[u8], copies: &[Copy<'_>]) -> Result<Views, String> {
    validate_shader(shader)?;
    Ok(plan(copies)?.views)
}

fn native_descriptor(raw: TSharp, address: u64) -> [u32; 8] {
    let mut words = raw.retargeted(address, raw.tile_mode()).0;
    words[2] |= 1 << 31;
    words[5] = 4 << 20;
    words
}

fn element(layout: &tile::Layout, x: u32, y: u32) -> Range<usize> {
    let offset = layout.offset(0, x, y, 0) as usize;
    offset..offset + ELEMENT_BYTES
}

fn stage_expected(plan: &Plan, source: &[u8], before: &[u8], output: &mut [u8]) -> Vec<u8> {
    let mut expected = before.to_vec();
    output.copy_from_slice(before);
    for [left, top] in plan.origins {
        for y in 0..STAMP {
            for x in 0..STAMP {
                let source = &source[element(&plan.source, x, y)];
                let destination = element(&plan.destination, left + x, top + y);
                expected[destination.clone()].copy_from_slice(source);
                for (dst, src) in output[destination].iter_mut().zip(source) {
                    *dst = !src;
                }
            }
        }
    }
    expected
}

fn emit_batch(
    code: u64,
    root: u64,
    vgprs: u32,
    origins: &[[u32; 2]; COPY_COUNT],
) -> Result<pm4::Stream, String> {
    let mut stream = pm4::Stream::default();
    let [x, y] = origins[0];
    pm4::Dispatch {
        code_va: code,
        rsrc1: RSRC1 & !0x3ff | (pm4::rsrc1(vgprs, false) & 0x3f),
        rsrc2: RSRC2,
        rsrc3: RSRC3,
        threads: NATIVE_THREADS,
        groups: NATIVE_GROUPS,
        user_data: vec![root as u32, (root >> 32) as u32, x, y, 0, 0, 0, 0],
        wave32: false,
    }
    .emit(&mut stream);
    // The standard prologue ends in a DISPATCH_DIRECT. Desktop RDNA2 encodes the
    // final 2×2 lanes in NUM_THREAD_PARTIAL with the PARTIAL_TG_EN initiator bit.
    let [_, _, _, _, init] = stream
        .dw
        .last_chunk_mut::<5>()
        .ok_or("short BC1 atlas native dispatch")?;
    if *init != NATIVE_INITIATOR {
        return Err("BC1 atlas native dispatch initialization changed".into());
    }
    *init |= PARTIAL_TG_EN;
    for &[x, y] in &origins[1..] {
        stream.set_sh(pm4::COMPUTE_USER_DATA_0 + 2, &[x, y]);
        stream.dispatch_direct(9, 9, 1, NATIVE_INITIATOR | PARTIAL_TG_EN);
    }
    stream.pad();
    Ok(stream)
}

fn guarded_image(device: &Device, bytes: usize, alignment: u64) -> Result<Buffer<'_>, String> {
    let mut image = device.alloc((2 * GUARD_BYTES + bytes) as u64, DOMAIN_GTT)?;
    checked_range(image.va, image.size, alignment)?;
    image.try_bytes()?.fill(GUARD);
    Ok(image)
}

fn checked_payload<'a>(image: &'a mut Buffer<'_>, bytes: usize) -> Result<&'a [u8], String> {
    let mapped = image.try_bytes()?;
    let end = GUARD_BYTES + bytes;
    if mapped[..GUARD_BYTES]
        .iter()
        .chain(&mapped[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("BC1 atlas copy changed a private image guard".into());
    }
    Ok(&mapped[GUARD_BYTES..end])
}

/// Replay the exact captured shader once for each validated grid cell in a single fenced
/// compute batch. Return verified destination storage with all physical padding preserved.
pub fn execute(
    device: &Device,
    shader: &[u8],
    copies: &[Copy<'_>],
    source: GuestSpan<'_>,
    destination_before: GuestSpan<'_>,
) -> Result<Vec<u8>, String> {
    validate_shader(shader)?;
    let plan = plan(copies)?;
    exact_span(source, &plan.views.source)?;
    exact_span(destination_before, &plan.views.destination)?;
    let shader = guest_buffer_dispatch::lower_exact(shader, 7)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut input = guarded_image(device, SOURCE_BYTES, u64::from(plan.source.base_align))?;
    let mut output = guarded_image(
        device,
        DESTINATION_BYTES,
        u64::from(plan.destination.base_align),
    )?;
    input.try_bytes()?[GUARD_BYTES..GUARD_BYTES + SOURCE_BYTES].copy_from_slice(source.bytes);
    let expected = stage_expected(
        &plan,
        source.bytes,
        destination_before.bytes,
        &mut output.try_bytes()?[GUARD_BYTES..GUARD_BYTES + DESTINATION_BYTES],
    );
    let mut code = device.alloc((shader.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size, 256)?;
    code.try_dwords()?[..shader.code.len()].copy_from_slice(&shader.code);
    let mut srt = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    checked_range(srt.va, srt.size, 8)?;
    let root = srt.try_dwords()?;
    root[..8].copy_from_slice(&native_descriptor(
        plan.roots[0],
        output.va + GUARD_BYTES as u64,
    ));
    root[8..16].copy_from_slice(&native_descriptor(
        plan.roots[1],
        input.va + GUARD_BYTES as u64,
    ));
    let stream = emit_batch(code.va, srt.va, shader.vgprs, &plan.origins)?;
    let mut indirect = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    indirect.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let result = context.submit_on_and_wait(
        &ring,
        &indirect,
        stream.dw.len(),
        &[&indirect, &code, &srt, &input, &output],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = result?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "BC1 atlas copy did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    if checked_payload(&mut input, SOURCE_BYTES)? != source.bytes {
        return Err("BC1 atlas copy changed its source image".into());
    }
    let guest_bytes = checked_payload(&mut output, DESTINATION_BYTES)?;
    if let Some(offset) = guest_bytes
        .iter()
        .zip(&expected)
        .position(|(actual, expected)| actual != expected)
    {
        return Err(format!(
            "BC1 atlas copy differs from its checked result at byte {offset:#x}"
        ));
    }
    Ok(guest_bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST_SRT: u64 = 0x0010_4b89_fdb8;
    const TARGET: u64 = 0x0010_d793_e000;
    const SOURCE: u64 = 0x00fb_3d5b_0000;

    fn srt() -> [u8; SRT_BYTES] {
        let mut result = [0; SRT_BYTES];
        for (offset, address, constants) in
            [(0, TARGET, DESTINATION_TSHARP), (32, SOURCE, SOURCE_TSHARP)]
        {
            let mut words = [0; 8];
            words[0] = (address >> 8) as u32;
            words[1..].copy_from_slice(&constants);
            words[1] |= (address >> 40) as u32;
            for (slot, value) in result[offset..offset + 32].chunks_exact_mut(4).zip(words) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
        result
    }

    fn copies(srt: &[u8; SRT_BYTES]) -> Vec<Copy<'_>> {
        (0..GRID)
            .flat_map(|x| {
                (0..GRID).map(move |y| {
                    let address = FIRST_SRT - u64::from(x * GRID + y) * SRT_BYTES as u64;
                    Copy {
                        request: Request {
                            dimensions: [STAMP, STAMP, 1],
                            threads: THREADS,
                            initiator: INITIATOR,
                            rsrc1: RSRC1,
                            rsrc2: RSRC2,
                            rsrc3: RSRC3,
                            user_data: [
                                address as u32,
                                (address >> 32) as u32,
                                x * STAMP,
                                y * STAMP,
                                0,
                                0,
                                0,
                                0,
                            ],
                        },
                        srt: GuestSpan {
                            guest_va: address,
                            bytes: srt,
                            access: Access::ReadOnly,
                        },
                    }
                })
            })
            .collect()
    }

    #[test]
    fn checked_block_grid_requires_exact_distinct_offsets_and_native_partial_packets() {
        let descriptor = srt();
        let mut copies = copies(&descriptor);
        let atlas = plan(&copies).unwrap();
        assert_eq!(atlas.views.source, SOURCE..SOURCE + SOURCE_BYTES as u64);
        assert_eq!(
            atlas.views.destination,
            TARGET..TARGET + DESTINATION_BYTES as u64
        );
        assert_eq!(atlas.origins[0], [0, 0]);
        assert_eq!(atlas.origins[22], [66, 0]);
        assert_eq!(atlas.origins[COPY_COUNT - 1], [1386, 1386]);
        assert!(plan(&copies[..copies.len() - 1]).is_err());
        let last = copies[COPY_COUNT - 1];
        copies[COPY_COUNT - 1].request.user_data[2..4].copy_from_slice(&[0, 0]);
        assert!(plan(&copies).is_err());
        copies[COPY_COUNT - 1] = last;
        copies[COPY_COUNT - 1].request.user_data[4] = 1;
        assert!(plan(&copies).is_err());
        let pm4 = emit_batch(0x2000_0000, 0x3000_0000, 7, &atlas.origins)
            .unwrap()
            .dw;
        assert!(pm4.windows(5).any(|packet| packet
            == [
                0xc003_7600,
                pm4::COMPUTE_NUM_THREAD_X,
                0x0002_0008,
                0x0002_0008,
                0x0001_0001
            ]));
        assert_eq!(
            pm4.windows(5)
                .filter(|packet| *packet == [0xc003_1502, 9, 9, 1, 0x47])
                .count(),
            COPY_COUNT
        );
        assert_eq!(
            pm4.windows(4)
                .filter(|packet| packet[0..2] == [0xc002_7600, pm4::COMPUTE_USER_DATA_0 + 2])
                .count(),
            COPY_COUNT - 1
        );
    }

    #[test]
    fn patterned_grid_keeps_last_lane_and_original_padding() {
        let descriptor = srt();
        let atlas = plan(&copies(&descriptor)).unwrap();
        let mut source = vec![0; SOURCE_BYTES];
        for y in 0..STAMP {
            for x in 0..STAMP {
                let at = element(&atlas.source, x, y);
                source[at].copy_from_slice(&(u64::from(x) << 32 | u64::from(y)).to_le_bytes());
            }
        }
        let before = vec![0xa6; DESTINATION_BYTES];
        let mut staging = vec![0; DESTINATION_BYTES];
        let expected = stage_expected(&atlas, &source, &before, &mut staging);
        for (x, y, sx, sy) in [
            (0, 0, 0, 0),
            (64, 65, 64, 65),
            (66, 65, 0, 65),
            (1451, 1451, 65, 65),
        ] {
            let at = element(&atlas.destination, x, y);
            let wanted = (sx as u64) << 32 | (sy as u64);
            assert_eq!(&expected[at.clone()], &wanted.to_le_bytes());
            assert_eq!(&staging[at], &(!wanted).to_le_bytes());
        }
        let pad = element(&atlas.destination, 1452, 0);
        assert_eq!(&expected[pad.clone()], &[0xa6; ELEMENT_BYTES]);
        assert_eq!(&staging[pad], &[0xa6; ELEMENT_BYTES]);
    }
}
