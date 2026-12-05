//! Replay of captured BC6_UFLOAT to RGBA16F atlas tile updates.
//!
//! The GFX1010 programs load or sample a single-mip BC6 image and write a
//! 128-square rectangle. Native scratch separates the source, output
//! and scalar data from guest VAs. Only verified output texels are published
//! into the caller's in-order snapshot of the guest's tiled atlas.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
pub use crate::guest_downsample::Request;
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 40 * size_of::<u32>();
pub const SAMPLED_SHADER_BYTES: usize = 48 * size_of::<u32>();
pub const SRT_BYTES: usize = 72;
pub const CONSTANTS_BYTES: usize = 24;
pub const SAMPLED_CONSTANTS_BYTES: usize = 48;

const DIGEST: [u8; 32] = [
    0xca, 0x9b, 0x6d, 0x41, 0x6f, 0xf8, 0x04, 0x47, 0x3d, 0x0f, 0x3b, 0xc4, 0x63, 0xc1, 0x73, 0x3b,
    0x8d, 0x93, 0x62, 0x50, 0x73, 0x55, 0xbe, 0x2f, 0x88, 0xf8, 0x6e, 0x53, 0xec, 0xc7, 0x43, 0x77,
];
const SAMPLED_DIGEST: [u8; 32] = [
    0xaa, 0xc8, 0xcb, 0x91, 0x54, 0x4e, 0xea, 0xae, 0xc5, 0xed, 0xc3, 0x62, 0x64, 0x2b, 0xcc, 0xc8,
    0xde, 0x5d, 0xb2, 0x41, 0xd0, 0x8a, 0xbd, 0x05, 0x21, 0xca, 0xbe, 0x24, 0x91, 0xcd, 0x83, 0x65,
];
const TILE_SIDE: u32 = 128;
const ATLAS_SIDE: u32 = 3 * TILE_SIDE;
const PIXEL_BYTES: usize = 8;
const SOURCE_BYTES: u64 = 0x4000;
const SAMPLED_SOURCE_BYTES: u64 = 0x88000;
const ATLAS_BYTES: u64 = (ATLAS_SIDE * ATLAS_SIDE) as u64 * PIXEL_BYTES as u64;
const GROUPS: [u32; 3] = [16, 16, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const INITIATOR: u32 = 0x41;
const RSRC: [u32; 3] = [0x402c_0081, 0x0000_0b84, 0];
const SAMPLED_RSRC: [u32; 3] = [0x402c_0101, 0x0000_0984, 0];
const BC6_UFLOAT: u32 = 179;
const RGBA16F: u32 = 71;
const SRT_ALIGNMENT: u64 = 8;
const CONSTANTS_ALIGNMENT: u64 = 16;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa5;
const TIMEOUT: Duration = Duration::from_secs(2);

const DESTINATION_VIEW: [u32; 7] = [0xc470_0000, 0x005f_c05f, 0x9010_0fac, 0, 0x0070_0000, 0, 0];
const SOURCE_VIEW: [u32; 7] = [0xcb30_0000, 0x001f_c01f, 0x9050_03ac, 0, 0x0070_0000, 0, 0];
const SAMPLED_SOURCE_VIEW: [u32; 7] = [0xcb30_0000, 0x0107_c07f, 0x9050_03ac, 0, 0x0070_0000, 0, 0];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    pub source: Range<u64>,
    pub destination: Range<u64>,
    pub origin: [u32; 2],
}

struct Plan {
    views: Views,
    source: TSharp,
    destination: TSharp,
    guest_layout: tile::Layout,
    native_layout: tile::Layout,
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn range(base: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    match base.checked_add(size) {
        Some(end) if base >= 4096 && base.is_multiple_of(alignment) && end <= VA_LIMIT => {
            Ok(base..end)
        }
        _ => Err(format!("atlas copy range {base:#x}+{size:#x} is invalid")),
    }
}

fn snapshot(
    span: GuestSpan<'_>,
    expected: u64,
    size: u64,
    align: u64,
) -> Result<Range<u64>, String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected
        || span.bytes.len() as u64 != size
    {
        return Err(format!(
            "atlas copy requires a read-only {size:#x}-byte snapshot at {expected:#x}"
        ));
    }
    range(expected, size, align)
}

fn checked_view(t: TSharp, expected: [u32; 7]) -> Result<TSharp, String> {
    let mut fields: [u32; 7] = t.0[1..].try_into().unwrap();
    fields[0] &= !0xff; // The only admitted change is the 40-bit base field.
    if fields != expected {
        return Err("atlas copy image descriptor differs from the captured view".into());
    }
    Ok(t)
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Plan, String> {
    if request.groups != GROUPS || request.threads != THREADS || request.initiator != INITIATOR {
        return Err("unsupported atlas copy launch or resource registers".into());
    }
    let registers = [request.rsrc1, request.rsrc2, request.rsrc3];
    let (digest, constants_bytes, source_view, source_bytes) = match (registers, shader.len()) {
        (RSRC, SHADER_BYTES) => (DIGEST, CONSTANTS_BYTES, SOURCE_VIEW, SOURCE_BYTES),
        (SAMPLED_RSRC, SAMPLED_SHADER_BYTES) => (
            SAMPLED_DIGEST,
            SAMPLED_CONSTANTS_BYTES,
            SAMPLED_SOURCE_VIEW,
            SAMPLED_SOURCE_BYTES,
        ),
        _ => return Err("unsupported atlas copy shader size or resource registers".into()),
    };
    if Sha256::digest(shader).as_slice() != digest {
        return Err("atlas copy shader differs from the measured program".into());
    }
    let root = snapshot(
        srt,
        address(request.user_data),
        SRT_BYTES as u64,
        SRT_ALIGNMENT,
    )?;
    let scalar = snapshot(
        constants,
        address(words(&srt.bytes[0x20..0x28])),
        constants_bytes as u64,
        CONSTANTS_ALIGNMENT,
    )?;

    // The first six words are shared. The sampled variant's last four words
    // scale x/y to normalized source coordinates and select one of nine regions.
    let [width, height, depth, lod, x, y] = words(&constants.bytes[..CONSTANTS_BYTES]);
    if [width, height, depth, lod] != [TILE_SIDE, TILE_SIDE, 1, 0]
        || ![x, y]
            .into_iter()
            .all(|coord| coord <= ATLAS_SIDE - TILE_SIDE && coord.is_multiple_of(TILE_SIDE))
    {
        return Err("atlas copy scalars do not describe a measured destination tile".into());
    }
    if registers == SAMPLED_RSRC {
        let expected_x = [0x3f28_0000, 0x3f30_0000, 0x3f38_0000][(x / TILE_SIDE) as usize];
        let expected_y = [0x3f41_f07c, 0x3f45_d175, 0x3f49_b26d][(y / TILE_SIDE) as usize];
        if words::<6>(&constants.bytes[CONSTANTS_BYTES..])
            != [0, 0, 0x3980_0000, 0x38f8_3e10, expected_x, expected_y]
        {
            return Err(
                "sampled atlas copy scalars do not describe the measured source region".into(),
            );
        }
    }
    let source = checked_view(TSharp(words(&srt.bytes[0x28..])), source_view)?;
    let destination = checked_view(TSharp(words(&srt.bytes[..0x20])), DESTINATION_VIEW)?;
    let source_format = tile::format(BC6_UFLOAT).ok_or("missing BC6_UFLOAT layout")?;
    let output_format = tile::format(RGBA16F).ok_or("missing RGBA16F layout")?;
    let source_layout = tile::Layout::new(&source.surface(source_format, 1, 1)?)?;
    let guest_layout = tile::Layout::new(&destination.surface(output_format, 1, 1)?)?;
    let native_layout = tile::Layout::new(&guest_layout.surface.with_mode(tile::LINEAR))?;
    if source_layout.total_size != source_bytes
        || guest_layout.total_size != ATLAS_BYTES
        || native_layout.total_size != ATLAS_BYTES
        || native_layout.mips[0].pitch != ATLAS_SIDE
        || native_layout.mips[0].offset != 0
        || guest_layout
            .block
            .as_ref()
            .map(|block| (block.width, block.height, block.size))
            != Some((8, 4, 256))
        || guest_layout.mips[0].pitch != ATLAS_SIDE
        || guest_layout.mips[0].offset != 0
    {
        return Err("atlas copy physical layout differs from the captured views".into());
    }
    let source_range = range(
        source.base_field(),
        source_bytes,
        u64::from(source_layout.base_align),
    )?;
    let destination_range = range(
        destination.base_field(),
        ATLAS_BYTES,
        u64::from(guest_layout.base_align),
    )?;
    let ranges = [&root, &scalar, &source_range, &destination_range];
    if ranges.iter().enumerate().any(|(i, lhs)| {
        ranges[i + 1..]
            .iter()
            .any(|rhs| lhs.start < rhs.end && rhs.start < lhs.end)
    }) {
        return Err("atlas copy root, scalars, source or destination overlap".into());
    }
    Ok(Plan {
        views: Views {
            source: source_range,
            destination: destination_range,
            origin: [x, y],
        },
        source,
        destination,
        guest_layout,
        native_layout,
    })
}

/// Verifies the measured launch and returns the complete source and writeback ranges.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, constants)?.views)
}

fn native_descriptor(guest: TSharp, address: u64, mode: u32, len: u64) -> Result<[u32; 8], String> {
    range(address, len, GUARD_BYTES as u64)?;
    let mut descriptor = guest.retargeted(address, mode).0;
    descriptor[2] |= 1 << 31; // RESOURCE_LEVEL on desktop GFX10.
    descriptor[5] = 4 << 20; // Desktop PERF_MOD, no additional mip or array fields.
    Ok(descriptor)
}

fn guards_intact(bytes: &[u8]) -> bool {
    bytes.iter().all(|&value| value == GUARD)
}

fn pack_output(native: &[u8], before: &[u8], plan: &Plan) -> Result<Vec<u8>, String> {
    let size = plan.native_layout.total_size as usize;
    let (prefix, body, suffix) = (
        &native[..GUARD_BYTES],
        &native[GUARD_BYTES..GUARD_BYTES + size],
        &native[GUARD_BYTES + size..],
    );
    if !guards_intact(prefix) || !guards_intact(suffix) {
        return Err("native atlas copy modified its allocation guards".into());
    }
    let [x, y] = plan.views.origin;
    let mut guest = before.to_vec();
    for (row, colors) in (0..ATLAS_SIDE).zip(body.chunks_exact(ATLAS_SIDE as usize * PIXEL_BYTES)) {
        if !(y..y + TILE_SIDE).contains(&row) {
            if !guards_intact(colors) {
                return Err("native atlas copy wrote outside its destination rows".into());
            }
            continue;
        }
        let left = x as usize * PIXEL_BYTES;
        let right = (x + TILE_SIDE) as usize * PIXEL_BYTES;
        if !guards_intact(&colors[..left]) || !guards_intact(&colors[right..]) {
            return Err("native atlas copy wrote outside its destination columns".into());
        }
        for (column, texel) in (x..x + TILE_SIDE).zip(colors[left..right].chunks_exact(PIXEL_BYTES))
        {
            let channels: [u16; 4] = std::array::from_fn(|i| {
                u16::from_le_bytes(texel[i * 2..i * 2 + 2].try_into().unwrap())
            });
            // Unsigned BC6 yields finite nonnegative RGB. The measured source
            // alpha selector is constant one. Reject untouched sentinels too.
            if channels[3] != 0x3c00 || channels[..3].iter().any(|&half| half > 0x7bff) {
                return Err("native atlas copy did not produce a valid unsigned BC6 texel".into());
            }
            let at = plan.guest_layout.offset(0, column, row, 0) as usize;
            guest[at..at + PIXEL_BYTES].copy_from_slice(texel);
        }
    }
    Ok(guest)
}

/// Runs the captured BC6 copy on the Raphael compute ring and returns a full
/// tiled destination snapshot with only the checked rectangle replaced.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
    source: GuestSpan<'_>,
    destination_before: GuestSpan<'_>,
) -> Result<Vec<u8>, String> {
    let plan = plan(request, shader, srt, constants)?;
    let source_bytes = plan.views.source.end - plan.views.source.start;
    snapshot(
        source,
        plan.views.source.start,
        source_bytes,
        GUARD_BYTES as u64,
    )?;
    snapshot(
        destination_before,
        plan.views.destination.start,
        ATLAS_BYTES,
        u64::from(plan.guest_layout.base_align),
    )?;
    let code_words: Vec<u32> = shader
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&code_words)?;
    rdna2::verify(&code_words, &lowered)?;
    let expected_lowering = if request.rsrc1 == SAMPLED_RSRC[0] {
        (9, 2)
    } else {
        (6, 0)
    };
    if (lowered.vgprs, lowered.mads) != expected_lowering || lowered.image_sample_adjustments != 0 {
        return Err("atlas copy shader lowering differs from the verified program".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut native_source = device.alloc(source_bytes, DOMAIN_GTT)?;
    native_source.try_bytes()?[..source.bytes.len()].copy_from_slice(source.bytes);
    let mut output = device.alloc(ATLAS_BYTES + 2 * GUARD_BYTES as u64, DOMAIN_GTT)?;
    range(output.va, output.size, GUARD_BYTES as u64)?;
    output.try_bytes()?.fill(GUARD);
    let mut scalars = device.alloc(constants.bytes.len() as u64, DOMAIN_GTT)?;
    range(
        scalars.va,
        constants.bytes.len() as u64,
        CONSTANTS_ALIGNMENT,
    )?;
    scalars.try_bytes()?[..constants.bytes.len()].copy_from_slice(constants.bytes);
    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    range(root.va, SRT_BYTES as u64, SRT_ALIGNMENT)?;
    let table = root.try_dwords()?;
    table[..8].copy_from_slice(&native_descriptor(
        plan.destination,
        output.va + GUARD_BYTES as u64,
        tile::LINEAR,
        ATLAS_BYTES,
    )?);
    table[8..10].copy_from_slice(&[scalars.va as u32, (scalars.va >> 32) as u32]);
    table[10..18].copy_from_slice(&native_descriptor(
        plan.source,
        native_source.va,
        tile::S_4KB,
        source_bytes,
    )?);

    let mut code = device.alloc((lowered.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &scalars, &native_source, &output],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native atlas copy did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    if native_source.try_bytes()?[..source.bytes.len()] != *source.bytes {
        return Err("native atlas copy modified its BC6 source".into());
    }
    pack_output(output.try_bytes()?, destination_before.bytes, &plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(origin: [u32; 2]) -> Plan {
        let format = tile::format(RGBA16F).unwrap();
        let target = tile::Surface::new_2d(tile::S_256B, format, ATLAS_SIDE, ATLAS_SIDE, 1, 1);
        Plan {
            views: Views {
                source: 0x4000..0x8000,
                destination: 0x10_0000..0x10_0000 + ATLAS_BYTES,
                origin,
            },
            source: TSharp([0; 8]),
            destination: TSharp([0; 8]),
            guest_layout: tile::Layout::new(&target).unwrap(),
            native_layout: tile::Layout::new(&target.with_mode(tile::LINEAR)).unwrap(),
        }
    }

    fn color_tile(native: &mut [u8], plan: &Plan) {
        let [x, y] = plan.views.origin;
        for v in y..y + TILE_SIDE {
            for u in x..x + TILE_SIDE {
                let at = GUARD_BYTES + plan.native_layout.offset(0, u, v, 0) as usize;
                native[at..at + PIXEL_BYTES]
                    .copy_from_slice(&[u as u8, 0x20, v as u8, 0x30, 0, 0, 0, 0x3c]);
            }
        }
    }

    #[test]
    fn packs_all_nine_tiles_without_touching_other_guest_texels() {
        let mut before = vec![0x7f; ATLAS_BYTES as usize];
        for x in [0, TILE_SIDE, 2 * TILE_SIDE] {
            for y in [0, TILE_SIDE, 2 * TILE_SIDE] {
                let plan = fixture([x, y]);
                let mut native = vec![GUARD; ATLAS_BYTES as usize + 2 * GUARD_BYTES];
                color_tile(&mut native, &plan);
                let output = pack_output(&native, &before, &plan).unwrap();
                for v in 0..ATLAS_SIDE {
                    for u in 0..ATLAS_SIDE {
                        let at = plan.guest_layout.offset(0, u, v, 0) as usize;
                        let actual = &output[at..at + PIXEL_BYTES];
                        if (x..x + TILE_SIDE).contains(&u) && (y..y + TILE_SIDE).contains(&v) {
                            assert_eq!(actual, [u as u8, 0x20, v as u8, 0x30, 0, 0, 0, 0x3c]);
                        } else {
                            assert_eq!(actual, &before[at..at + PIXEL_BYTES]);
                        }
                    }
                }
                before = output;
            }
        }
    }

    #[test]
    fn rejects_guard_writes_outside_the_rectangle_and_missing_texels() {
        let plan = fixture([TILE_SIDE, TILE_SIDE]);
        let before = vec![0x7f; ATLAS_BYTES as usize];
        let mut native = vec![GUARD; ATLAS_BYTES as usize + 2 * GUARD_BYTES];
        color_tile(&mut native, &plan);
        for at in [
            0,
            GUARD_BYTES,
            GUARD_BYTES + plan.native_layout.offset(0, 0, TILE_SIDE, 0) as usize,
            GUARD_BYTES + plan.native_layout.offset(0, TILE_SIDE, TILE_SIDE, 0) as usize + 7,
            native.len() - 1,
        ] {
            native[at] ^= 1;
            assert!(pack_output(&native, &before, &plan).is_err());
            native[at] ^= 1;
        }
    }
}
