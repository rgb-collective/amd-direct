//! Native replay of the measured S8-guided in-place RGBA8 filter. An unselected
//! lane can load a neighbor before checking stencil, but only selected neighbors
//! contribute to its output. Selected lanes never store, and the color loads and
//! stores still use the same native image.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_stencil::StencilLayout;
use crate::guest_texture::TSharp;
use crate::{gfx, guest_buffer_dispatch, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const GROUPS: [u32; 3] = [256, 256, 1];
pub const MIP1_GROUPS: [u32; 3] = [128, 128, 1];
pub const MIP3_GROUPS: [u32; 3] = [32, 32, 1];
pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC1: u32 = 0x402c_00c3;
pub const RSRC2: u32 = 0x988;
pub const RSRC3: u32 = 0;
pub const SHADER_BYTES: usize = 1440 * size_of::<u32>();
pub const SRT_BYTES: usize = 72;

const DIGEST: [u8; 32] = [
    0x5e, 0x37, 0x90, 0x84, 0xb3, 0xf5, 0xd6, 0xad, 0x64, 0x62, 0x9a, 0x7e, 0xcb, 0x3d, 0x82, 0xc4,
    0x39, 0xcf, 0xea, 0xe2, 0x12, 0x0b, 0x16, 0xce, 0xc8, 0x52, 0x29, 0xc8, 0x44, 0x2f, 0x3c, 0x75,
];
const SIDE: u32 = 2048;
const COLOR_CHAIN_BYTES: u64 = 0x156_0000;
const DCC_CHAIN_BYTES: u64 = 0x1_8000;
const WIDTH_OFFSET: usize = 0x10;
const BIT_OFFSET: usize = 0x74;
const VA_LIMIT: u64 = 1 << 48;
const STENCIL_FORMAT: u32 = 5;
const COLOR_FORMAT: u32 = 56;
const GUARD_BYTES: usize = 64 * 1024;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// The program dereferences the SRT address in slots 2 and 3.
    pub user_data: [u32; 4],
}

#[derive(Debug, PartialEq, Eq)]
pub struct ColorView {
    pub allocation: Range<u64>,
    pub mip: Range<u64>,
    pub metadata: Range<u64>,
    pub mip_metadata: Range<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    pub stencil: Range<u64>,
    pub color: ColorView,
    pub side: u32,
    pub level: u32,
    selected_mask: u8,
}

pub struct Inputs<'a> {
    pub srt: GuestSpan<'a>,
    pub width: GuestSpan<'a>,
    pub bit: GuestSpan<'a>,
    /// Full ordered PS5 DX-tiled S8 plane at `Views::stencil.start`.
    pub stencil_tiled: GuestSpan<'a>,
    /// Resolved, tightly packed RGBA8 storage bytes at `ColorView::mip.start`.
    pub rgba8_before: GuestSpan<'a>,
}

pub struct Output {
    pub color: ColorView,
    pub rgba8: Vec<u8>,
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    match address.checked_add(bytes).filter(|&end| end <= VA_LIMIT) {
        Some(end) if address != 0 && address.is_multiple_of(alignment) => Ok(address..end),
        _ => Err(format!(
            "stencil filter range {address:#x}+{bytes:#x} is invalid"
        )),
    }
}

fn check_span(
    span: GuestSpan<'_>,
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<Range<u64>, String> {
    if span.access != Access::ReadOnly || span.guest_va != address || span.bytes.len() != bytes {
        return Err(format!(
            "stencil filter needs {bytes} read-only bytes at {address:#x}"
        ));
    }
    range(address, bytes as u64, alignment)
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn plan(
    request: &Request,
    srt: GuestSpan<'_>,
    width: GuestSpan<'_>,
    bit: GuestSpan<'_>,
) -> Result<Views, String> {
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [RSRC1, RSRC2, RSRC3]
    {
        return Err("stencil filter requires the measured 8×8 wave64 launch".into());
    }
    let (side, mip, mip_offset, meta_mip_offset, meta_mip_bytes) = match request.groups {
        GROUPS => (SIDE, 0u32, 0x56_0000, 0x8000, 0x1_0000),
        MIP1_GROUPS => (1024, 1, 0x16_0000, 0x4000, 0x4000),
        MIP3_GROUPS => (256, 3, 0x2_0000, 0x2000, 0x1000),
        _ => {
            return Err(
                "stencil filter requires a measured mip-zero, mip-one or mip-three launch".into(),
            );
        }
    };
    let root_address = u64::from(request.user_data[2]) | u64::from(request.user_data[3]) << 32;
    let root = check_span(srt, root_address, SRT_BYTES, 8)?;
    let constants = u64::from(dword(srt.bytes, 0x40)) | u64::from(dword(srt.bytes, 0x44)) << 32;
    range(constants, (BIT_OFFSET + 4) as u64, 8)?;
    let width_range = check_span(width, constants + WIDTH_OFFSET as u64, 4, 4)?;
    let bit_range = check_span(bit, constants + BIT_OFFSET as u64, 4, 4)?;
    let bit_index = dword(bit.bytes, 0);
    // The checked shader uses 1 << bit_index solely to test the center and
    // neighboring stencil values. Coordinates and descriptors are independent.
    if dword(width.bytes, 0) != side || bit_index > 1 {
        return Err(
            "stencil filter scalar extent or stencil bit differs from the measured profile".into(),
        );
    }
    let stencil = TSharp(std::array::from_fn(|i| dword(srt.bytes, i * 4)));
    let color = TSharp(std::array::from_fn(|i| dword(srt.bytes, 0x20 + i * 4)));
    let last = side - 1;
    let width_height = last >> 2 | last << 14;
    if stencil.0[1] & !0xff != 0xc050_0000
        || stencil.0[2..] != [width_height, 0x9180_0204, 0, 0x0070_0000, 0, 0]
        || color.0[1] & !0xff != 0xc380_0000
        || color.0[2..6]
            != [
                0x01ff_c1ff,
                0x91b0_0fac | (mip << 12) | (mip << 16),
                0,
                0x0070_00b0,
            ]
        || color.0[6] & 0xff_ffff != 0x007b_0000
        || color.0[7] == 0
    {
        return Err("stencil filter requires the measured S8 and RGBA8_UNORM views".into());
    }
    let stencil_bytes = u64::from(side) * u64::from(side);
    let stencil_range = range(stencil.base_field(), stencil_bytes, GUARD_BYTES as u64)?;
    let allocation = range(color.base_field(), COLOR_CHAIN_BYTES, GUARD_BYTES as u64)?;
    let metadata = range(
        u64::from(color.0[7]) << 16 | u64::from(color.0[6] >> 24) << 8,
        DCC_CHAIN_BYTES,
        4096,
    )?;
    let format = tile::format(COLOR_FORMAT).ok_or("missing stencil filter color format")?;
    let layout = tile::Layout::new(&color.surface(format, 12, 1)?)?;
    let level = &layout.mips[mip as usize];
    if layout.total_size != COLOR_CHAIN_BYTES
        || level.in_tail
        || level.offset != mip_offset
        || level.size != stencil_bytes * 4
    {
        return Err("stencil filter color mip layout differs from the measured allocation".into());
    }
    let ranges = [
        &root,
        &width_range,
        &bit_range,
        &stencil_range,
        &allocation,
        &metadata,
    ];
    for (i, first) in ranges.iter().enumerate() {
        if ranges[i + 1..]
            .iter()
            .any(|second| first.start < second.end && second.start < first.end)
        {
            return Err("stencil filter resources unexpectedly overlap".into());
        }
    }
    let mip_start = allocation.start + level.offset;
    let meta_start = metadata.start + meta_mip_offset;
    Ok(Views {
        stencil: stencil_range,
        color: ColorView {
            allocation,
            mip: mip_start..mip_start + level.size,
            metadata,
            mip_metadata: meta_start..meta_start + meta_mip_bytes,
        },
        side,
        level: mip,
        selected_mask: 1 << bit_index,
    })
}

/// Checks the verified shader and actual live SRT and scalar windows without GPU activity.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    width: GuestSpan<'_>,
    bit: GuestSpan<'_>,
) -> Result<Views, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != DIGEST {
        return Err("stencil filter shader differs from the measured capture".into());
    }
    plan(request, srt, width, bit)
}

struct NativePlane<'d> {
    buffer: Buffer<'d>,
    descriptor: [u32; 8],
    surface: tile::Surface,
    bytes: usize,
}

impl<'d> NativePlane<'d> {
    fn upload(
        device: &'d Device,
        format: u32,
        selectors: u32,
        side: u32,
        rows: &[u8],
    ) -> Result<Self, String> {
        let element = tile::format(format).ok_or("missing stencil filter native format")?;
        let surface = tile::Surface::new_2d(tile::S_64KB, element, side, side, 1, 1);
        let bytes = rows.len();
        if tile::Layout::new(&surface)?.total_size != bytes as u64 {
            return Err(
                "stencil filter native storage does not match the supplied full plane".into(),
            );
        }
        let allocation = bytes + 2 * GUARD_BYTES;
        let mut buffer = device.alloc(allocation as u64, DOMAIN_GTT)?;
        range(buffer.va, allocation as u64, GUARD_BYTES as u64)?;
        let base = buffer.va + GUARD_BYTES as u64;
        let last = side - 1;
        let descriptor = [
            (base >> 8) as u32,
            (base >> 40) as u32 | format << 20 | (last & 3) << 30,
            1 << 31 | last << 14 | last >> 2,
            9 << 28 | tile::S_64KB << 20 | selectors,
            0,
            4 << 20,
            0,
            0,
        ];
        let storage = buffer.try_bytes()?;
        storage.fill(GUARD);
        tile::tile_into(
            &surface,
            &[tile::Level {
                width: side,
                height: side,
                cols: side,
                rows: side,
                slices: 1,
                bytes: surface.bytes,
                data: rows.to_vec(),
            }],
            &mut storage[GUARD_BYTES..GUARD_BYTES + bytes],
        )?;
        Ok(Self {
            buffer,
            descriptor,
            surface,
            bytes,
        })
    }

    fn readback(&mut self) -> Result<Vec<u8>, String> {
        let bytes = self.buffer.try_bytes()?;
        let stop = GUARD_BYTES + self.bytes;
        if bytes[..GUARD_BYTES]
            .iter()
            .chain(&bytes[stop..])
            .any(|&byte| byte != GUARD)
        {
            return Err("stencil filter modified a native plane guard".into());
        }
        Ok(tile::detile(&self.surface, &bytes[GUARD_BYTES..stop])?
            .remove(0)
            .data)
    }
}

fn expected_pixel(
    stencil: &[u8],
    before: &[u8],
    side: usize,
    selected_mask: u8,
    x: usize,
    y: usize,
) -> Option<[u8; 4]> {
    if stencil[y * side + x] & selected_mask != 0 {
        return None;
    }
    const DIRECTIONS: [(isize, isize); 8] = [
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
        (-1, 0),
        (-1, 1),
    ];
    for radius in 1..=7 {
        let mut sum = [0u32; 4];
        let mut count = 0u32;
        for (dx, dy) in DIRECTIONS {
            let sx = x as isize + dx * radius;
            let sy = y as isize + dy * radius;
            if sx <= 0 || sy <= 0 || sx >= side as isize || sy >= side as isize {
                continue;
            }
            let neighbor = sy as usize * side + sx as usize;
            if stencil[neighbor] & selected_mask == 0 {
                continue;
            }
            for (channel, value) in sum.iter_mut().zip(&before[neighbor * 4..neighbor * 4 + 4]) {
                *channel += u32::from(*value);
            }
            count += 1;
        }
        if count != 0 {
            return Some(sum.map(|value| ((value + count / 2) / count) as u8));
        }
    }
    None
}

fn verify_color(
    stencil: &[u8],
    before: &[u8],
    output: &[u8],
    side: usize,
    selected_mask: u8,
) -> Result<(), String> {
    for (index, (old, actual)) in before
        .chunks_exact(4)
        .zip(output.chunks_exact(4))
        .enumerate()
    {
        let x = index % side;
        let y = index / side;
        let agrees = match expected_pixel(stencil, before, side, selected_mask, x, y) {
            // RCP and UNORM conversion can round by one code value at midpoint ties.
            Some(expected) => actual
                .iter()
                .zip(expected)
                .all(|(&a, e)| a.abs_diff(e) <= 1),
            None => actual == old,
        };
        if !agrees {
            return Err(format!("stencil filter readback disagrees at ({x},{y})"));
        }
    }
    Ok(())
}

/// Executes with one initialized native color BO used for both reads and writes.
/// The caller is responsible for ordered source snapshots and guest publication.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    inputs: &Inputs<'_>,
) -> Result<Output, String> {
    let views = validate(request, shader, inputs.srt, inputs.width, inputs.bit)?;
    let side = views.side;
    check_span(
        inputs.stencil_tiled,
        views.stencil.start,
        (views.stencil.end - views.stencil.start) as usize,
        GUARD_BYTES as u64,
    )?;
    check_span(
        inputs.rgba8_before,
        views.color.mip.start,
        (views.color.mip.end - views.color.mip.start) as usize,
        GUARD_BYTES as u64,
    )?;
    let lowered = guest_buffer_dispatch::lower_exact(shader, 15)?;
    let stencil_rows = StencilLayout::new(side, side)?.read_guest(inputs.stencil_tiled.bytes)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut stencil = NativePlane::upload(device, STENCIL_FORMAT, 0x204, side, &stencil_rows)?;
    let mut color =
        NativePlane::upload(device, COLOR_FORMAT, 0xfac, side, inputs.rgba8_before.bytes)?;

    let mut constants = device.alloc(4096, DOMAIN_GTT)?;
    range(constants.va, (BIT_OFFSET + 4) as u64, 8)?;
    let data = constants.try_bytes()?;
    data[WIDTH_OFFSET..WIDTH_OFFSET + 4].copy_from_slice(inputs.width.bytes);
    data[BIT_OFFSET..BIT_OFFSET + 4].copy_from_slice(inputs.bit.bytes);
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, SRT_BYTES as u64, 8)?;
    let root_words = root.try_dwords()?;
    root_words[..8].copy_from_slice(&stencil.descriptor);
    root_words[8..16].copy_from_slice(&color.descriptor);
    root_words[16..18].copy_from_slice(&[constants.va as u32, (constants.va >> 32) as u32]);

    let mut code = device.alloc(8192, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: THREADS,
        groups: request.groups,
        // The original s[0:1] is overwritten with the lane mask before its first use.
        user_data: vec![0, 0, root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * size_of::<u32>()) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[
            &ib,
            &code,
            &constants,
            &root,
            &stencil.buffer,
            &color.buffer,
        ],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "stencil filter did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    if stencil.readback()? != stencil_rows {
        return Err("stencil filter modified its S8 input".into());
    }
    let rgba8 = color.readback()?;
    verify_color(
        &stencil_rows,
        inputs.rgba8_before.bytes,
        &rgba8,
        side as usize,
        views.selected_mask,
    )?;
    Ok(Output {
        color: views.color,
        rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: u64 = 0x10_4bf3_f518;
    const CONSTANTS: u64 = 0x10_4bf3_f5e0;

    fn request() -> Request {
        Request {
            groups: GROUPS,
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: RSRC1,
            rsrc2: RSRC2,
            rsrc3: RSRC3,
            user_data: [0x0d9f_b810, 0x10, ROOT as u32, (ROOT >> 32) as u32],
        }
    }

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    fn srt() -> Vec<u8> {
        [
            0xfbca_5b00u32,
            0xc050_0000,
            0x01ff_c1ff,
            0x9180_0204,
            0,
            0x0070_0000,
            0,
            0,
            0xfbd6_b700,
            0xc380_0000,
            0x01ff_c1ff,
            0x91b0_0fac,
            0,
            0x0070_00b0,
            0x007b_0000,
            0x00fb_d80d,
            CONSTANTS as u32,
            (CONSTANTS >> 32) as u32,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    fn views(shader_table: &[u8], bit: u32) -> Result<Views, String> {
        plan(
            &request(),
            span(ROOT, shader_table),
            span(CONSTANTS + WIDTH_OFFSET as u64, &SIDE.to_le_bytes()),
            span(CONSTANTS + BIT_OFFSET as u64, &bit.to_le_bytes()),
        )
    }

    #[test]
    fn validates_exact_ranges_and_rejects_compression_or_alias_changes() {
        assert_eq!(RSRC2, pm4::rsrc2(4, [true, true, false], 1));
        let mut root = srt();
        let valid = views(&root, 1).unwrap();
        assert_eq!(valid.stencil, 0xfb_ca5b_0000..0xfb_ca9b_0000);
        assert_eq!(valid.color.mip, 0xfb_d70d_0000..0xfb_d80d_0000);
        assert_eq!(valid.color.mip_metadata, 0xfb_d80d_8000..0xfb_d80e_8000);
        assert_eq!(valid.selected_mask, 2);
        assert_eq!(
            views(&root, 0).unwrap(),
            Views {
                selected_mask: 1,
                ..valid
            }
        );
        assert!(views(&root, 2).is_err());
        root[0x3a] ^= 0x20;
        assert!(views(&root, 1).is_err());
        root = srt();
        root.copy_within(0..4, 0x20); // Valid independent descriptors with overlapping backing.
        assert!(views(&root, 1).is_err());
    }

    #[test]
    fn validates_the_measured_mip_three_profile() {
        let mut srt = srt();
        srt[0..4].copy_from_slice(&0xfbc8_3c00u32.to_le_bytes());
        srt[8..12].copy_from_slice(&0x003f_c03fu32.to_le_bytes());
        srt[0x2c..0x30].copy_from_slice(&0x91b3_3facu32.to_le_bytes());
        let extent = 256u32.to_le_bytes();
        let one = 1u32.to_le_bytes();
        let width = span(CONSTANTS + WIDTH_OFFSET as u64, &extent);
        let bit = span(CONSTANTS + BIT_OFFSET as u64, &one);
        let request = Request {
            groups: MIP3_GROUPS,
            ..request()
        };
        let views = plan(&request, span(ROOT, &srt), width, bit).unwrap();
        assert_eq!([views.side, views.level], [256, 3]);
        assert_eq!(views.selected_mask, 2);
        assert_eq!(views.stencil, 0xfb_c83c_0000..0xfb_c83d_0000);
        assert_eq!(views.color.mip, 0xfb_d6b9_0000..0xfb_d6bd_0000);
        assert_eq!(views.color.mip_metadata, 0xfb_d80d_2000..0xfb_d80d_3000);
        let zero = 0u32.to_le_bytes();
        let two = 2u32.to_le_bytes();
        let bit_zero = span(CONSTANTS + BIT_OFFSET as u64, &zero);
        let bit_two = span(CONSTANTS + BIT_OFFSET as u64, &two);
        let zero_views = plan(&request, span(ROOT, &srt), width, bit_zero).unwrap();
        assert_eq!(
            zero_views,
            Views {
                selected_mask: 1,
                ..views
            }
        );
        assert!(plan(&request, span(ROOT, &srt), width, bit_two).is_err());
        srt[0x2c..0x30].copy_from_slice(&0x91b0_0facu32.to_le_bytes());
        assert!(plan(&request, span(ROOT, &srt), width, bit).is_err());
    }

    #[test]
    fn validates_the_captured_mip_one_stencil_and_color_layouts() {
        let mut srt = srt();
        for (offset, value) in [
            (0, 0xfbc2_4400u32),
            (8, 0x00ff_c0ff),
            (0x20, 0xfbd0_3600),
            (0x2c, 0x91b1_1fac),
            (0x3c, 0x00fb_d18c),
        ] {
            srt[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let extent = 1024u32.to_le_bytes();
        let width = span(CONSTANTS + WIDTH_OFFSET as u64, &extent);
        let bit = span(CONSTANTS + BIT_OFFSET as u64, &[0; 4]);
        let request = Request {
            groups: MIP1_GROUPS,
            ..request()
        };
        let views = plan(&request, span(ROOT, &srt), width, bit).unwrap();
        assert_eq!([views.side, views.level], [1024, 1]);
        assert_eq!(views.selected_mask, 1);
        assert_eq!(views.stencil, 0xfb_c244_0000..0xfb_c254_0000);
        assert_eq!(views.color.mip, 0xfb_d04c_0000..0xfb_d08c_0000);
        assert_eq!(views.color.mip_metadata, 0xfb_d18c_4000..0xfb_d18c_8000);
        assert!(
            plan(
                &request,
                span(ROOT, &srt),
                width,
                span(bit.guest_va, &2u32.to_le_bytes())
            )
            .is_err()
        );
        assert!(
            plan(
                &Request {
                    groups: MIP3_GROUPS,
                    ..request
                },
                span(ROOT, &srt),
                width,
                bit
            )
            .is_err()
        );
    }

    #[test]
    fn reference_uses_only_the_first_nonempty_ring_and_keeps_inputs_immutable() {
        const WIDTH: usize = 20;
        let mut stencil = vec![0; WIDTH * WIDTH];
        let mut color = vec![0; WIDTH * WIDTH * 4];
        for (x, y, rgba) in [
            (10, 11, [16, 0, 2, 0]),
            (9, 9, [32, 0, 0, 4]),
            (12, 10, [255; 4]),
            (0, 2, [255; 4]),
        ] {
            let index = (y * WIDTH) + x;
            stencil[index] = 2;
            color[index * 4..index * 4 + 4].copy_from_slice(&rgba);
        }
        stencil[10 * WIDTH + 11] = 1;
        let other_bit = (10 * WIDTH + 11) * 4;
        color[other_bit..other_bit + 4].copy_from_slice(&[90, 20, 18, 41]);
        assert_eq!(
            expected_pixel(&stencil, &color, WIDTH, 2, 10, 10),
            Some([24, 0, 1, 2])
        );
        assert_eq!(
            expected_pixel(&stencil, &color, WIDTH, 1, 10, 10),
            Some([90, 20, 18, 41])
        );
        assert_eq!(expected_pixel(&stencil, &color, WIDTH, 2, 12, 10), None);
        assert_eq!(expected_pixel(&stencil, &color, WIDTH, 2, 1, 2), None);
        assert_eq!(expected_pixel(&stencil, &color, WIDTH, 2, 19, 19), None);
    }

    #[test]
    #[ignore = "requires the existing private 518ff28dca96ef44 capture"]
    fn validates_real_resources_and_lowers_exact_instructions() {
        use std::path::PathBuf;
        let root = PathBuf::from(std::env::var_os("AMD_DIRECT_STENCIL_FILTER_CAPTURE").unwrap());
        let read = |file| std::fs::read(root.join(file)).unwrap();
        let mut shader = read("CS_518ff28dca96ef44.bin");
        let srt = read("cs-srt.bin");
        let width = read("cs-constant-0010-0014.bin");
        let bit = read("cs-constant-0074-0078.bin");
        let manifest = std::fs::read_to_string(root.join("manifest.txt")).unwrap();
        let srt_address = manifest
            .lines()
            .find_map(|line| line.strip_prefix("cs-srt.bin VA 0x"))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        let srt_address = u64::from_str_radix(srt_address, 16).unwrap();
        let constants = u64::from_le_bytes(srt[0x40..0x48].try_into().unwrap());
        let groups = u32::from_le_bytes(width.as_slice().try_into().unwrap()) / 8;
        let request = Request {
            groups: [groups, groups, 1],
            user_data: [0, 0, srt_address as u32, (srt_address >> 32) as u32],
            ..request()
        };
        let srt = span(srt_address, &srt);
        let width = span(constants + WIDTH_OFFSET as u64, &width);
        let bit = span(constants + BIT_OFFSET as u64, &bit);
        let original = validate(&request, &shader, srt, width, bit).unwrap();
        if groups == GROUPS[0] {
            // Reuse the real mip-zero descriptor/launch, substituting only
            // the stencil bit in this CPU check.
            let zero = span(bit.guest_va, &[0; 4]);
            assert_eq!(
                validate(&request, &shader, srt, width, zero).unwrap(),
                Views {
                    selected_mask: 1,
                    ..original
                }
            );
        }
        let lowered = guest_buffer_dispatch::lower_exact(&shader, 15).unwrap();
        assert_eq!(lowered.branches, 64);
        shader[0] ^= 1;
        assert!(validate(&request, &shader, srt, width, bit).is_err());
    }
}
