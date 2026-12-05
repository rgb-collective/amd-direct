//! Native replay of the two measured stages of the 128² RGBA16F mip chain.

use super::*;

pub const SHADER_BYTES: usize = THREE_BYTES;
pub const SRT_BYTES: usize = 0x88;
pub const ALLOCATION_BYTES: usize = 0x30000;
const RGBA16_FLOAT: u32 = 71;
const PIXEL_BYTES: usize = 8;
const BASE_SIDE: u32 = 128;
const MIP_COUNT: u32 = 7;
const GUARD_BYTE: u8 = 0xc3;

fn checked_layout(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<(Views, tile::Layout), String> {
    if !matches!(Program::check(shader)?, Program::Three)
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0184, RSRC2, RSRC3]
        || srt.access != Access::ReadOnly
        || srt.guest_va != address(request.user_data)
        || srt.bytes.len() != SRT_BYTES
        || constants.access != Access::ReadOnly
        || constants.bytes.len() != CONSTANTS_BYTES
        || constants.guest_va != address([word(srt.bytes, 32), word(srt.bytes, 33)])
    {
        return Err(
            "RGBA16F downsample program, launch or read spans are outside its profile".into(),
        );
    }
    let source = descriptor(srt.bytes, 0);
    let level = source.base_level();
    if !matches!(level, 0 | 3) {
        return Err("RGBA16F downsample needs source mip 0 or 3".into());
    }
    let output_side = (BASE_SIDE >> level) / 2;
    let groups = output_side / THREADS[0];
    let inv = (1.0 / output_side as f32).to_bits();
    if request.groups != [groups, groups, 1]
        || [
            word(constants.bytes, 0),
            word(constants.bytes, 1),
            word(constants.bytes, 2),
            word(constants.bytes, 3),
        ] != [inv, inv, (level as f32).to_bits(), 0]
    {
        return Err(
            "RGBA16F downsample launch does not cover the three requested mip levels".into(),
        );
    }
    let allocation = range(
        source.base_field(),
        ALLOCATION_BYTES as u64,
        GUARD_BYTES as u64,
    )?;
    let root_range = range(srt.guest_va, SRT_BYTES as u64, 8)?;
    let scalar_range = range(constants.guest_va, CONSTANTS_BYTES as u64, 16)?;
    if overlaps(&root_range, &allocation)
        || overlaps(&scalar_range, &allocation)
        || overlaps(&root_range, &scalar_range)
    {
        return Err("RGBA16F downsample SRT, constants, and image storage overlap".into());
    }
    for (slot, view_level) in [level, level + 3, level + 2, level + 1]
        .into_iter()
        .enumerate()
    {
        let view = descriptor(srt.bytes, slot);
        let words = view.0;
        if view.base_field() != allocation.start
            || words[1] & !0xff != 0xc470_0000
            || words[2] != 0x001f_c01f
            || words[3] != 0x91b0_0fac | view_level << 16 | view_level << 12
            || words[4..] != [0, 0x0070_0060, 0, 0]
        {
            return Err("RGBA16F downsample needs uncompressed measured R_X views".into());
        }
    }
    let format = tile::format(RGBA16_FLOAT).ok_or("missing RGBA16_FLOAT tile format")?;
    let layout = tile::Layout::new(&source.surface(format, MIP_COUNT, 1)?)?;
    if layout.total_size != ALLOCATION_BYTES as u64 {
        return Err("RGBA16F mip allocation differs from the measured footprint".into());
    }
    let mip = |level: u32| {
        let physical = &layout.mips[level as usize];
        let begin = allocation.start + physical.offset;
        MipView {
            level,
            side: physical.width,
            data: begin..begin + physical.size,
            metadata: None,
        }
    };
    let source = mip(level);
    let outputs = (level + 1..=level + 3).map(mip).collect();
    Ok((
        Views {
            color_allocation: allocation,
            metadata_allocation: 0..0,
            source,
            outputs,
        },
        layout,
    ))
}

/// Validate the captured shader and describe the two exact stages of the raw mip chain.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(checked_layout(request, shader, srt, constants)?.0)
}

struct HalfImage<'d> {
    buffer: Buffer<'d>,
    layout: tile::Layout,
    descriptor: [u32; 8],
}

impl<'d> HalfImage<'d> {
    fn new(device: &'d Device, side: u32) -> Result<Self, String> {
        let format = tile::format(RGBA16_FLOAT).ok_or("missing native RGBA16_FLOAT format")?;
        let layout = tile::Layout::new(&tile::Surface::new_2d(
            tile::S_64KB,
            format,
            side,
            side,
            1,
            1,
        ))?;
        let size = layout.total_size + (2 * GUARD_BYTES) as u64;
        let mut buffer = device.alloc(size, DOMAIN_GTT)?;
        range(buffer.va, size, GUARD_BYTES as u64)?;
        let base = buffer.va + GUARD_BYTES as u64;
        let last = side - 1;
        let descriptor = [
            (base >> 8) as u32,
            (base >> 40) as u32 | RGBA16_FLOAT << 20 | (last & 3) << 30,
            1 << 31 | last << 14 | last >> 2,
            9 << 28 | tile::S_64KB << 20 | 0xfac,
            0,
            4 << 20,
            0,
            0,
        ];
        buffer.try_bytes()?.fill(GUARD_BYTE);
        Ok(Self {
            buffer,
            layout,
            descriptor,
        })
    }

    fn offsets(
        guest: &tile::Layout,
        native: &tile::Layout,
        level: u32,
    ) -> impl Iterator<Item = (usize, usize)> {
        let side = native.surface.width;
        (0..side).flat_map(move |y| {
            (0..side).map(move |x| {
                (
                    guest.offset(level, x, y, 0) as usize,
                    GUARD_BYTES + native.offset(0, x, y, 0) as usize,
                )
            })
        })
    }

    fn stage(&mut self, guest: &tile::Layout, level: u32, storage: &[u8]) -> Result<(), String> {
        let native = self.buffer.try_bytes()?;
        for (from, to) in Self::offsets(guest, &self.layout, level) {
            native[to..to + PIXEL_BYTES].copy_from_slice(&storage[from..from + PIXEL_BYTES]);
        }
        Ok(())
    }

    fn verify_source(
        &mut self,
        guest: &tile::Layout,
        level: u32,
        storage: &[u8],
    ) -> Result<(), String> {
        let native = self.buffer.try_bytes()?;
        let mut expected = vec![GUARD_BYTE; native.len()];
        for (from, to) in Self::offsets(guest, &self.layout, level) {
            expected[to..to + PIXEL_BYTES].copy_from_slice(&storage[from..from + PIXEL_BYTES]);
        }
        if native != expected {
            return Err("native RGBA16F downsample modified its source image or guards".into());
        }
        Ok(())
    }

    fn pack(&mut self, guest: &tile::Layout, level: u32, output: &mut [u8]) -> Result<(), String> {
        let native = self.buffer.try_bytes()?;
        let mut expected = vec![GUARD_BYTE; native.len()];
        for (to, from) in Self::offsets(guest, &self.layout, level) {
            let pixel = &native[from..from + PIXEL_BYTES];
            output[to..to + PIXEL_BYTES].copy_from_slice(pixel);
            expected[from..from + PIXEL_BYTES].copy_from_slice(pixel);
        }
        if native != expected {
            return Err("native RGBA16F downsample modified its output padding or guards".into());
        }
        Ok(())
    }
}

/// Run one measured stage and return the whole guest allocation after updating
/// only the three selected levels. The ordered preimage supplies the source and
/// preserves other levels in the shared physical tail.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
    storage: GuestSpan<'_>,
) -> Result<Vec<u8>, String> {
    let (views, guest) = checked_layout(request, shader, srt, constants)?;
    if storage.access != Access::ReadOnly
        || storage.guest_va != views.color_allocation.start
        || storage.bytes.len() != ALLOCATION_BYTES
    {
        return Err("RGBA16F downsample requires the ordered raw seven-mip allocation".into());
    }
    let lowered = lower(shader, Program::Three)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut input = HalfImage::new(device, views.source.side)?;
    input.stage(&guest, views.source.level, storage.bytes)?;
    let mut outputs = views
        .outputs
        .iter()
        .map(|view| HalfImage::new(device, view.side))
        .collect::<Result<Vec<_>, _>>()?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    let scalar = root.va + 0x90;
    let words = root.try_dwords()?;
    words[0..8].copy_from_slice(&input.descriptor);
    for (slot, image) in outputs.iter().rev().enumerate() {
        let start = 8 * (slot + 1);
        words[start..start + 8].copy_from_slice(&image.descriptor);
    }
    words[32..34].copy_from_slice(&[scalar as u32, (scalar >> 32) as u32]);
    let scale = word(constants.bytes, 0);
    words[36..40].copy_from_slice(&[scale, scale, 0, 0]);
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut buffers = vec![&ib, &code, &root, &input.buffer];
    buffers.extend(outputs.iter().map(|image| &image.buffer));
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &buffers, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native RGBA16F downsample failed ({completion:?}, reset {reset:#x})"
        ));
    }
    input.verify_source(&guest, views.source.level, storage.bytes)?;
    let mut output = storage.bytes.to_vec();
    for (image, view) in outputs.iter_mut().zip(views.outputs) {
        image.pack(&guest, view.level, &mut output)?;
    }
    Ok(output)
}
