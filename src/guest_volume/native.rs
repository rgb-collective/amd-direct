use super::{
    ADDRESS_HI, ImageView, Output, Plan, Program, Request, SEED_SCALAR_OFFSET, checked_range, rdna2,
};
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::GuestSpan;
use crate::{gfx, pm4, tile};
use std::time::Duration;

const GUARD_BYTES: usize = 64 * 1024;
const POISON: u8 = 0xa5;
const SCALAR_BASE_OFFSET: usize = 0x100;
const TIMEOUT: Duration = Duration::from_secs(2);

pub(super) struct NativeImage<'d> {
    pub(super) buffer: Buffer<'d>,
}

fn native_descriptor(view: &ImageView, address: u64) -> [u32; 8] {
    let mut words = view.raw.retargeted(address, tile::LINEAR).0;
    words[2] |= 1 << 31; // RESOURCE_LEVEL
    words[5] = (words[5] & 1) | 4 << 20; // Preserve the measured 3D SRV/UAV mode.
    words
}

pub(super) fn bind_images<'d>(
    device: &'d Device,
    views: &[ImageView],
    root: &mut [u8],
    inputs: Option<&[GuestSpan<'_>]>,
) -> Result<Vec<NativeImage<'d>>, String> {
    if inputs.is_some_and(|inputs| inputs.len() != views.len()) {
        return Err("volume native input snapshot count differs from the bound views".into());
    }
    views
        .iter()
        .enumerate()
        .map(|(index, view)| {
            let padded = view.linear.total_size as usize;
            let mut buffer = device.alloc((2 * GUARD_BYTES + padded) as u64, DOMAIN_GTT)?;
            checked_range(buffer.va, buffer.size, u64::from(view.linear.base_align))?;
            let address = buffer.va + GUARD_BYTES as u64;
            let memory = buffer.try_bytes()?;
            memory.fill(POISON);
            if let Some(spans) = inputs {
                let levels = tile::detile(&view.guest.surface, spans[index].bytes)?;
                tile::tile_into(
                    &view.linear.surface,
                    &levels,
                    &mut memory[GUARD_BYTES..GUARD_BYTES + padded],
                )?;
            }
            let descriptor = native_descriptor(view, address);
            let offset = view.srt_offset;
            for (bytes, word) in root[offset..offset + 32]
                .chunks_exact_mut(4)
                .zip(descriptor)
            {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            Ok(NativeImage { buffer })
        })
        .collect()
}

pub(super) fn bind_tiled_inputs<'d>(
    device: &'d Device,
    views: &[ImageView],
    root: &mut [u8],
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<NativeImage<'d>>, String> {
    if views.len() != inputs.len() {
        return Err("volume native input snapshot count differs from the tiled views".into());
    }
    views
        .iter()
        .zip(inputs)
        .map(|(view, span)| {
            // Prospero and Raphael share the single-mip S_4KB layout.
            let buffer = device.alloc_initialized(span.bytes, DOMAIN_GTT)?;
            checked_range(buffer.va, buffer.size, 4096)?;
            let mut descriptor = view.raw.retargeted(buffer.va, tile::S_4KB).0;
            descriptor[2] |= 1 << 31;
            descriptor[5] = 4 << 20;
            super::propagation::put_words(&mut root[view.srt_offset..][..32], &descriptor);
            Ok(NativeImage { buffer })
        })
        .collect()
}

pub(super) fn checked_texels<'a>(view: &ImageView, memory: &'a [u8]) -> Result<&'a [u8], String> {
    let end = GUARD_BYTES + view.linear.total_size as usize;
    if memory[..GUARD_BYTES]
        .iter()
        .chain(&memory[end..])
        .any(|&byte| byte != POISON)
    {
        return Err(format!(
            "native volume SRT+{:#x} modified an allocation guard",
            view.srt_offset
        ));
    }
    let memory = &memory[GUARD_BYTES..end];
    let row = (view.linear.mips[0].pitch * view.linear.surface.bytes) as usize;
    let logical = (view.extent[0] * view.linear.surface.bytes) as usize;
    if row > logical
        && memory
            .chunks_exact(row)
            .any(|bytes| bytes[logical..].iter().any(|&b| b != POISON))
    {
        return Err(format!(
            "native volume SRT+{:#x} modified row padding",
            view.srt_offset
        ));
    }
    Ok(memory)
}

pub(super) fn download_outputs(
    images: &mut [NativeImage<'_>],
    views: &[ImageView],
) -> Result<Vec<Output>, String> {
    if images.len() != views.len() {
        return Err("volume native output count differs from the bound views".into());
    }
    images
        .iter_mut()
        .zip(views)
        .map(|(image, view)| {
            let memory = checked_texels(view, image.buffer.try_bytes()?)?;
            let levels = tile::detile(&view.linear.surface, memory)?;
            Ok(Output {
                guest_va: view.guest_range.start,
                guest_bytes: tile::tile(&view.guest.surface, &levels)?,
            })
        })
        .collect()
}

pub(super) fn submit(
    device: &Device,
    request: &Request,
    shader: &rdna2::Lowered,
    user_data: Vec<u32>,
    resources: &[&Buffer<'_>],
) -> Result<(), String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let code = device.alloc_shader(&shader.code)?;
    checked_range(code.va, code.size, 256)?;
    let mut stream = pm4::Stream::default();
    let wave32 = request.initiator == 0x8041;
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(shader.vgprs, wave32) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data,
        wave32,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut references = vec![&ib, &code];
    references.extend_from_slice(resources);
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &references, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native volume dispatch did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok(())
}

pub(super) fn execute(
    device: &Device,
    request: &Request,
    shader: &rdna2::Lowered,
    plan: &Plan,
    srt: GuestSpan<'_>,
    scalar: Option<GuestSpan<'_>>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    // Check the physical adapter before allocating staging buffers.
    gfx::raphael_ring(device, IpType::Compute)?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    checked_range(root.va, root.size, 8)?;
    let root_address = root.va;
    let mut user_data = vec![0, 0, root_address as u32, (root_address >> 32) as u32];

    let memory = root.try_bytes()?;
    let (root_data, scalar_data) = memory.split_at_mut(SCALAR_BASE_OFFSET);
    root_data[..srt.bytes.len()].copy_from_slice(srt.bytes);
    if let Program::Seed { flags } = plan.program {
        let scalar = scalar.ok_or("native volume seed needs its checked scalar")?;
        let address = root_address + SCALAR_BASE_OFFSET as u64;
        let high = dword(&root_data[4..8]);
        root_data[..4].copy_from_slice(&(address as u32).to_le_bytes());
        root_data[4..8]
            .copy_from_slice(&((high & !ADDRESS_HI) | (address >> 32) as u32).to_le_bytes());
        scalar_data[SEED_SCALAR_OFFSET..SEED_SCALAR_OFFSET + scalar.bytes.len()]
            .copy_from_slice(scalar.bytes);
        user_data = vec![
            0,
            0,
            0,
            0,
            root_address as u32,
            (root_address >> 32) as u32,
            request.user_data[6],
            flags,
        ];
    }
    let mut output_images = bind_images(device, &plan.views.outputs, root_data, None)?;
    let mut input_images = bind_images(device, &plan.views.inputs, root_data, Some(inputs))?;
    let mut buffers = vec![&root];
    buffers.extend(
        output_images
            .iter()
            .chain(&input_images)
            .map(|image| &image.buffer),
    );
    submit(device, request, shader, user_data, &buffers)?;

    for (view, image) in plan.views.inputs.iter().zip(&mut input_images) {
        checked_texels(view, image.buffer.try_bytes()?)?;
    }
    download_outputs(&mut output_images, &plan.views.outputs)
}

fn dword(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_padding_guards_cover_each_depth_slice() {
        let mut srt = [0u8; 32];
        for (bytes, word) in srt.chunks_exact_mut(4).zip([
            0x10000u32,
            0xc0d0_0000,
            0x000f_c00f,
            0xa050_0204,
            31,
            0x0070_0000,
            0,
            0,
        ]) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let view = ImageView::from_srt(&srt, 0, 32, 13).unwrap();
        assert_eq!(view.linear.slice_size, 64 * 256);
        let descriptor = native_descriptor(&view, 0x2000_0000);
        assert_eq!(
            descriptor,
            [
                0x200000,
                0xc0d0_0000,
                0x800f_c00f,
                0xa000_0204,
                31,
                0x0040_0000,
                0,
                0
            ]
        );

        let volume = view.linear.total_size as usize;
        let mut memory = vec![POISON; volume + 2 * GUARD_BYTES];
        for row in memory[GUARD_BYTES..GUARD_BYTES + volume].chunks_exact_mut(256) {
            row[..128].fill(0x71);
        }
        assert_eq!(checked_texels(&view, &memory).unwrap().len(), volume);
        for index in [
            GUARD_BYTES - 1,
            GUARD_BYTES + 11 * view.linear.slice_size as usize + 128,
            GUARD_BYTES + volume,
        ] {
            memory[index] ^= 1;
            assert!(checked_texels(&view, &memory).is_err());
            memory[index] ^= 1;
        }
    }
}
