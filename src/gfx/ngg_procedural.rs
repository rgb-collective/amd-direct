//! Fullscreen procedural textures produced by the captured wave64 programs.

use super::{LinearColorTarget, ngg, triangle_state};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use crate::guest_procedural_shader::{self, PARAMETER_BYTES, PARAMETER_OFFSET, Target};
use crate::pm4::Stream;

const BUFFER_BYTES: usize = PARAMETER_OFFSET + PARAMETER_BYTES;
const RAW_BUFFER_WORD3: u32 = 0x3101_6fac;
const COLOR_GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa5;

/// Runs an exact captured procedural draw into a private linear target.
/// `parameters` holds the guest bytes read from offsets 0x10 through 0x33 of
/// the GS scalar buffer. The result contains only tightly packed color texels
/// in the measured export format, after the native fence and cache writeback.
pub fn draw_ngg_procedural(
    device: &Device,
    context: &Context<'_>,
    gs: &[u32],
    ps: &[u32],
    parameters: &[u8; PARAMETER_BYTES],
) -> Result<Vec<u8>, String> {
    let draw = guest_procedural_shader::lower(gs, ps)?;
    let target = draw.target;
    let layout = LinearColorTarget::new(target.width, target.height, target.format)?;
    let color_bytes = layout.byte_size() as usize;
    let geometry = upload_shader(device, &draw.geometry.code)?;
    let pixel = upload_shader(device, &draw.pixel.code)?;
    let mut color = device.alloc((color_bytes + COLOR_GUARD_BYTES) as u64, DOMAIN_GTT)?;
    color.try_bytes()?.fill(GUARD);

    let mut payload = device.alloc(4096, DOMAIN_GTT)?;
    let mut descriptor = device.alloc(4096, DOMAIN_GTT)?;
    payload.try_bytes()?[PARAMETER_OFFSET..BUFFER_BYTES].copy_from_slice(parameters);
    descriptor.try_dwords()?[..4].copy_from_slice(&buffer_words(payload.va)?);

    let mut stream = encode_state(
        target,
        draw.pixel.vgprs,
        ngg::shader_base(&geometry)?,
        ngg::shader_base(&pixel)?,
        descriptor.va,
    )?;
    layout.bind(&mut stream, &color)?;
    stream.draw_triangles(3)?;
    ngg::submit_color(
        device,
        context,
        stream,
        &[&geometry, &pixel, &color, &descriptor, &payload],
    )?;

    let pitch = layout.row_pitch() as usize;
    let row_bytes = (target.width * target.format.bytes_per_pixel()) as usize;
    let bytes = color.try_bytes()?;
    let mut output = Vec::with_capacity(row_bytes * target.height as usize);
    for row in bytes[..color_bytes].chunks_exact(pitch) {
        if row[row_bytes..].iter().any(|&value| value != GUARD) {
            return Err("procedural color draw modified its row padding".into());
        }
        output.extend_from_slice(&row[..row_bytes]);
    }
    if bytes[color_bytes..].iter().any(|&value| value != GUARD) {
        return Err("procedural color draw modified its buffer guard".into());
    }
    Ok(output)
}

fn upload_shader<'d>(device: &'d Device, words: &[u32]) -> Result<Buffer<'d>, String> {
    let size = (words.len() * 4).next_multiple_of(4096);
    let mut buffer = device.alloc(size as u64, DOMAIN_GTT)?;
    buffer.try_dwords()?[..words.len()].copy_from_slice(words);
    Ok(buffer)
}

fn buffer_words(address: u64) -> Result<[u32; 4], String> {
    if address == 0 || !address.is_multiple_of(16) || address > (1 << 48) - BUFFER_BYTES as u64 {
        return Err("invalid procedural GS payload address".into());
    }
    // Zero stride and a 52-byte count bound both scalar loads to this BO.
    Ok([
        address as u32,
        (address >> 32) as u32,
        BUFFER_BYTES as u32,
        RAW_BUFFER_WORD3,
    ])
}

fn encode_state(
    target: Target,
    ps_vgprs: u32,
    gs: u64,
    ps: u64,
    descriptor: u64,
) -> Result<Stream, String> {
    if descriptor == 0 || !descriptor.is_multiple_of(16) || descriptor > (1 << 48) - 16 {
        return Err("invalid procedural GS descriptor address".into());
    }
    let program = ngg::Program::GuestProcedural {
        ps_vgprs,
        color_exports: target.shader_color_format,
        shader_mask: target.shader_mask,
    };
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    ngg::emit_shaders(
        &mut stream,
        gs,
        ps,
        [
            0,
            0,
            descriptor as u32,
            (descriptor >> 32) as u32,
            0,
            0,
            0,
            0,
        ],
        &[],
        program,
    );
    ngg::emit_raster_for_extent(&mut stream, [target.width, target.height], program);
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::ColorTargetFormat;

    #[test]
    fn encodes_the_probed_rg16_draw_and_bounded_parameter_buffer() {
        let target = Target {
            width: 127,
            height: 128,
            format: ColorTargetFormat::Rg16Unorm,
            shader_color_format: 5,
            shader_mask: 3,
        };
        let address = 0x1040_0003_0000;
        assert_eq!(
            buffer_words(address).unwrap(),
            [0x0003_0000, 0x1040, 0x34, 0x3101_6fac]
        );
        assert!(buffer_words(address + 4).is_err());
        assert!(buffer_words((1 << 48) - 16).is_err());
        let shader = 0x1040_0000_1000;
        let stream = encode_state(target, 16, shader, shader + 0x1000, address).unwrap();
        for packet in [
            &[0xc002_7600, 0x08a, 0x622c_0002, 0x0003_0008][..],
            &[0xc004_7600, 0x08c, 0, 0, 0x0003_0000, 0x1040],
            &[0xc001_6900, 0x1b1, 2],
            &[0xc001_6900, 0x1b6, 1],
            &[0xc002_6900, 0x1c4, 0, 5],
            &[0xc002_6900, 0x94, 0x8000_0000, 0x0080_007f],
            &[0xc002_6900, 0x8e, 0xf, 3],
            &[0xc003_6900, 0x1d5, 0, 0, 0],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }
}
