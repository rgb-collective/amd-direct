//! The captured no-PARAM fullscreen triangle into one RGB-masked RGBA16F attachment.

use super::{ColorTargetFormat, LinearColorTarget, NggDataRange, ngg, ngg_mrt, triangle_state};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use crate::pm4::Stream;

const SIDE: u32 = 128;
const PIXEL_BYTES: usize = 8;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
pub const FULLSCREEN_FP16_BYTES: usize = SIDE as usize * SIDE as usize * PIXEL_BYTES;
pub const FULLSCREEN_FP16_GS_VGPRS: u32 = 12;
pub const FULLSCREEN_FP16_PS_VGPRS: u32 = 40;
pub const FULLSCREEN_FP16_GLOBAL_BYTES: u64 = 0x1a0;
pub const FULLSCREEN_FP16_LOCAL_BYTES: u64 = 0x100;

/// Private shader programs, PS user-data roots, and all transitively read BOs.
pub struct NggFullscreenFp16Draw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub ps_global: NggDataRange<'a, 'd>,
    pub ps_local: NggDataRange<'a, 'd>,
    pub inputs: &'a [&'a Buffer<'d>],
}

/// Runs the captured three-vertex 128² pipeline and reads back tight RGBA16F pixels.
/// `before` supplies the current ordered target bytes, including the original alpha.
/// A completed draw must preserve all alpha bytes and both native allocation guards.
///
/// # Safety
/// `draw` must provide compatible audited GFX1036 code. This is the pipeline
/// contract of captured GS 66a7 and PS d06e. The merged wave64 GS uses no user
/// SGPRs, does explicit NGG allocation, and exports
/// only position and primitive. The wave64 PS uses s[0:1] and s[2:3] for its roots,
/// reads all resources within the supplied BOs, and exports only compressed MRT0.
/// Both programs must terminate within their known no-scratch register allocations.
pub unsafe fn draw_ngg_fullscreen_fp16(
    device: &Device,
    context: &Context<'_>,
    draw: &NggFullscreenFp16Draw<'_, '_>,
    before: &[u8],
) -> Result<Vec<u8>, String> {
    if before.len() != FULLSCREEN_FP16_BYTES {
        return Err("fullscreen FP16 draw requires a complete ordered target snapshot".into());
    }
    super::graphics_ring(device)?;
    let gs = ngg::shader_base(draw.geometry)?;
    let ps = ngg::shader_base(draw.pixel)?;
    let [global_lo, global_hi] = draw.ps_global.pointer(
        "fullscreen FP16 global root",
        16,
        FULLSCREEN_FP16_GLOBAL_BYTES,
    )?;
    let [local_lo, local_hi] =
        draw.ps_local
            .pointer("fullscreen FP16 local root", 8, FULLSCREEN_FP16_LOCAL_BYTES)?;
    let mut color = device.alloc((FULLSCREEN_FP16_BYTES + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let roots = [draw.ps_global.buffer, draw.ps_local.buffer];
    ngg_mrt::validate_disjoint(
        &[
            (gs, draw.geometry.size),
            (ps, draw.pixel.size),
            (color.va, color.size),
        ],
        roots
            .into_iter()
            .chain(draw.inputs.iter().copied())
            .map(|bo| (bo.va, bo.size)),
    )?;
    let target = color.va + GUARD_BYTES as u64;
    let storage = color.try_bytes()?;
    storage.fill(GUARD);
    storage[GUARD_BYTES..GUARD_BYTES + FULLSCREEN_FP16_BYTES].copy_from_slice(before);
    let stream = encode_draw(
        gs,
        ps,
        [global_lo, global_hi, local_lo, local_hi],
        target,
        FULLSCREEN_FP16_BYTES as u64,
    )?;
    let mut resources = vec![draw.geometry, draw.pixel, &color];
    resources.extend(roots);
    resources.extend_from_slice(draw.inputs);
    ngg::submit_color(device, context, stream, &resources)?;
    Ok(readback(color.try_bytes()?, before)?.to_vec())
}

fn encode_draw(
    gs: u64,
    ps: u64,
    ps_user_data: [u32; 4],
    color: u64,
    bytes: u64,
) -> Result<Stream, String> {
    let layout = LinearColorTarget::new(SIDE, SIDE, ColorTargetFormat::Rgba16Float)?;
    debug_assert_eq!(layout.byte_size(), FULLSCREEN_FP16_BYTES as u64);
    let program = ngg::Program::GuestFullscreenFp16;
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    ngg::emit_shaders(&mut stream, gs, ps, [0; 8], &ps_user_data, program);
    // Guest NGG merged GS item layout. The native shader does not use a ring BO.
    stream.set_context(0x028aac, &[4]); // VGT_ESGS_RING_ITEMSIZE
    ngg::emit_raster_for_extent(&mut stream, [SIDE; 2], program);
    layout.bind_at(&mut stream, 0, color, bytes)?;
    stream.draw_triangles(3)?;
    Ok(stream)
}

fn readback<'a>(storage: &'a [u8], before: &[u8]) -> Result<&'a [u8], String> {
    let end = GUARD_BYTES + FULLSCREEN_FP16_BYTES;
    if storage.len() < end + GUARD_BYTES || before.len() != FULLSCREEN_FP16_BYTES {
        return Err("fullscreen FP16 readback storage is incomplete".into());
    }
    if storage[..GUARD_BYTES]
        .iter()
        .chain(&storage[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("fullscreen FP16 draw modified an attachment guard".into());
    }
    let output = &storage[GUARD_BYTES..end];
    if output
        .chunks_exact(PIXEL_BYTES)
        .zip(before.chunks_exact(PIXEL_BYTES))
        .any(|(current, previous)| current[6..8] != previous[6..8])
    {
        return Err("fullscreen FP16 RGB-only draw modified the target alpha".into());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn register(stream: &Stream, opcode: u32, register: u32) -> Option<u32> {
        let mut packets = stream.dw.as_slice();
        let mut value = None;
        while let Some(&header) = packets.first() {
            let count = ((header >> 16) & 0x3fff) as usize + 1;
            let (packet, tail) = packets.split_at(count + 1);
            packets = tail;
            if (header >> 8) & 0xff == opcode
                && let Some(index) = register.checked_sub(packet[1])
                && let Some(&written) = packet.get(2 + index as usize)
            {
                value = Some(written);
            }
        }
        value
    }

    #[test]
    fn binds_pos_only_shaders_and_rgb_fp16_attachment() {
        let gs = 0x10_0100_1000;
        let ps = 0x10_0100_2000;
        let color = 0x10_0100_4000;
        let stream = encode_draw(
            gs,
            ps,
            [8, 0x10, 16, 0x10],
            color,
            FULLSCREEN_FP16_BYTES as u64,
        )
        .unwrap();
        for (offset, expected) in [
            (0x08d, 0x0004_0004), // Screen offset centers the 128² viewport.
            (0x08e, 7),
            (0x08f, 0xf), // Shader exports all components while the CB writes only RGB.
            (0x095, 0x0080_0080),
            (0x113, 0),
            (0x114, 0x3f80_0000),
            (0x1b1, 0x80),  // No parameter exports.
            (0x1b3, 0x302), // POS XY follows two barycentric VGPRs.
            (0x1b4, 0x302),
            (0x1b6, 0),
            (0x1c5, 4), // FP16_ABGR export.
            (0x200, 0x0070_0770),
            (0x203, 0x50), // Exact kill and Z-order state.
            (0x204, 0x0008_0000),
            (0x205, 0x0100_0248),
            (0x2ab, 4),
            (0x31c, 0x0004_0730), // RGBA16_FLOAT standard component order.
            (0x325, 0),           // No DCC backing.
            (0x3b0, 0x001f_c07f), // 128 pixels, 1024 B pitch.
        ] {
            assert_eq!(
                register(&stream, 0x69, offset),
                Some(expected),
                "{offset:#x}"
            );
        }
        for (offset, expected) in [
            (0x08a, 0x622c_0002),
            (0x08b, 0x0003_0000), // GS has no user SGPRs.
            (0x00a, 0x022c_0009), // 40 PS VGPRs in wave64.
            (0x00b, 8),
            (0x00c, 8),
            (0x00d, 0x10),
            (0x00e, 16),
            (0x00f, 0x10),
        ] {
            assert_eq!(
                register(&stream, 0x76, offset),
                Some(expected),
                "{offset:#x}"
            );
        }
        assert_eq!(register(&stream, 0x69, 0x191), None);
        assert!(
            stream
                .dw
                .windows(3)
                .any(|words| words == [0xc001_2d00, 3, 2])
        );
        assert!(encode_draw(gs, ps, [0; 4], color, FULLSCREEN_FP16_BYTES as u64 - 1).is_err());
    }

    #[test]
    fn checks_raw_alpha_and_both_allocation_guards() {
        let before = vec![0x3c; FULLSCREEN_FP16_BYTES];
        let mut storage = vec![GUARD; 2 * GUARD_BYTES + FULLSCREEN_FP16_BYTES];
        let end = GUARD_BYTES + FULLSCREEN_FP16_BYTES;
        for pixel in storage[GUARD_BYTES..end].chunks_exact_mut(PIXEL_BYTES) {
            pixel[..6].fill(0x1f);
            pixel[6..].fill(0x3c);
        }
        assert!(readback(&storage, &before).is_ok());
        for changed in [end - 1, end, GUARD_BYTES - 1] {
            storage[changed] ^= 1;
            assert!(readback(&storage, &before).is_err());
            storage[changed] ^= 1;
        }
    }
}
