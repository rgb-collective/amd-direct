//! Raphael NGG fullscreen blur into one linear sRGB RGBA8 attachment.

use super::{LinearRgba8Target, NggDataRange, ngg};
use crate::amdgpu::{Buffer, Context, Device};
use std::time::Duration;

pub const BLUR_GS_VGPRS: u32 = 12;
pub const BLUR_PS_VGPRS: u32 = 16;
pub const BLUR_SRT_BYTES: usize = 0x38;

const SIDE: u32 = 256;
const MAX_INDIRECT_BUFFERS: usize = 3;

/// Private BOs for the audited two-taps-per-iteration fullscreen blur.
pub struct NggBlurDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub target: &'a Buffer<'d>,
    /// PS s[0:1] points to the coefficient V#, image T#, and scalar pointer.
    pub ps_srt: NggDataRange<'a, 'd>,
    /// All indirect BOs for the coefficients, scalars, and sampled image.
    pub inputs: &'a [&'a Buffer<'d>],
}

/// Executes one wave64 nonindexed fullscreen triangle into a 256×256 sRGB target.
///
/// # Safety
/// The GS needs no user SGPRs, no scratch, and at most [BLUR_GS_VGPRS] VGPRs.
/// It must supply the position, primitive and PARAM0 exports for this profile.
/// The PS uses two user SGPRs, no scratch, and at most [BLUR_PS_VGPRS] VGPRs.
/// Both programs must be audited GFX1036 executables. The SRT and all indirect
/// resources must cover every reachable read, and writes must be confined to MRT0.
pub unsafe fn draw_ngg_blur(
    device: &Device,
    context: &Context<'_>,
    draw: &NggBlurDraw<'_, '_>,
) -> Result<Duration, String> {
    unsafe { draw_ngg_blur_for_side(device, context, draw, SIDE) }
}

/// Executes the same fullscreen blur into a measured 256², 1024² or 2048² sRGB target.
///
/// # Safety
/// The programs and all reachable buffers must satisfy [draw_ngg_blur]'s contract.
pub unsafe fn draw_ngg_blur_for_side(
    device: &Device,
    context: &Context<'_>,
    draw: &NggBlurDraw<'_, '_>,
    side: u32,
) -> Result<Duration, String> {
    if draw.inputs.len() > MAX_INDIRECT_BUFFERS {
        return Err("NGG blur exceeds its indirect buffer budget".into());
    }
    let layout = target_layout(side, draw.target.size)?;
    let user_data = draw
        .ps_srt
        .pointer("blur PS SRT", 8, BLUR_SRT_BYTES as u64)?;
    let mut inputs = Vec::with_capacity(draw.inputs.len() + 1);
    inputs.push(draw.ps_srt.buffer);
    inputs.extend_from_slice(draw.inputs);
    ngg::submit(
        device,
        context,
        ngg::Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: &layout,
            inputs: &inputs,
            geometry_user_data: [0; 8],
            pixel_user_data: &user_data,
            indices: None,
            program: ngg::Program::GuestBlur,
        },
    )
}

fn target_layout(side: u32, bytes: u64) -> Result<LinearRgba8Target, String> {
    if !matches!(side, SIDE | 1024 | 2048) {
        return Err("unsupported NGG blur target extent".into());
    }
    let layout = LinearRgba8Target::new_srgb(side, side)?;
    if bytes != layout.byte_size() {
        return Err(format!(
            "NGG blur requires an exact {side}x{side} sRGB target BO"
        ));
    }
    Ok(layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::Stream;

    #[test]
    fn blur_binds_one_srgb_pipeline_with_zero_gs_and_two_ps_words() {
        let mut stream = Stream::default();
        let program = ngg::Program::GuestBlur;
        ngg::emit_shaders(&mut stream, 0x1000, 0x2000, [0; 8], &[5, 6], program);
        ngg::emit_raster(
            &mut stream,
            &LinearRgba8Target::new_srgb(SIDE, SIDE).unwrap(),
            program,
        );
        for packet in [
            &[0xc002_7600, 0x8a, 0x622c_0002, 0x30000][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0003, 4],
            &[0xc002_7600, 0xc, 5, 6],
            &[0xc001_6900, 0x1b1, 0],
            &[0xc002_6900, 0x1b3, 2, 2],
            &[0xc001_6900, 0x191, 0],
            &[0xc001_6900, 0x1b6, 1],
            &[0xc002_6900, 0x1c4, 0, 4],
            &[0xc002_6900, 0x8e, 0xf, 0xf],
            &[0xc002_6900, 0xc, 0, 0x0100_0100],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(
            !stream
                .dw
                .windows(2)
                .any(|packet| packet == [0xc000_7600, 0x8c])
        );
    }

    #[test]
    fn blur_programs_the_measured_larger_square_targets() {
        assert!(target_layout(512, 512 * 512 * 4).is_err());
        for (side, bytes, scissor, dimensions) in [
            (1024, 0x40_0000, 0x0400_0400, 0x00ff_c3ff),
            (2048, 0x100_0000, 0x0800_0800, 0x01ff_c7ff),
        ] {
            let layout = target_layout(side, bytes).unwrap();
            assert_eq!(layout.row_pitch(), side * 4);
            assert!(target_layout(side, bytes - 4096).is_err());
            assert!(target_layout(256, bytes).is_err());
            let mut stream = Stream::default();
            ngg::emit_raster(&mut stream, &layout, ngg::Program::GuestBlur);
            layout
                .bind_at(&mut stream, 0, 0x1000, layout.byte_size())
                .unwrap();
            let scale = (side as f32 / 2.0).to_bits();
            for packet in [
                &[0xc002_6900, 0xc, 0, scissor][..],
                &[0xc002_6900, 0x94, 0x8000_0000, scissor],
                &[
                    0xc006_6900,
                    0x10f,
                    scale,
                    scale,
                    scale | 1 << 31,
                    scale,
                    0x3f80_0000,
                    0,
                ],
                &[0xc001_6900, 0x3b0, dimensions],
            ] {
                assert!(
                    stream.dw.windows(packet.len()).any(|words| words == packet),
                    "{packet:x?}"
                );
            }
        }
    }
}
