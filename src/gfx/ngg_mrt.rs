//! Raphael NGG fullscreen rendering into linear RGBA8 attachments.

use super::{LinearRgba8Target, ngg, triangle_state};
use crate::{
    amdgpu::{Buffer, Context, Device},
    gfx::NggDataRange,
    guest_mrt_shader::MAX_MRT_TEXTURE_SLOTS,
    pm4::Stream,
};
use std::time::Duration;

pub const MRT_GS_VGPRS: u32 = 12;
pub const MRT_PS_VGPRS: u32 = 36;
pub const MATERIAL_PS_VGPRS: u32 = 32;
const SIDE: u32 = 256;
// Three remaining root BOs and up to one descriptor and image BO per slot.
const MRT_MAX_INDIRECT_BUFFERS: usize = 3 + 2 * MAX_MRT_TEXTURE_SLOTS;
// Twenty selected textures and the captured roots may occupy different pages.
const MATERIAL_MAX_INDIRECT_BUFFERS: usize = 48;
const VA_LIMIT: u64 = 1 << 48;

/// Host bindings shared by the audited wave64 fullscreen triangles.
/// Slot 0 is sRGB and any additional slots are UNORM.
pub struct NggFullscreenDraw<'a, 'd, const TARGETS: usize> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub targets: [&'a Buffer<'d>; TARGETS],
    /// PS s[0:1] points to two 16-byte global buffer descriptors.
    pub ps_global: NggDataRange<'a, 'd>,
    /// PS s[4:5] points to a 16-byte material V# and an 8-byte frame pointer.
    pub ps_srt: NggDataRange<'a, 'd>,
    /// All other BOs reachable from the shader's root descriptors.
    pub inputs: &'a [&'a Buffer<'d>],
}

pub type NggMrtDraw<'a, 'd> = NggFullscreenDraw<'a, 'd, 3>;
pub type NggMaterialDraw<'a, 'd> = NggFullscreenDraw<'a, 'd, 1>;
pub type NggMaterialMrt2Draw<'a, 'd> = NggFullscreenDraw<'a, 'd, 2>;

/// Executes one unblended, depth-disabled, nonindexed fullscreen triangle with three exports.
///
/// # Safety
/// Both shader BOs must hold audited GFX1036 code for this exact wave64 pipeline.
/// The GS uses no user SGPRs, at most [MRT_GS_VGPRS] VGPRs and no scratch, and
/// supplies position, primitive and PARAM0 exports. The PS uses six user SGPRs,
/// overwrites s[2:3] before reading them, needs at most [MRT_PS_VGPRS] VGPRs,
/// and has no scratch. All direct and indirect reads must be covered by the
/// supplied ranges and BOs. The shaders must terminate and write only MRT0–2.
pub unsafe fn draw_ngg_mrt(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMrtDraw<'_, '_>,
) -> Result<Duration, String> {
    draw_fullscreen(device, context, draw, ngg::Program::GuestMrt, SIDE)
}

/// Executes one unblended, depth-disabled, nonindexed fullscreen triangle with one sRGB export.
///
/// # Safety
/// Both shader BOs must meet the wave64, GS and PS resource contract of [draw_ngg_mrt],
/// except that the PS writes only MRT0, with at most [MATERIAL_PS_VGPRS] VGPRs.
/// All reachable allocations must be supplied and the audited shaders must terminate.
pub unsafe fn draw_ngg_material(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMaterialDraw<'_, '_>,
) -> Result<Duration, String> {
    unsafe { draw_ngg_material_for_side(device, context, draw, SIDE) }
}

/// Executes the singleton material shader into a measured 256² or 2048² sRGB target.
///
/// # Safety
/// The programs and all reachable buffers must satisfy [draw_ngg_material]'s contract.
pub unsafe fn draw_ngg_material_for_side(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMaterialDraw<'_, '_>,
    side: u32,
) -> Result<Duration, String> {
    draw_fullscreen(device, context, draw, ngg::Program::GuestMaterial, side)
}

/// Executes the captured two-target fullscreen material draw at 256×256.
///
/// Supply the sRGB image followed by the UNORM image. On the desktop the
/// two shader exports bind to consecutive color slots.
///
/// # Safety
/// The shader and buffer requirements of [draw_ngg_mrt] apply. The PS is
/// limited to MRT0 and MRT1 and at most [MATERIAL_PS_VGPRS] VGPRs.
pub unsafe fn draw_ngg_material_mrt2(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMaterialMrt2Draw<'_, '_>,
) -> Result<Duration, String> {
    draw_fullscreen(device, context, draw, ngg::Program::GuestMaterialMrt2, SIDE)
}

fn draw_fullscreen<const TARGETS: usize>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggFullscreenDraw<'_, '_, TARGETS>,
    program: ngg::Program,
    side: u32,
) -> Result<Duration, String> {
    let indirect_limit = match program {
        ngg::Program::GuestMaterial | ngg::Program::GuestMaterialMrt2 => {
            MATERIAL_MAX_INDIRECT_BUFFERS
        }
        _ => MRT_MAX_INDIRECT_BUFFERS,
    };
    if draw.inputs.len() > indirect_limit {
        return Err("NGG fullscreen draw exceeds its indirect buffer budget".into());
    }
    let gs = ngg::shader_base(draw.geometry)?;
    let ps = ngg::shader_base(draw.pixel)?;
    let targets = draw.targets.map(|target| (target.va, target.size));
    let mut outputs = vec![(gs, draw.geometry.size), (ps, draw.pixel.size)];
    outputs.extend(targets);
    let inputs = [draw.ps_global.buffer, draw.ps_srt.buffer];
    validate_disjoint(
        &outputs,
        inputs
            .into_iter()
            .chain(draw.inputs.iter().copied())
            .map(|bo| (bo.va, bo.size)),
    )?;
    let [global_lo, global_hi] = draw.ps_global.pointer("MRT PS global", 16, 32)?;
    let [srt_lo, srt_hi] = draw.ps_srt.pointer("MRT PS SRT", 8, 24)?;
    let stream = encode_draw(
        gs,
        ps,
        [global_lo, global_hi, 0, 0, srt_lo, srt_hi],
        &targets,
        program,
        side,
    )?;
    let mut buffers = vec![draw.geometry, draw.pixel];
    buffers.extend(draw.targets);
    buffers.extend(inputs);
    buffers.extend_from_slice(draw.inputs);
    ngg::submit_color(device, context, stream, &buffers)
}

fn buffer_end((address, size): (u64, u64)) -> Result<u64, String> {
    address
        .checked_add(size)
        .filter(|&end| address != 0 && size != 0 && end <= VA_LIMIT)
        .ok_or_else(|| "invalid NGG MRT buffer range".into())
}

pub(super) fn validate_disjoint(
    outputs: &[(u64, u64)],
    inputs: impl IntoIterator<Item = (u64, u64)>,
) -> Result<(), String> {
    let ends = outputs
        .iter()
        .copied()
        .map(buffer_end)
        .collect::<Result<Vec<_>, _>>()?;
    for (index, &(start, _)) in outputs.iter().enumerate() {
        if outputs[index + 1..]
            .iter()
            .zip(&ends[index + 1..])
            .any(|(&(other, _), &end)| start < end && other < ends[index])
        {
            return Err("NGG MRT programs and targets overlap".into());
        }
    }
    for input in inputs {
        let end = buffer_end(input)?;
        if outputs
            .iter()
            .zip(ends.iter().copied())
            .any(|(&(output, _), output_end)| output < end && input.0 < output_end)
        {
            return Err("NGG MRT input overlaps a program or target".into());
        }
    }
    Ok(())
}

fn encode_draw(
    gs: u64,
    ps: u64,
    pixel_user_data: [u32; 6],
    targets: &[(u64, u64)],
    program: ngg::Program,
    side: u32,
) -> Result<Stream, String> {
    let target_count = match (program, side) {
        (ngg::Program::GuestMrt, SIDE) => 3,
        (ngg::Program::GuestMaterialMrt2, SIDE) => 2,
        (ngg::Program::GuestMaterial, SIDE | 2048) => 1,
        _ => return Err("unsupported NGG fullscreen target extent or pipeline".into()),
    };
    let srgb = LinearRgba8Target::new_srgb(side, side)?;
    if targets.len() != target_count || targets.iter().any(|&(_, size)| size != srgb.byte_size()) {
        return Err(format!(
            "NGG fullscreen target count or {side}x{side} RGBA8 BO size differs"
        ));
    }

    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    ngg::emit_shaders(&mut stream, gs, ps, [0; 8], &pixel_user_data, program);
    let unorm = LinearRgba8Target::new(side, side)?;
    ngg::emit_raster(&mut stream, &srgb, program);
    for (slot, ((address, size), layout)) in targets
        .iter()
        .copied()
        .zip([&srgb, &unorm, &unorm])
        .enumerate()
    {
        layout.bind_at(&mut stream, slot as u32, address, size)?;
    }
    stream.draw_triangles(3)?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGET_BYTES: u64 = (SIDE * SIDE * 4) as u64;

    #[test]
    fn mrt_fullscreen_packets_use_wave64_and_three_distinct_color_targets() {
        let shader_gs = 0x1234_0000_1000;
        let shader_ps = 0x1234_0000_2000;
        let targets = [
            (0x1100_0100_0000, TARGET_BYTES),
            (0x2200_0200_0000, TARGET_BYTES),
            (0x3300_0300_0000, TARGET_BYTES),
        ];
        let user_data = [0x42, 0x11, 0, 0, 0x81, 0x22];
        let stream = encode_draw(
            shader_gs,
            shader_ps,
            user_data,
            &targets,
            ngg::Program::GuestMrt,
            SIDE,
        )
        .unwrap();
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x8a, 0x622c_0002, 0x0003_0000],
            &[0xc004_7600, 8, 0x3400_0020, 0x12, 0x022c_0008, 0xc],
            &[0xc006_7600, 0xc, 0x42, 0x11, 0, 0, 0x81, 0x22],
            &[0xc002_6900, 0x1b3, 0x302, 0x302], // smooth perspective center, POS_X and POS_Y
            &[0xc001_6900, 0x1b6, 1],            // one interpolant, wave64
            &[0xc001_6900, 0x191, 0],            // PARAM0
            &[0xc001_6900, 0x1b1, 0],            // one GS parameter export
            &[0xc002_6900, 0x1c4, 0, 0x444],     // FP16_ABGR exports only
            &[0xc002_6900, 0x8e, 0xfff, 0xfff],
            &[0xc003_6900, 0x1d5, 0x555, 0x666, 0],
            &[0xc002_6900, 0xc, 0, 0x0100_0100],
            &[0xc001_6900, 0x390, 0x11],
            &[0xc001_6900, 0x391, 0x22],
            &[0xc001_6900, 0x392, 0x33],
            &[0xc00b_6900, 0x318, 0x0001_0000, 0, 0, 0, 0x28628],
            &[0xc00b_6900, 0x327, 0x0002_0000, 0, 0, 0, 0x28028],
            &[0xc00b_6900, 0x336, 0x0003_0000, 0, 0, 0, 0x28028],
            &[0xc001_6900, 0x349, 0], // first disabled slot is CB3
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "{packet:x?}"
            );
        }
        // In particular, don't emit an empty USER_DATA_GS packet.
        assert!(
            !stream
                .dw
                .windows(2)
                .any(|packet| packet == [0xc000_7600, 0x8c])
        );
        assert!(stream.dw.ends_with(&[0xc001_2d00, 3, 2]));
        let mut short = targets;
        short[2].1 -= 1;
        assert!(
            encode_draw(
                shader_gs,
                shader_ps,
                user_data,
                &short,
                ngg::Program::GuestMrt,
                SIDE
            )
            .is_err()
        );
    }

    #[test]
    fn material_fullscreen_packets_use_one_srgb_output_and_six_ps_inputs() {
        let program = ngg::Program::GuestMaterial;
        let target = (0x1100_0100_0000, TARGET_BYTES);
        let user_data = [0x42, 0x11, 0, 0, 0x81, 0x22];
        let stream = encode_draw(0x1000, 0x2000, user_data, &[target], program, SIDE).unwrap();
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x8a, 0x622c_0002, 0x0003_0000],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0007, 0xc],
            &[0xc006_7600, 0xc, 0x42, 0x11, 0, 0, 0x81, 0x22],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc001_6900, 0x1b6, 1],
            &[0xc002_6900, 0x1c4, 0, 4],
            &[0xc002_6900, 0x8e, 0xf, 0xf],
            &[0xc001_6900, 0x390, 0x11],
            &[0xc001_6900, 0x32b, 0], // CB1_INFO disabled
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "{packet:x?}"
            );
        }
        assert!(stream.dw.ends_with(&[0xc001_2d00, 3, 2]));
        assert!(encode_draw(0x1000, 0x2000, user_data, &[], program, SIDE).is_err());
        assert!(encode_draw(0x1000, 0x2000, user_data, &[target; 2], program, SIDE).is_err());
    }

    #[test]
    fn material_fullscreen_packets_accept_only_measured_large_single_targets() {
        let program = ngg::Program::GuestMaterial;
        let full = [(0x1100_0100_0000, 0x100_0000)];
        let encode = |targets: &[_], program, side| {
            encode_draw(0x1000, 0x2000, [0; 6], targets, program, side)
        };
        let stream = encode(&full, program, 2048).unwrap();
        assert!(
            stream
                .dw
                .windows(4)
                .any(|p| p == [0xc002_6900, 0xc, 0, 0x0800_0800])
        );
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_6900, 0x3b0, 0x01ff_c7ff])
        );
        assert!(stream.dw.ends_with(&[0xc001_2d00, 3, 2]));
        assert!(encode(&full, program, SIDE).is_err());
        assert!(encode(&[(full[0].0, 0x100_0000 - 4096)], program, 2048).is_err());
        assert!(encode(&full, ngg::Program::GuestMrt, 2048).is_err());
    }

    #[test]
    fn material_pair_binds_dense_srgb_and_unorm_outputs() {
        let targets = [
            (0x11_0100_0000, TARGET_BYTES),
            (0x22_0200_0000, TARGET_BYTES),
        ];
        let program = ngg::Program::GuestMaterialMrt2;
        let users = [0x100, 0x12, 0, 0, 0x200, 0x23];
        let stream = encode_draw(0x1000, 0x2000, users, &targets, program, SIDE).unwrap();
        for packet in [
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0007, 0xc][..],
            &[0xc006_7600, 0xc, 0x100, 0x12, 0, 0, 0x200, 0x23],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc002_6900, 0x1c4, 0, 0x44],
            &[0xc002_6900, 0x8e, 0xff, 0xff],
            &[0xc003_6900, 0x1d5, 0x55, 0x66, 0],
            &[0xc00b_6900, 0x318, 0x1101_0000, 0, 0, 0, 0x0002_8628],
            &[0xc00b_6900, 0x327, 0x2202_0000, 0, 0, 0, 0x0002_8028],
            &[0xc001_6900, 0x33a, 0], // CB_COLOR2_INFO disabled
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(stream.dw.ends_with(&[0xc001_2d00, 3, 2]));
        assert!(encode_draw(0x1000, 0x2000, users, &targets[..1], program, SIDE).is_err());
        assert!(encode_draw(0x1000, 0x2000, users, &targets, program, 2048).is_err());
    }

    #[test]
    fn mrt_rejects_overlapping_and_invalid_gpu_ranges() {
        let buffers = [
            (0x1000, 0x1000),
            (0x2000, 0x1000),
            (0x4000, 0x1000),
            (0x8000, 0x1000),
            (0x9000, 0x1000),
        ];
        assert!(validate_disjoint(&buffers, [(0xb000, 0x1000)]).is_ok());
        assert!(validate_disjoint(&buffers, [(0x7ffc, 8)]).is_err());
        assert!(validate_disjoint(&buffers, [(VA_LIMIT - 4, 8)]).is_err());
        let mut alias = buffers;
        alias[4].0 -= 4;
        assert!(validate_disjoint(&alias, []).is_err());
    }
}
