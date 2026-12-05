//! Native indexed triangle transport for the measured three-MRT world profiles.

use super::{
    NativeDepthStencil, NativeWorldColorTargets, ShaderPair, WorldMrtRaster, color_formats,
    emit_raster, layout, ngg, ngg_mrt, triangle_state,
};
use crate::amdgpu::{Buffer, Context, Device};
use crate::pm4::{IndexType, Stream};
use std::time::Duration;

const INPUTS: [u32; 9] = [0, 1, 2, 3, 4, 5, 6, 0x407, 0x408];

#[derive(Clone, Copy)]
pub enum IndexedWorldProfile {
    Gs2897PsB591,
    Gs7756Ps390e,
}

impl IndexedWorldProfile {
    const fn counts(self) -> (u32, u32) {
        match self {
            Self::Gs2897PsB591 => (48, 3),
            Self::Gs7756Ps390e => (6, 7),
        }
    }

    const fn vgprs(self) -> (u32, u32) {
        match self {
            Self::Gs2897PsB591 => (81, 37),
            Self::Gs7756Ps390e => (88, 28),
        }
    }

    fn arguments(self, args: [u32; 5]) -> Result<(u32, u32), String> {
        let (indices, max_instances) = self.counts();
        let instances = args[1];
        if !(1..=max_instances).contains(&instances) || args != [indices, instances, 0, 0, 0] {
            return Err("indexed world arguments differ from the measured bounds".into());
        }
        Ok((indices, instances))
    }
}

pub struct NggIndexedWorldDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub gs_sgprs: [u32; 8],
    pub ps_sgprs: [u32; 8],
    pub inputs: &'a [&'a Buffer<'d>],
    pub index: &'a Buffer<'d>,
    pub arguments: [u32; 5],
    pub colors: &'a NativeWorldColorTargets<'d, 3>,
    pub depth_stencil: &'a NativeDepthStencil<'d>,
}

/// Uses the audited raster and the exact ordered index/instance draw counts.
///
/// # Safety
/// The shaders must be the authenticated native code for this pair. The caller
/// must prove each indexed instance, resource row, image and sampler access
/// against the same immutable resource BOs and provide complete private planes.
pub unsafe fn draw_ngg_indexed_world(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedWorldDraw<'_, '_>,
    profile: IndexedWorldProfile,
) -> Result<Duration, String> {
    let (indices, instances) = profile.arguments(draw.arguments)?;
    if draw.inputs.is_empty() || context.query_reset_flags()? != 0 {
        return Err("indexed world needs checked inputs and a healthy graphics context".into());
    }
    let gs = ngg::shader_base(draw.geometry)?;
    let ps = ngg::shader_base(draw.pixel)?;
    let colors = draw.colors.planes.each_ref().map(|bo| (bo.va, bo.size));
    let depth = draw.depth_stencil.buffers();
    let mut private = vec![(gs, draw.geometry.size), (ps, draw.pixel.size)];
    private.extend(colors);
    private.extend(depth.map(|bo| (bo.va, bo.size)));
    ngg_mrt::validate_disjoint(
        &private,
        std::iter::once(draw.index)
            .chain(draw.inputs.iter().copied())
            .map(|bo| (bo.va, bo.size)),
    )?;

    let mut stream = encode_setup(gs, ps, draw.gs_sgprs, draw.ps_sgprs, colors, profile)?;
    draw.depth_stencil.bind(&mut stream, true);
    stream.set_context(0x02800c, &[0x40]); // Preserve C94D-style DB_RENDER_OVERRIDE.
    stream.draw_indexed_triangles_instanced(
        draw.index,
        0,
        indices,
        indices,
        instances,
        IndexType::U16,
    )?;
    stream.dw.extend([0xc000_4600, 0x2c]); // FLUSH_AND_INV_DB_META.
    let mut buffers = vec![draw.geometry, draw.pixel, draw.index];
    buffers.extend(&draw.colors.planes);
    buffers.extend(depth);
    buffers.extend_from_slice(draw.inputs);
    ngg::submit_color(device, context, stream, &buffers)
}

fn encode_setup(
    gs: u64,
    ps: u64,
    gs_sgprs: [u32; 8],
    ps_sgprs: [u32; 8],
    colors: [(u64, u64); 3],
    profile: IndexedWorldProfile,
) -> Result<Stream, String> {
    let (gs_vgprs, ps_vgprs) = profile.vgprs();
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    stream.set_sh(0x0c8, &[(gs >> 8) as u32, (gs >> 40) as u32]);
    stream.set_sh(
        0x08a,
        &[0x622c_0000 | (gs_vgprs.div_ceil(4) - 1), 0x0003_0010],
    );
    stream.set_sh_indexed(0x087, 3, 0x003f_ffff);
    stream.set_sh_indexed(0x081, 3, 0x0000_ffff);
    stream.set_sh(0x08c, &gs_sgprs);
    stream.set_sh(
        0x008,
        &[
            (ps >> 8) as u32,
            (ps >> 40) as u32,
            0x022c_0000 | (ps_vgprs.div_ceil(4) - 1),
            0x10,
        ],
    );
    stream.set_sh(0x00c, &ps_sgprs);

    stream.set_context(0x028644, &INPUTS);
    stream.set_context(0x0286c4, &[0x10]);
    stream.set_context(0x0286cc, &[0x2302, 0x2302]);
    stream.set_context(0x0286d8, &[9]);
    stream.set_context(0x0286e0, &[0x0101_0000]);
    stream.set_context(0x028708, &[1, 4, 1, 0x444]); // Index, position, MRTZ and color.
    stream.set_context(0x0287fc, &[64]);
    stream.set_context(0x02881c, &[0]);
    stream.set_context(0x028a44, &[0x1002_0040]);
    stream.set_context(0x028a6c, &[2]);
    stream.set_context(0x028a98, &[0]);
    stream.set_context(0x028aac, &[4]);
    stream.set_context(0x028b38, &[0]);
    stream.set_context(0x028b4c, &[1]);
    // Use the already verified Linux indexed passthrough enable and wave size.
    stream.set_context(0x028b54, &[0x0201_2010]);
    stream.set_context(0x028b90, &[0]);
    stream.set_uconfig(0x030928, &[0, 0]);
    stream.set_uconfig(0x03096c, &[0x8040]);
    stream.set_uconfig(0x030980, &[0x7fe]);
    stream.set_uconfig(0x030988, &[0]);

    // C94D has the same target formats, depth export, D32/S8 tests and blending.
    emit_raster(
        &mut stream,
        WorldMrtRaster {
            stencil_reference: 3,
            sample_masks: [u32::MAX; 2],
        },
        ShaderPair::IndirectDd03C94d,
    );
    for (slot, (&format, (address, bytes))) in color_formats(3)?.iter().zip(colors).enumerate() {
        layout(format)?.bind_at(&mut stream, slot as u32, address, bytes)?;
    }
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::WORLD_MRT_COLOR_BYTES;

    #[test]
    fn indexed_world_packets_preserve_mrtz_samples_and_original_instance_count() {
        for (profile, args, gs_rsrc1, ps_rsrc1) in [
            (
                IndexedWorldProfile::Gs2897PsB591,
                [48, 3, 0, 0, 0],
                0x622c_0014,
                0x022c_0009,
            ),
            (
                IndexedWorldProfile::Gs7756Ps390e,
                [6, 7, 0, 0, 0],
                0x622c_0015,
                0x022c_0006,
            ),
        ] {
            let (indices, instances) = profile.arguments(args).unwrap();
            let targets = [0x1000_0000, 0x1100_0000, 0x1200_0000]
                .map(|va| (va, WORLD_MRT_COLOR_BYTES as u64));
            let mut pm4 = encode_setup(0x10000, 0x20000, [0; 8], [0; 8], targets, profile).unwrap();
            pm4.draw_indexed_at_instances(0x30000, indices, indices, instances, IndexType::U16)
                .unwrap();
            assert!(
                pm4.dw
                    .windows(4)
                    .any(|packet| packet == [0xc002_7600, 0x8a, gs_rsrc1, 0x0003_0010])
            );
            assert!(
                pm4.dw
                    .windows(6)
                    .any(|packet| packet == [0xc004_7600, 8, 0x200, 0, ps_rsrc1, 0x10])
            );
            assert!(
                pm4.dw
                    .windows(6)
                    .any(|packet| packet == [0xc004_6900, 0x1c2, 1, 4, 1, 0x444])
            );
            assert!(
                pm4.dw
                    .windows(4)
                    .any(|packet| packet == [0xc002_6900, 0x1b3, 0x2302, 0x2302])
            );
            assert!(
                pm4.dw
                    .windows(6)
                    .any(|packet| packet == [0xc004_6900, 0x200, 0x700767, 0, 0xcc0010, 0x2061])
            );
            assert!(
                pm4.dw
                    .windows(3)
                    .any(|packet| packet == [0xc001_6900, 0x2f8, 0])
            );
            assert!(
                pm4.dw
                    .windows(4)
                    .any(|packet| packet == [0xc002_6900, 0x30e, u32::MAX, u32::MAX])
            );
            assert!(pm4.dw.ends_with(&[
                0xc000_2f00,
                instances,
                0xc004_2700,
                indices,
                0x30000,
                0,
                indices,
                0
            ]));
            assert!(
                profile
                    .arguments([indices, instances + 1, 0, 0, 0])
                    .is_err()
            );
            for unsupported in [
                [indices, 0, 0, 0, 0],
                [indices, 1, 1, 0, 0],
                [indices, 1, 0, 1, 0],
                [indices, 1, 0, 0, 1],
            ] {
                assert!(profile.arguments(unsupported).is_err());
            }
        }
    }

    #[test]
    #[ignore = "controlled fixture requires an explicitly assigned Raphael render node"]
    fn indexed_world_controlled_radeon_ancillary_and_instance_probe() -> Result<(), String> {
        use crate::amdgpu::DOMAIN_GTT;
        use crate::gfx::{DEPTH_STENCIL_PIXELS, WORLD_MRT_COLOR_BYTES};

        let path = std::env::var("NEO_INDEXED_PROBE_RENDER_NODE").map_err(
            |_| "set NEO_INDEXED_PROBE_RENDER_NODE after externally checking GPU exclusivity",
        )?;
        let device = Device::open(&path)?;
        assert_eq!(device.info()?.device_id, 0x164e);
        let context = device.context()?;
        let gs = device.alloc_initialized(
            include_bytes!(concat!(env!("OUT_DIR"), "/indexed_world_probe_gs.bin")),
            DOMAIN_GTT,
        )?;
        let ps = device.alloc_initialized(
            include_bytes!(concat!(env!("OUT_DIR"), "/indexed_world_probe_ps.bin")),
            DOMAIN_GTT,
        )?;
        let scratch = device.alloc(4096, DOMAIN_GTT)?;
        let zero_color = vec![0; WORLD_MRT_COLOR_BYTES];
        let zero_stencil = vec![0; DEPTH_STENCIL_PIXELS];

        for (profile, args) in [
            (IndexedWorldProfile::Gs2897PsB591, [48u32, 3, 0, 0, 0]),
            (IndexedWorldProfile::Gs7756Ps390e, [6u32, 7, 0, 0, 0]),
        ] {
            let mut colors = NativeWorldColorTargets::upload(&device, [&zero_color; 3])?;
            let mut depth = NativeDepthStencil::upload(&device, &zero_color, &zero_stencil)?;
            let bytes: Vec<_> = [0u16, 1, 2]
                .iter()
                .cycle()
                .take(args[0] as usize)
                .flat_map(|&index| index.to_le_bytes())
                .collect();
            let index = device.alloc_initialized(&bytes, DOMAIN_GTT)?;
            // Both diagnostic shaders are self-contained. Their only data-dependent
            // reads are the verified native vertex, instance and PS ancillary inputs.
            unsafe {
                draw_ngg_indexed_world(
                    &device,
                    &context,
                    &NggIndexedWorldDraw {
                        geometry: &gs,
                        pixel: &ps,
                        gs_sgprs: [0; 8],
                        ps_sgprs: [0; 8],
                        inputs: &[&scratch],
                        index: &index,
                        arguments: args,
                        colors: &colors,
                        depth_stencil: &depth,
                    },
                    profile,
                )?;
            }
            let [cb0, cb1, cb2] = colors.readback()?;
            let completed = depth.readback()?;
            let mut covered = 0;
            let mut helper_pixels = 0;
            let mut instances = [0usize; 7];
            for (p, color) in cb0.chunks_exact(4).enumerate() {
                let z = &completed.z32[p * 4..p * 4 + 4];
                if color[3] == 0 {
                    assert_eq!(z, &[0; 4]);
                    continue;
                }
                let x = p % 2560;
                assert!((320..320 + 7 * 256).contains(&x));
                instances[(x - 320) / 256] += 1;
                assert_eq!([color[0], color[2], color[3]], [0, 0, 255]);
                helper_pixels += usize::from(color[1] != 0);
                assert_eq!(&cb1[p * 4..p * 4 + 4], &[255; 4]);
                assert_eq!(&cb2[p * 4..p * 4 + 4], &[0x00, 0x3c, 0x00, 0x3c]);
                assert_eq!(z, &0.5f32.to_le_bytes());
                covered += 1;
            }
            assert!(covered > 0 && helper_pixels > 0);
            assert!(instances[..args[1] as usize].iter().all(|&count| count > 0));
            assert!(
                instances[args[1] as usize..]
                    .iter()
                    .all(|&count| count == 0)
            );
            println!(
                "controlled indexed args {args:?}: {covered} pixels with {helper_pixels} WQM helper pixels and zero ancillary adjustment, per instance {instances:?}"
            );
        }
        assert_eq!(context.query_reset_flags()?, 0);
        Ok(())
    }
}
