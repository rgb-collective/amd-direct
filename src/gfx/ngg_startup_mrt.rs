//! Exact passthrough NGG startup draw into three 1320×1320 RGBA8 planes.

use super::{
    LinearRgba8Target, depth_stencil::guarded_payload, depth_stencil::guarded_plane, graphics_ring,
    ngg, triangle_state,
};
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::guest_mrt_shader::matches_shader;
use crate::{isa::rdna2, pm4::Stream};

pub const STARTUP_MRT_SIDE: u32 = 1320;
pub const STARTUP_MRT_PLANE_BYTES: usize =
    STARTUP_MRT_SIDE as usize * STARTUP_MRT_SIDE as usize * 4;
pub const STARTUP_MRT_GS_DWORDS: usize = 100;
pub const STARTUP_MRT_PS_DWORDS: usize = 16;
pub const STARTUP_MRT_VERTEX_BYTES: usize = 112;

const GS_SHA256: [u8; 32] = [
    0x68, 0xfb, 0x35, 0x0f, 0x2f, 0x77, 0x05, 0x63, 0xf3, 0xf2, 0x8b, 0xd6, 0x4f, 0xf8, 0x63, 0x47,
    0x5f, 0x0c, 0xad, 0x68, 0xfd, 0xa1, 0x6a, 0x60, 0x0d, 0x77, 0xcf, 0xc3, 0xce, 0xb7, 0x7f, 0x5a,
];
const PS_SHA256: [u8; 32] = [
    0x9a, 0x50, 0x80, 0x39, 0xb2, 0xbf, 0x59, 0xe8, 0x49, 0x38, 0xbc, 0xa1, 0xc4, 0x36, 0xca, 0x2e,
    0x03, 0x97, 0xf2, 0xaa, 0xce, 0xd3, 0xcf, 0xce, 0xfe, 0x67, 0x94, 0xfb, 0x8a, 0x0b, 0x4d, 0x4f,
];
const PIXEL: [u8; 4] = [0xff, 0x00, 0xff, 0xff];
const POISON: u8 = 0xa5;
const POSITIONS: [[f32; 3]; 3] = [[-1.0, 1.0, 1.0], [-1.0, -3.0, 1.0], [3.0, 1.0, 1.0]];
const COLOR: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// Original guest programs and the complete compact position/color stream.
pub struct NggStartupMrtDraw<'a> {
    pub geometry: &'a [u32],
    pub pixel: &'a [u32],
    pub vertex_data: &'a [u8],
}

fn word(data: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(data[index * 4..index * 4 + 4].try_into().unwrap())
}

fn validate_vertices(vertices: &[u8]) -> Result<(), String> {
    if vertices.len() != STARTUP_MRT_VERTEX_BYTES
        || [word(vertices, 0), word(vertices, 3)] != [0x8e3, 0xee4]
    {
        return Err("startup MRT requires the captured 3×28-byte position/color layout".into());
    }
    for (index, positions) in POSITIONS.into_iter().enumerate() {
        let offset = 4 + index * 7;
        for (i, value) in positions.into_iter().chain(COLOR).enumerate() {
            if word(vertices, offset + i) != value.to_bits() {
                return Err(
                    "startup MRT requires the captured fullscreen geometry and color".into(),
                );
            }
        }
    }
    Ok(())
}

/// Verify the exact captured shaders and full-target geometry without opening a device.
pub fn validate_startup_mrt(draw: &NggStartupMrtDraw<'_>) -> Result<(), String> {
    if !matches_shader(draw.geometry, STARTUP_MRT_GS_DWORDS, GS_SHA256)
        || !matches_shader(draw.pixel, STARTUP_MRT_PS_DWORDS, PS_SHA256)
    {
        return Err("startup MRT shader pair differs from the authenticated capture".into());
    }
    validate_vertices(draw.vertex_data)
}

fn upload_program<'d>(
    device: &'d Device,
    code: &[u32],
    expected_dwords: usize,
    expected_vgprs: u32,
    expected_branches: usize,
) -> Result<Buffer<'d>, String> {
    let native = rdna2::lower(code)?;
    rdna2::verify(code, &native)?;
    if (native.code.len(), native.vgprs, native.branches)
        != (expected_dwords, expected_vgprs, expected_branches)
        || native.mads != 0
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
    {
        return Err("startup MRT lowering differs from its audited native code".into());
    }
    let mut buffer = device.alloc(4096, DOMAIN_GTT)?;
    buffer.try_dwords()?[..native.code.len()].copy_from_slice(&native.code);
    Ok(buffer)
}

fn encode_draw(
    gs: u64,
    ps: u64,
    user_data: [u32; 2],
    layout: &LinearRgba8Target,
    targets: [(u64, u64); 3],
) -> Result<Stream, String> {
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    let program = ngg::Program::GuestAlloc;
    ngg::emit_shaders(
        &mut stream,
        gs,
        ps,
        [user_data[0], user_data[1], 0, 0, 0, 0, 0, 0],
        &user_data,
        program,
    );
    ngg::emit_raster_for_extent(&mut stream, layout.extent(), program);
    stream.set_context(0x028234, &[0x0028_0028, 0x0fff, 0xffff]); // Screen offset and color masks.
    stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // Generic scissor.
    stream.set_context(0x028714, &[0x4444]); // Four FP16_ABGR exports, only MRT0–2 write memory.
    stream.set_context(0x028754, &[0x555, 0x666, 0]); // Standard RGBA8 downconvert.
    stream.set_context(0x028780, &[0x2001_0001; 8]); // Blend disabled.
    stream.set_context(0x028810, &[0x0c08_0000, 0x0100_0248]); // Captured fullscreen clipping.
    stream.set_context(
        0x028be8,
        &[0x4242_7903, 0x3f80_0000, 0x4242_7903, 0x3f80_0000],
    );
    stream.set_context(0x028c4c, &[0x6000]); // No conservative rasterization.
    for (index, (address, bytes)) in targets.into_iter().enumerate() {
        layout.bind_at(&mut stream, index as u32, address, bytes)?;
    }
    stream.draw_triangles(3)?;
    Ok(stream)
}

fn color_plane<'d>(device: &'d Device, layout: &LinearRgba8Target) -> Result<Buffer<'d>, String> {
    let payload = layout.byte_size() as usize;
    let mut target = guarded_plane(device, payload, 256)?;
    target.try_bytes()?[..payload].fill(POISON);
    Ok(target)
}

fn read_plane(layout: &LinearRgba8Target, target: &mut Buffer<'_>) -> Result<Vec<u8>, String> {
    let storage = guarded_payload(target.try_bytes()?, layout.byte_size() as usize)?;
    let mut packed = Vec::with_capacity(STARTUP_MRT_PLANE_BYTES);
    for (y, row) in storage
        .chunks_exact(layout.row_pitch() as usize)
        .enumerate()
    {
        let (pixels, padding) = row.split_at(STARTUP_MRT_SIDE as usize * 4);
        if padding.iter().any(|&byte| byte != POISON) {
            return Err(format!("startup MRT modified native padding on row {y}"));
        }
        if let Some(x) = pixels.chunks_exact(4).position(|value| value != PIXEL) {
            return Err(format!(
                "startup MRT pixel ({x}, {y}) differs from the captured clear"
            ));
        }
        packed.extend_from_slice(pixels);
    }
    Ok(packed)
}

/// Execute the captured draw on Raphael and return three complete packed RGBA8 planes.
/// The fourth export remains masked. Targets stay private until the fence and all guards pass.
pub fn execute_startup_mrt(
    device: &Device,
    draw: &NggStartupMrtDraw<'_>,
) -> Result<[Vec<u8>; 3], String> {
    validate_startup_mrt(draw)?;
    graphics_ring(device)?;
    let layout = LinearRgba8Target::new(STARTUP_MRT_SIDE, STARTUP_MRT_SIDE)?;
    let geometry = upload_program(device, draw.geometry, 116, 9, 2)?;
    let pixel = upload_program(device, draw.pixel, 32, 4, 0)?;
    let vertices = device.alloc_initialized(draw.vertex_data, DOMAIN_GTT)?;
    let users = ngg::packed_vertex_data(
        vertices.va,
        vertices.size,
        0,
        STARTUP_MRT_VERTEX_BYTES as u64,
    )?;
    let mut targets = [
        color_plane(device, &layout)?,
        color_plane(device, &layout)?,
        color_plane(device, &layout)?,
    ];
    let stream = encode_draw(
        ngg::shader_base(&geometry)?,
        ngg::shader_base(&pixel)?,
        users,
        &layout,
        targets.each_ref().map(|target| (target.va, target.size)),
    )?;
    let context = device.context()?;
    let [color0, color1, color2] = &mut targets;
    ngg::submit_color(
        device,
        &context,
        stream,
        &[&geometry, &pixel, &vertices, color0, color1, color2],
    )?;
    Ok([
        read_plane(&layout, color0)?,
        read_plane(&layout, color1)?,
        read_plane(&layout, color2)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_geometry_requires_fullscreen_positions_and_measured_rgba() {
        let mut vertices = [0; STARTUP_MRT_VERTEX_BYTES];
        vertices[..4].copy_from_slice(&0x8e3u32.to_le_bytes());
        vertices[12..16].copy_from_slice(&0xee4u32.to_le_bytes());
        for (row, position) in vertices[16..100].chunks_exact_mut(28).zip(POSITIONS) {
            for (field, value) in row
                .chunks_exact_mut(4)
                .zip(position.into_iter().chain(COLOR))
            {
                field.copy_from_slice(&value.to_le_bytes());
            }
        }
        validate_vertices(&vertices).unwrap();
        vertices[28] ^= 1;
        assert!(validate_vertices(&vertices).is_err());
    }

    #[test]
    fn three_linear_targets_keep_all_four_exports_and_mask_the_last() {
        let layout = LinearRgba8Target::new(STARTUP_MRT_SIDE, STARTUP_MRT_SIDE).unwrap();
        assert_eq!(layout.row_pitch(), 5376);
        assert_eq!(layout.byte_size(), 7_096_320);
        assert_eq!(STARTUP_MRT_PLANE_BYTES, 6_969_600);
        let targets = [0x1000_0000, 0x1100_0000, 0x1200_0000].map(|va| (va, layout.byte_size()));
        let stream = encode_draw(0x10000, 0x20000, [1, 2], &layout, targets).unwrap();
        let context = |address: u32| -> Option<u32> {
            let mut words = stream.dw.as_slice();
            let mut value = None;
            while let Some((&header, rest)) = words.split_first() {
                let size = ((header >> 16) & 0x3fff) as usize + 1;
                let (payload, tail) = rest.split_at(size);
                if (header >> 8) & 0xff == 0x69 {
                    let offset = (address - 0x028000) / 4;
                    if let Some(field) = offset
                        .checked_sub(payload[0])
                        .and_then(|n| payload.get(n as usize + 1))
                    {
                        value = Some(*field);
                    }
                }
                words = tail;
            }
            value
        };
        assert_eq!(context(0x028714), Some(0x4444));
        assert_eq!(context(0x028238), Some(0x0fff));
        assert_eq!(context(0x02823c), Some(0xffff));
        for (slot, (va, _)) in targets.into_iter().enumerate() {
            assert_eq!(
                context(0x028c60 + 0x3c * slot as u32),
                Some((va >> 8) as u32)
            );
            assert_eq!(context(0x028c70 + 0x3c * slot as u32), Some(0x28028));
            assert_eq!(context(0x028ec0 + 4 * slot as u32), Some(0x014f_c527));
        }
        assert_eq!(context(0x028d24), Some(0));
    }
}
