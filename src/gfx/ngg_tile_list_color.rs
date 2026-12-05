use super::depth_stencil::{
    DEPTH_STENCIL_EXTENT, NativeDepthStencil, guarded_payload, guarded_plane,
};
use super::{ColorTargetFormat, LinearColorTarget, ngg, triangle_state};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use crate::guest_tile_list_color::{
    Inputs, MATRIX_OFFSET, PLANE_BYTES, Plan, SCALAR_BYTES, STENCIL_ATTRIBUTE_WORDS,
    STENCIL_VERTEX_STRIDE, StencilPlan,
};
use crate::pm4::Stream;

const RAW_BUFFER_WORD3: u32 = 0x3101_6fac;

/// Execute the authenticated original draw against expanded 2560x1440 planes.
/// Return tightly packed RG16_FLOAT after the native fence. Both input depth
/// planes are tightly packed logical pixels and are read-only for this draw.
pub fn draw_ngg_tile_list_color(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
    rg16f: &[u8],
    z32: &[u8],
    s8: &[u8],
) -> Result<Vec<u8>, String> {
    if rg16f.len() != PLANE_BYTES {
        return Err("tile-list color requires a complete logical RG16_FLOAT plane".into());
    }
    if context.query_reset_flags()? != 0 {
        return Err("preexisting tile-list graphics context reset".into());
    }

    let mut depth = NativeDepthStencil::upload(device, z32, s8)?;
    let [width, height] = DEPTH_STENCIL_EXTENT;
    let layout = LinearColorTarget::new(width, height, ColorTargetFormat::Rg16Float)?;
    let mut color = guarded_plane(device, PLANE_BYTES, 256)?;
    color.try_bytes()?[..PLANE_BYTES].copy_from_slice(rg16f);
    let gs = private_words(device, &plan.geometry)?;
    let ps = private_words(device, &plan.pixel)?;

    let [local, scalars, matrix] = upload_local(device, &plan.inputs)?;
    let local_pointer = pointer(&local, "tile-list local", 8, 24)?;
    let mut stream = encode_state(
        ngg::shader_base(&gs)?,
        ngg::shader_base(&ps)?,
        local_pointer,
        plan.scissor_band,
    );
    layout.bind(&mut stream, &color)?;
    depth.bind(&mut stream, false);
    encode_readonly_depth(&mut stream);
    stream.draw_triangles(3)?;
    stream.dw.extend([0xc000_4600, 0x2c]); // DB metadata before CB/DB data writeback
    let [z, stencil] = depth.buffers();
    ngg::submit_color(
        device,
        context,
        stream,
        &[&gs, &ps, &local, &scalars, &matrix, &color, z, stencil],
    )?;

    let readback = depth.readback()?;
    if readback.z32 != z32 || readback.s8 != s8 {
        return Err("tile-list color modified its read-only depth or stencil plane".into());
    }
    Ok(guarded_payload(color.try_bytes()?, PLANE_BYTES)?.to_vec())
}

/// Execute the authenticated stencil rectlist against expanded 2560x1440
/// planes. Return complete, fenced logical stencil. The color attachment is
/// private because the original masks disable all color writes.
pub fn draw_ngg_tile_list_stencil(
    device: &Device,
    context: &Context<'_>,
    plan: &StencilPlan,
    z32: &[u8],
    s8: &[u8],
) -> Result<Vec<u8>, String> {
    if context.query_reset_flags()? != 0 {
        return Err("preexisting tile-list graphics context reset".into());
    }
    let mut depth = NativeDepthStencil::upload(device, z32, s8)?;
    let [width, height] = DEPTH_STENCIL_EXTENT;
    let layout = LinearColorTarget::new(width, height, ColorTargetFormat::Rg16Float)?;
    let mut color = guarded_plane(device, PLANE_BYTES, 256)?;
    const COLOR_SENTINEL: u8 = 0x39;
    color.try_bytes()?[..PLANE_BYTES].fill(COLOR_SENTINEL);
    let gs = private_words(device, &plan.geometry)?;
    let ps = private_words(device, &plan.pixel)?;
    let attributes = private_words(device, &STENCIL_ATTRIBUTE_WORDS)?;
    let mut vertices = device.alloc(4096, DOMAIN_GTT)?;
    vertices.try_bytes()?[..plan.vertices.len()].copy_from_slice(&plan.vertices);
    let [vertex_lo, vertex_hi] = pointer(
        &vertices,
        "tile-list stencil vertices",
        16,
        plan.records as usize * STENCIL_VERTEX_STRIDE,
    )?;
    let descriptors = private_words(
        device,
        &[
            vertex_lo,
            vertex_hi | (STENCIL_VERTEX_STRIDE as u32) << 16,
            plan.records,
            0x5204,
        ],
    )?;
    let [local, scalars, matrix] = upload_local(device, &plan.inputs)?;
    let [gs0, gs1] = pointer(&descriptors, "tile-list stencil V#", 16, 16)?;
    let [gs2, gs3] = pointer(&attributes, "tile-list stencil attributes", 8, 12)?;
    let [ps2, ps3] = pointer(&local, "tile-list stencil pixel root", 8, 24)?;
    let gs_addr = ngg::shader_base(&gs)?;
    let ps_addr = ngg::shader_base(&ps)?;
    let program = ngg::Program::GuestRectangle(ngg::RectangleCull::None);
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs_addr);
    ngg::acquire_memory(&mut stream);
    ngg::emit_shaders(
        &mut stream,
        gs_addr,
        ps_addr,
        [gs0, gs1, gs2, gs3, 0, 0, 0, 0],
        &[0, 0, ps2, ps3],
        program,
    );
    stream.set_sh(0x00a, &[0x022c_0002]); // translated PS7913 uses nine VGPRs
    ngg::emit_raster_for_extent(&mut stream, DEPTH_STENCIL_EXTENT, program);
    encode_raster_overrides(&mut stream, plan.scissor_band, 0);
    stream.set_context(0x028238, &[0, 0]); // both color masks disabled
    stream.set_context(0x028754, &[0, 0, 0]); // no RG16 downconvert
    layout.bind(&mut stream, &color)?;
    depth.bind(&mut stream, true);
    stream.set_context(0x02842c, &[0x0003_0030, 0x0110_00ef, 0x0100_00ef]);
    stream.set_context(0x028800, &[0x0070_0711]); // ALWAYS/ReplaceTest, bit 4 only
    stream.draw_rectangle();
    stream.dw.extend([0xc000_4600, 0x2c]);
    let [z, stencil] = depth.buffers();
    ngg::submit_color(
        device,
        context,
        stream,
        &[
            &gs,
            &ps,
            &local,
            &scalars,
            &matrix,
            &attributes,
            &descriptors,
            &vertices,
            &color,
            z,
            stencil,
        ],
    )?;

    let readback = depth.readback()?;
    if readback.z32 != z32
        || guarded_payload(color.try_bytes()?, PLANE_BYTES)?
            .iter()
            .any(|&value| value != COLOR_SENTINEL)
    {
        return Err("tile-list stencil modified disabled depth or color planes".into());
    }
    let scissor_rows = plan.scissor_band..height - plan.scissor_band;
    for (y, (before, after)) in s8
        .chunks_exact(width as usize)
        .zip(readback.s8.chunks_exact(width as usize))
        .enumerate()
    {
        if before != after
            && (!scissor_rows.contains(&(y as u32))
                || before
                    .iter()
                    .zip(after)
                    .any(|(old, new)| old != new && old & !0x10 != *new))
        {
            return Err(format!(
                "tile-list stencil wrote outside its mask or scissor at row {y}"
            ));
        }
    }
    Ok(readback.s8)
}

fn private_words<'d>(device: &'d Device, words: &[u32]) -> Result<Buffer<'d>, String> {
    let mut buffer = device.alloc(4096, DOMAIN_GTT)?;
    buffer.try_dwords()?[..words.len()].copy_from_slice(words);
    Ok(buffer)
}

fn upload_local<'d>(device: &'d Device, inputs: &Inputs) -> Result<[Buffer<'d>; 3], String> {
    let mut scalars = device.alloc(4096, DOMAIN_GTT)?;
    scalars.try_bytes()?[..SCALAR_BYTES].copy_from_slice(&inputs.scalars);
    let mut matrix = device.alloc(4096, DOMAIN_GTT)?;
    let matrix_end = MATRIX_OFFSET + inputs.matrix.len();
    matrix.try_bytes()?[MATRIX_OFFSET..matrix_end].copy_from_slice(&inputs.matrix);
    let [scalar_lo, scalar_hi] = pointer(&scalars, "tile-list scalars", 4, SCALAR_BYTES)?;
    let [matrix_lo, matrix_hi] = pointer(&matrix, "tile-list matrix", 4, matrix_end)?;
    let local = private_words(
        device,
        &[
            scalar_lo,
            scalar_hi,
            SCALAR_BYTES as u32,
            RAW_BUFFER_WORD3,
            matrix_lo,
            matrix_hi,
        ],
    )?;
    Ok([local, scalars, matrix])
}

fn pointer(buffer: &Buffer<'_>, name: &str, align: u64, bytes: usize) -> Result<[u32; 2], String> {
    let bytes = bytes as u64;
    ngg::NggDataRange {
        buffer,
        offset: 0,
        bytes,
    }
    .pointer(name, align, bytes)
}

fn encode_state(gs: u64, ps: u64, [lo, hi]: [u32; 2], scissor_band: u32) -> Stream {
    let mut stream = Stream::default();
    let program = ngg::Program::GuestProcedural {
        ps_vgprs: 9,
        color_exports: 4,
        shader_mask: 3,
    };
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    ngg::emit_shaders(
        &mut stream,
        gs,
        ps,
        [0, 0, lo, hi, 0, 0, 0, 0],
        &[0, 0, lo, hi],
        program,
    );
    ngg::emit_raster_for_extent(&mut stream, DEPTH_STENCIL_EXTENT, program);
    stream.set_context(0x0286c4, &[0]); // exactly one PARAM export
    encode_raster_overrides(&mut stream, scissor_band, 0x10);
    stream
}

fn encode_raster_overrides(stream: &mut Stream, scissor_band: u32, db_shader_control: u32) {
    // Measured at +0x65 of game-baseline/pm4/1126_5740_buffer_ci.log and its
    // siblings. Use native NGG grouping and private attachment encodings.
    let [width, height] = DEPTH_STENCIL_EXTENT;
    let scissor = [
        0x8000_0000 | scissor_band << 16,
        (height - scissor_band) << 16 | width,
    ];
    stream.set_context(0x028234, &[0x002c_0050]); // hardware screen offset
    stream.set_context(0x028240, &scissor); // generic scissor
    stream.set_context(0x0286cc, &[0x302, 0x302]); // perspective interpolation and POS_X/Y
    stream.set_context(0x028780, &[0x2001_0001; 8]); // replacement blending
    stream.set_context(
        0x02880c,
        &[db_shader_control, 0x0008_0000, 0x0100_0248, 0x43f],
    );
    stream.set_context(0x028b7c, &[0; 5]); // zero polygon offset
    stream.set_context(
        0x028be8,
        &[0x4231_f49e, 0x3f80_0000, 0x41c4_cccb, 0x3f80_0000],
    );
    stream.set_context(0x028c4c, &[0x0000_6000]); // conservative rasterization
}

fn encode_readonly_depth(stream: &mut Stream) {
    // The native plane binder programs uncompressed D32/S8 surfaces.
    stream.set_context(0x028020, &[0, 1.0f32.to_bits(), 7, 0]); // bounds and clear values
    stream.set_context(0x02842c, &[0, 0x0100_0707, 0x0100_0007]); // KEEP and stencil reference/masks
    stream.set_context(0x028800, &[0x0020_0263]); // GEQUAL Z and EQUAL S8, both read-only
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrestricted_guest_scissor_uses_full_target() {
        let mut stream = Stream::default();
        encode_raster_overrides(&mut stream, 0, 0x10);
        assert!(
            stream
                .dw
                .windows(4)
                .any(|words| words == [0xc002_6900, 0x90, 0x8000_0000, 0x05a0_0a00])
        );
    }

    #[test]
    fn emits_observed_scissor_and_read_only_depth_controls() {
        let mut stream = encode_state(0x1000_0000, 0x1000_1000, [0x1000_2000, 0], 14);
        encode_readonly_depth(&mut stream);
        stream.draw_triangles(3).unwrap();
        for packet in [
            &[0xc002_6900, 0x90, 0x800e_0000, 0x0592_0a00][..],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc003_6900, 0x10b, 0, 0x0100_0707, 0x0100_0007],
            &[0xc001_6900, 0x200, 0x0020_0263],
            &[0xc001_2d00, 3, 2],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet));
        }
    }
}
