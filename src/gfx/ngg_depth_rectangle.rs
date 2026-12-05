use super::depth_stencil::{
    DEPTH_STENCIL_EXTENT, DEPTH_STENCIL_PIXELS, NativeDepthStencil, guarded_payload, guarded_plane,
};
use super::ngg::{self, NggDataRange, Program, RectangleCull};
use super::{ColorTargetFormat, LinearColorTarget, triangle_state};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device};
use crate::{isa::rdna2, pm4::Stream};
use sha2::{Digest, Sha256};

pub const DEPTH_RECTANGLE_EXTENT: [u32; 2] = DEPTH_STENCIL_EXTENT;
const WIDTH: usize = DEPTH_RECTANGLE_EXTENT[0] as usize;
const HEIGHT: usize = DEPTH_RECTANGLE_EXTENT[1] as usize;
pub const DEPTH_RECTANGLE_PIXELS: usize = DEPTH_STENCIL_PIXELS;
const PLANE_BYTES: usize = DEPTH_RECTANGLE_PIXELS * 4;
const VERTEX_STRIDE: usize = 24;
const VERTEX_COUNT: usize = 6;
const VERTEX_RECORDS: usize = 0xaa;
const BAND_ROWS: usize = 64;

/// An audited two-rectangle draw with privately relocated shader data.
pub struct DepthRectangle {
    gs: Vec<u32>,
    ps: Vec<u32>,
    vertices: [u8; VERTEX_COUNT * VERTEX_STRIDE],
    constants: [u8; 16],
}

impl DepthRectangle {
    /// Verify the measured programs and the two complete 64-row black letterbox strips.
    pub fn new(
        gs: &[u32],
        ps: &[u32],
        vertices: [u8; VERTEX_COUNT * VERTEX_STRIDE],
        constants: [u8; 16],
    ) -> Result<Self, String> {
        checked_vertices(&vertices, &constants)?;
        let gs = checked_shader(
            gs,
            148,
            "1d19f8d078c12574479a871b6dba3f22d9730d008738ba3dffc87a3d090eb77a",
            12,
        )?;
        let ps = checked_shader(
            ps,
            28,
            "98f45c47f219851a46e9f0edb05ed044d8ee10129e963ded956e0b98ccbfa847",
            8,
        )?;
        Ok(Self {
            gs,
            ps,
            vertices,
            constants,
        })
    }
}

fn checked_shader(
    code: &[u32],
    dwords: usize,
    digest: &str,
    vgprs: u32,
) -> Result<Vec<u32>, String> {
    if code.len() != dwords {
        return Err("unexpected depth rectangle guest shader size".into());
    }
    let mut sha = Sha256::new();
    for word in code {
        sha.update(word.to_le_bytes());
    }
    if format!("{:x}", sha.finalize()) != digest {
        return Err("unsupported depth rectangle guest shader".into());
    }
    let native = rdna2::lower(code)?;
    rdna2::verify(code, &native)?;
    if native.vgprs > vgprs || native.code.len() > 1024 {
        return Err("unsupported depth rectangle native shader allocation".into());
    }
    Ok(native.code)
}

fn checked_vertices(
    vertices: &[u8; VERTEX_COUNT * VERTEX_STRIDE],
    constants: &[u8; 16],
) -> Result<(), String> {
    // The fixed viewport has a Y scale of -720 and bias 720. Both end edges align
    // with integer sample rows, and each primitive has the proven rectangle winding.
    const EDGE: f32 = 1.0 - BAND_ROWS as f32 / (HEIGHT / 2) as f32;
    let positions = [
        [-1.0f32, -EDGE],
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, EDGE],
        [1.0, EDGE],
    ];
    for (vertex, [x, y]) in vertices.chunks_exact(VERTEX_STRIDE).zip(positions) {
        let words = [
            x.to_bits(),
            y.to_bits(),
            1.0f32.to_bits(),
            0xff00_0000,
            0,
            0,
        ];
        if vertex
            .chunks_exact(4)
            .zip(words)
            .any(|(raw, expected)| raw != expected.to_le_bytes())
        {
            return Err("unsupported depth rectangle vertices or strip coverage".into());
        }
    }
    if constants
        .chunks_exact(4)
        .any(|word| word != 1.0f32.to_le_bytes())
    {
        return Err("unsupported depth rectangle PS constants".into());
    }
    Ok(())
}

/// Fenced, tightly packed top-down RG16_FLOAT and D32_FLOAT attachments.
pub struct DepthRectangleOutput {
    pub rg16f: Vec<u8>,
    pub z32: Vec<u8>,
}

/// Execute the depth rectangle on pre-expanded logical data for all three attachments.
/// Each 32-bit plane has four bytes per pixel, S8 has one. Stencil testing and writes
/// are disabled. Guest compression metadata is owned by the caller.
pub fn draw_ngg_depth_rectangle(
    device: &Device,
    context: &Context<'_>,
    draw: &DepthRectangle,
    rg16f: &[u8],
    z32: &[u8],
    s8: &[u8],
) -> Result<DepthRectangleOutput, String> {
    if rg16f.len() != PLANE_BYTES || z32.len() != PLANE_BYTES || s8.len() != DEPTH_RECTANGLE_PIXELS
    {
        return Err("depth rectangle needs complete tightly packed logical attachments".into());
    }
    if context.query_reset_flags()? != 0 {
        return Err("preexisting graphics context reset".into());
    }
    let mut depth = NativeDepthStencil::upload(device, z32, s8)?;
    let [width, height] = DEPTH_RECTANGLE_EXTENT;
    let color_layout = LinearColorTarget::new(width, height, ColorTargetFormat::Rg16Float)?;
    let mut color = guarded_plane(device, PLANE_BYTES, 256)?;
    color.try_bytes()?[..PLANE_BYTES].copy_from_slice(rg16f);

    let mut gs = device.alloc(4096, DOMAIN_GTT)?;
    gs.try_dwords()?[..draw.gs.len()].copy_from_slice(&draw.gs);
    let mut ps = device.alloc(4096, DOMAIN_GTT)?;
    ps.try_dwords()?[..draw.ps.len()].copy_from_slice(&draw.ps);
    let gs_address = ngg::shader_base(&gs)?;
    let ps_address = ngg::shader_base(&ps)?;

    let mut vertices = device.alloc(4096, DOMAIN_GTT)?;
    vertices.try_bytes()?[..draw.vertices.len()].copy_from_slice(&draw.vertices);
    let mut descriptors = device.alloc(4096, DOMAIN_GTT)?;
    let [vertex_lo, vertex_hi] = buffer_pointer(
        &vertices,
        "rectangle vertex records",
        16,
        VERTEX_RECORDS * VERTEX_STRIDE,
    )?;
    // Format overrides are fixed in metadata. Preserve the observed original V# stride,
    // byte offset semantics and flags, with a bounded private backing for all records.
    descriptors.try_dwords()?[..4].copy_from_slice(&[
        vertex_lo,
        vertex_hi | (VERTEX_STRIDE as u32) << 16,
        VERTEX_RECORDS as u32,
        0x5204,
    ]);
    let mut metadata = device.alloc(4096, DOMAIN_GTT)?;
    metadata.try_dwords()?[..3].copy_from_slice(&[0x2540, 0x31c60, 0x42020]);
    let mut constants = device.alloc(4096, DOMAIN_GTT)?;
    constants.try_bytes()?[0x20..0x30].copy_from_slice(&draw.constants);
    let mut ps_root = device.alloc(4096, DOMAIN_GTT)?;
    let [lo, hi] = buffer_pointer(&constants, "rectangle constants", 16, 0x30)?;
    let constants_address = u64::from(lo) | (u64::from(hi) << 32);
    ps_root.try_bytes()?[..8].copy_from_slice(&constants_address.to_le_bytes());

    let [gs0, gs1] = buffer_pointer(&descriptors, "rectangle GS descriptor table", 16, 512)?;
    let [gs2, gs3] = buffer_pointer(&metadata, "rectangle GS metadata", 8, 12)?;
    let ps_data = buffer_pointer(&ps_root, "rectangle PS root", 8, 8)?;
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs_address);
    ngg::acquire_memory(&mut stream);
    let program = Program::GuestRectangle(RectangleCull::Back);
    ngg::emit_shaders(
        &mut stream,
        gs_address,
        ps_address,
        [gs0, gs1, gs2, gs3, 0, 0, 0, 0],
        &ps_data,
        program,
    );
    ngg::emit_raster_for_extent(&mut stream, DEPTH_RECTANGLE_EXTENT, program);
    stream.set_context(0x028754, &[0, 0, 0]); // no SX downconvert on RG16_FLOAT
    color_layout.bind(&mut stream, &color)?;
    depth.bind(&mut stream, false);
    bind_rectangle_depth_state(&mut stream);
    stream.draw_depth_rectangle();
    // DB metadata writeback plus submit_color's CB metadata and common CB/DB data flush.
    stream.dw.extend([0xc000_4600, 0x2c]);
    let [z, stencil] = depth.buffers();
    ngg::submit_color(
        device,
        context,
        stream,
        &[
            &gs,
            &ps,
            &vertices,
            &descriptors,
            &metadata,
            &constants,
            &ps_root,
            &color,
            z,
            stencil,
        ],
    )?;

    let color_after = guarded_payload(color.try_bytes()?, PLANE_BYTES)?.to_vec();
    let depth_after = depth.read_depth()?;
    verify_readback(rg16f, z32, &color_after, &depth_after)?;
    Ok(DepthRectangleOutput {
        rg16f: color_after,
        z32: depth_after,
    })
}

fn buffer_pointer(
    buffer: &Buffer<'_>,
    role: &str,
    align: u64,
    bytes: usize,
) -> Result<[u32; 2], String> {
    NggDataRange {
        buffer,
        offset: 0,
        bytes: bytes as u64,
    }
    .pointer(role, align, bytes as u64)
}

fn verify_readback(
    color_before: &[u8],
    depth_before: &[u8],
    color_after: &[u8],
    depth_after: &[u8],
) -> Result<(), String> {
    for y in 0..HEIGHT {
        let row = y * WIDTH * 4..(y + 1) * WIDTH * 4;
        let valid = if (BAND_ROWS..HEIGHT - BAND_ROWS).contains(&y) {
            color_after[row.clone()] == color_before[row.clone()]
                && depth_after[row.clone()] == depth_before[row]
        } else {
            color_after[row.clone()].iter().all(|&value| value == 0)
                && depth_after[row]
                    .chunks_exact(4)
                    .all(|pixel| pixel == 1f32.to_le_bytes())
        };
        if !valid {
            return Err(format!("depth rectangle readback differs at row {y}"));
        }
    }
    Ok(())
}

fn bind_rectangle_depth_state(stream: &mut Stream) {
    // Depth test GEQUAL and depth writes, stencil and depth shader exports disabled.
    stream.set_context(0x028800, &[0x0070_0766, 0, 0x00cc_0010, 0x10]);
    stream.set_context(0x028b78, &[0x1e9]); // D32_FLOAT polygon-offset format, offset disabled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangle_controls_keep_stencil_disabled_and_emit_six_vertices() {
        let mut stream = Stream::default();
        bind_rectangle_depth_state(&mut stream);
        stream.draw_depth_rectangle();
        assert!(
            stream
                .dw
                .starts_with(&[0xc0046900, 0x200, 0x0070_0766, 0, 0x00cc_0010, 0x10])
        );
        assert!(
            stream
                .dw
                .ends_with(&[0xc0017a00, 0x10000242, 7, 0xc0002f00, 1, 0xc0012d00, 6, 2])
        );
    }
}
