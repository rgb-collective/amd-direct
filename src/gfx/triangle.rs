use crate::amdgpu::{DOMAIN_GTT, Device, Wait};
use crate::gfx::{LinearRgba8Target, TIMEOUT, graphics_ring};
use crate::pm4::{IndexType, Stream};

use super::triangle_state;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;
const BLACK: u32 = 0xff00_0000;
const RED: u32 = 0xff00_00ff;
const VERTICES: [[f32; 2]; 3] = [[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]];

// GFX1036 legacy stages compiled by Mesa ACO for the reference draw. The color export is
// packed FP16 ABGR; the color buffer performs the UNORM conversion.
const PIXEL_SHADER: &[u32] = &[
    0x7e00_02ff,
    0x0000_3c00, // v_mov_b32 v0, 0x3c00
    0x7e02_70bc, // v_bfrev_b32 v1, 60
    0xf800_1c0f,
    0x8080_0100, // exp mrt0 v0, v0, v1, v1 done compr vm
    0xbf81_0000, // s_endpgm
];

// Add vertex ID to base vertex, load xy from the code's own bounds-checked table, export xy01.
const VERTEX_SHADER: &[u32] = &[
    0xbf8f_0003, // s_setprio 3
    0xd747_0000,
    0x020e_0002, // v_add_lshl_u32 v0, s2, v0, 3
    0xbe80_1f00, // s_getpc_b64 s[0:1], points at 0x10
    0xbe82_0398, // s_mov_b32 s2, 24
    0xbe83_03ff,
    0x3101_6fac, // s_mov_b32 s3, descriptor control
    0x8000_ff00,
    0x0000_0048, // s_add_u32 s0, s0, 0x48, points at 0x58
    0xe034_1000,
    0x8000_0000, // buffer_load_dwordx2 v[0:1], v0, s[0:3], 0 offen
    0x7e04_0280, // v_mov_b32 v2, 0
    0x7e06_02f2, // v_mov_b32 v3, 1.0
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xf800_08cf,
    0x0302_0100, // exp pos0 v0, v1, v2, v3 done
    0xbf81_0000, // s_endpgm
];
const VERTEX_CONSTANTS_DWORD: usize = 0x58 / 4;

pub struct SmokeFrame {
    pub width: u32,
    pub height: u32,
    /// Row-major RGBA8 bytes, without row padding.
    pub rgba: Vec<u8>,
}

/// Clears a private linear target, then draws one hardware-rasterized indexed triangle.
/// The draw runs GFX1036 vertex and pixel shaders. It verifies every pixel against the
/// raster coverage and colors of the reference triangle.
pub fn draw_smoke(device: &Device) -> Result<SmokeFrame, String> {
    let ring = graphics_ring(device)?;
    let layout = LinearRgba8Target::new(WIDTH, HEIGHT)?;
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    let mut vertex = device.alloc(4096, DOMAIN_GTT)?;
    let mut indices = device.alloc(4096, DOMAIN_GTT)?;
    pixel.dwords()[..PIXEL_SHADER.len()].copy_from_slice(PIXEL_SHADER);
    vertex.dwords()[..VERTEX_SHADER.len()].copy_from_slice(VERTEX_SHADER);
    let constant_table = vertex.dwords()[VERTEX_CONSTANTS_DWORD..].iter_mut();
    for (word, pos) in constant_table.zip(VERTICES.iter().flatten()) {
        *word = pos.to_bits();
    }
    indices.bytes()[..6].copy_from_slice(&[0, 0, 1, 0, 2, 0]);

    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, vertex.va);
    let pixel_count = WIDTH * HEIGHT;
    // Confirmed WRITE_DATA clears the target BO. The following draw writes through the color
    // block, so acquire/flush the cache before binding the target.
    stream.dw.extend([
        0xc000_3700 | ((pixel_count + 2) << 16),
        0x0010_0500,
        target.va as u32,
        (target.va >> 32) as u32,
    ]);
    stream
        .dw
        .extend(std::iter::repeat_n(BLACK, pixel_count as usize));
    // GFX10.3 ACQUIRE_MEM, full range, GL2 writeback and invalidation.
    stream.dw.extend([
        0xc006_5800,
        0,
        0xffff_ffff,
        0x01ff_ffff,
        0,
        0,
        10,
        0x0000_c3b1,
    ]);
    triangle_state::draw(&mut stream, vertex.va, pixel.va, &layout, &target)?;
    stream.draw_indexed_triangles(&indices, 0, 3, 3, IndexType::U16)?;
    stream.dw.extend([0xc000_4600, 0x2e]); // EVENT_WRITE FLUSH_AND_INV_CB_META
    stream.pad();

    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.dwords()[..stream.dw.len()].copy_from_slice(&stream.dw);
    let context = device.context()?;
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &target, &vertex, &pixel, &indices],
        TIMEOUT,
    )?;
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "GFX draw did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }

    let words = &target.dwords()[..pixel_count as usize];
    for (index, &word) in words.iter().enumerate() {
        let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
        let expected = expected_pixel(x, y);
        if word != expected {
            return Err(format!(
                "GFX draw pixel ({x}, {y}) is {word:#010x}, expected {expected:#010x}"
            ));
        }
    }
    let rgba = target.bytes()[..pixel_count as usize * 4].to_vec();
    Ok(SmokeFrame {
        width: WIDTH,
        height: HEIGHT,
        rgba,
    })
}

fn expected_pixel(x: u32, y: u32) -> u32 {
    // Pixel centers inside the three edges, including the left edge and excluding the right.
    if (8..24).contains(&y) && x >= y + 8 && x + y <= 54 {
        RED
    } else {
        BLACK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_triangle_coverage() {
        let red = (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).map(move |x| expected_pixel(x, y)))
            .filter(|&pixel| pixel == RED)
            .count();
        assert_eq!(red, 256);
        assert_eq!(expected_pixel(0, 0), BLACK);
        assert_eq!(expected_pixel(WIDTH - 1, HEIGHT - 1), BLACK);
    }
}
