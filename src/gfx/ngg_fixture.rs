use super::ngg::{Bindings, Program, submit};
use super::{LinearRgba8Target, SmokeFrame};
use crate::amdgpu::{DOMAIN_GTT, Device};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 32;

// ACO-generated GFX1036 PS and merged ES/GS from three authored positions and RGB colors.
// The reference uses perspective-center interpolation. Geometry exports prim, pos0, and param0.
const PIXEL: &[u32] = &[
    0xbefc0302, 0xc8080100, 0xc80c0000, 0xc8100200, 0xc8000300, 0xc8090101, 0xc80d0001, 0xc8110201,
    0xc8010301, 0x5e060503, 0x5e080104, 0xf8001c0f, 0x80800403, 0xbf810000,
];
pub(super) const GEOMETRY: &[u32] = &[
    0xbf8f0003, 0x8f008803, 0x94fe00c1, 0xbf880002, 0xf8000941, 0x80808000, 0x99030380, 0xbf8cff0f,
    0x94fe03c1, 0xbf880018, 0x4a0a0a08, 0xbe801f00, 0xbe860398, 0xbe8703ff, 0x31016fac, 0x8000ff00,
    0x00000070, 0x34000a83, 0xbe840400, 0xe0341000, 0x80010000, 0xb0020048, 0xbe8303ff, 0x31016fac,
    0x340a0a84, 0xe0381018, 0x80000405, 0x7e040280, 0x7e0602f2, 0xbf8c3f70, 0xf80008cf, 0x03020100,
    0xf800020f, 0x07060504, 0xbf810000,
];
pub(super) const GEOMETRY_CONSTANTS: usize = 0xa0 / 4;
// GFX1036 assembly. The NGG wave carries per-wave vertex and primitive counts in s3.
// Convert them to the M0 allocation-message payload before executing the ACO body.
pub(super) const ALLOC_PROLOGUE: &[u32] = &[
    0x9380ff03, 0x00080008, // s_bfe_u32 s0, s3, 0x80008
    0x8701ff03, 0x000000ff, // s_and_b32 s1, s3, 0xff
    0x8f028c00, // s_lshl_b32 s2, s0, 12
    0x887c0201, // s_or_b32 m0, s1, s2
    0xbf800000, // s_nop 0
    0xbf900009, // s_sendmsg MSG_GS_ALLOC_REQ
];
// Interpolate attr0.x in four VGPRs and export (x,0,0,1).
const ALLOC_PIXEL: &[u32] = &[
    0xbefc0302, 0xc8080000, 0xc8090001, 0xd52f0002, 0x00010102, 0x7e0602ff, 0x3c000000, 0xf8001c0f,
    0x00000302, 0xbf810000,
];
const POSITIONS: [[f32; 2]; 3] = [[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]];
const COLORS: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
];

/// Verify a native Raphael draw with ACO's no-message passthrough ABI against CPU barycentrics.
pub fn ngg_draw_smoke(device: &Device) -> Result<SmokeFrame, String> {
    smoke(device, Program::RadV)
}

/// Verify the explicit GS allocation-message ABI with an independent flat-shaded red triangle.
pub fn ngg_alloc_smoke(device: &Device) -> Result<SmokeFrame, String> {
    smoke(device, Program::GuestAlloc)
}

fn smoke(device: &Device, program: Program) -> Result<SmokeFrame, String> {
    let layout = LinearRgba8Target::new(WIDTH, HEIGHT)?;
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    target.dwords().fill(0xff00_0000);
    let mut geometry = device.alloc(4096, DOMAIN_GTT)?;
    let explicit_alloc = matches!(program, Program::GuestAlloc);
    let (prologue, pixel_code, colors) = if explicit_alloc {
        (ALLOC_PROLOGUE, ALLOC_PIXEL, [COLORS[0]; 3])
    } else {
        (&[][..], PIXEL, COLORS)
    };
    let words = geometry.dwords();
    words[..prologue.len()].copy_from_slice(prologue);
    words[prologue.len()..prologue.len() + GEOMETRY.len()].copy_from_slice(GEOMETRY);
    let constants = POSITIONS.iter().flatten().chain(colors.iter().flatten());
    for (word, value) in words[GEOMETRY_CONSTANTS + prologue.len()..]
        .iter_mut()
        .zip(constants)
    {
        *word = value.to_bits();
    }
    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    pixel.dwords()[..pixel_code.len()].copy_from_slice(pixel_code);
    let context = device.context()?;
    submit(
        device,
        &context,
        Bindings {
            geometry: &geometry,
            pixel: &pixel,
            target: &target,
            layout: &layout,
            inputs: &[],
            geometry_user_data: [0; 8],
            pixel_user_data: &[0; 2],
            indices: None,
            program,
        },
    )?;

    let pixels = &target.try_bytes()?[..(WIDTH * HEIGHT * 4) as usize];
    for (index, actual) in pixels.chunks_exact(4).enumerate() {
        let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
        let expected = if !explicit_alloc {
            reference(x, y)
        } else if covered(x, HEIGHT - 1 - y) {
            [255, 0, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        if actual.iter().zip(expected).any(|(&a, e)| a.abs_diff(e) > 1) {
            return Err(format!(
                "native NGG pixel ({x},{y}) {actual:?} differs from {expected:?}"
            ));
        }
    }
    Ok(SmokeFrame {
        width: WIDTH,
        height: HEIGHT,
        rgba: pixels.to_vec(),
    })
}

fn reference(x: u32, y: u32) -> [u8; 4] {
    if !covered(x, y) {
        return [0, 0, 0, 255];
    }
    let blue = (y as f32 + 0.5 - 8.0) / 16.0;
    let green = (x as f32 + 0.5 - 16.0) / 32.0 - 0.5 * blue;
    let red = 1.0 - blue - green;
    [
        (red * 255.0).round() as u8,
        (green * 255.0).round() as u8,
        (blue * 255.0).round() as u8,
        255,
    ]
}

fn covered(x: u32, y: u32) -> bool {
    (8..24).contains(&y) && x >= y + 8 && x + y <= 54
}
