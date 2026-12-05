use super::ngg::{NggDataRange, NggRectangleDraw, draw_ngg_rectangle};
use super::ngg_fixture::{ALLOC_PROLOGUE, GEOMETRY, GEOMETRY_CONSTANTS};
use super::{LinearRgba8Target, SmokeFrame};
use crate::amdgpu::{DOMAIN_GTT, Device};

pub(super) const WIDTH: u32 = 64;
pub(super) const HEIGHT: u32 = 32;
const POSITIONS: [[f32; 2]; 3] = [[-0.5, 0.5], [-0.5, -0.5], [0.5, 0.5]];
const COLORS: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 1.0]; 3];

// Load an authored dword through each GS user pointer and add them to the base vertex.
const LOAD_GS_USER_DATA: &[u32] = &[
    0xf400_0344,
    0xfa00_0000, // s_load_dword s13, s[8:9], 0
    0xf400_0305,
    0xfa00_0000, // s_load_dword s12, s[10:11], 0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x8008_0d0c, // s_add_u32 s8, s12, s13
];
const PARAM1_EXPORT: [u32; 2] = [0xf800_021f, 0x0706_0504];

// Resolve the PS root, load its scalar color multiplier and interpolate PARAM0.x.
const PIXEL: &[u32] = &[
    0xbefc_0302, // s_mov_b32 m0, s2
    0xf404_0100,
    0xfa00_0000, // s_load_dwordx2 s[4:5], s[0:1], 0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf400_0182,
    0xfa00_0020, // s_load_dword s6, s[4:5], 0x20
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xc808_0000,
    0xc809_0001, // v_interp_p{1,2}_f32 v2, v{0,1}, attr0.x
    0x1004_0406, // v_mul_f32 v2, s6, v2
    0xd52f_0002,
    0x0001_0102, // v_cvt_pkrtz_f16_f32 v2, v2, 0
    0x7e06_02ff,
    0x3c00_0000, // v_mov_b32 v3, 0x3c000000
    0xf800_1c0f,
    0x0000_0302, // exp mrt0 v2, v2, v3, v3 done compr vm
    0xbf81_0000, // s_endpgm
];

/// Submit one authored rectangle and compare every pixel to its analytic coverage.
pub fn ngg_rectangle_smoke(device: &Device) -> Result<SmokeFrame, String> {
    let layout = LinearRgba8Target::new(WIDTH, HEIGHT)?;
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    target.dwords().fill(0xff00_0000);
    let mut geometry = device.alloc(4096, DOMAIN_GTT)?;
    write_geometry_program(geometry.dwords(), LOAD_GS_USER_DATA, PARAM1_EXPORT, &COLORS);
    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    pixel.dwords()[..PIXEL.len()].copy_from_slice(PIXEL);

    let mut gs_descriptors = device.alloc(4096, DOMAIN_GTT)?;
    gs_descriptors.dwords().fill(0);
    let mut gs_metadata = device.alloc(4096, DOMAIN_GTT)?;
    gs_metadata.dwords().fill(0);
    let mut ps_constants = device.alloc(4096, DOMAIN_GTT)?;
    ps_constants.dwords()[0x20 / 4] = 1.0f32.to_bits();
    let mut ps_root = device.alloc(4096, DOMAIN_GTT)?;
    ps_root.bytes()[..8].copy_from_slice(&ps_constants.va.to_le_bytes());

    let context = device.context()?;
    // The PS root points at fixture constants. The GS tables contain zero offsets,
    // so v5 only indexes the three position/color records in the audited fixture program.
    unsafe {
        draw_ngg_rectangle(
            device,
            &context,
            &NggRectangleDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                gs_descriptors: NggDataRange {
                    buffer: &gs_descriptors,
                    offset: 0,
                    bytes: 512,
                },
                gs_metadata: NggDataRange {
                    buffer: &gs_metadata,
                    offset: 0,
                    bytes: 12,
                },
                ps_root: NggDataRange {
                    buffer: &ps_root,
                    offset: 0,
                    bytes: 8,
                },
                extra_buffers: &[&ps_constants],
            },
        )?;
    }

    let pixels = &target.try_bytes()?[..(WIDTH * HEIGHT * 4) as usize];
    verify_pixels(pixels)?;
    Ok(SmokeFrame {
        width: WIDTH,
        height: HEIGHT,
        rgba: pixels.to_vec(),
    })
}

pub(super) fn write_geometry_program(
    words: &mut [u32],
    load_user_data: &[u32],
    param1_export: [u32; 2],
    params: &[[f32; 4]; 3],
) {
    let start = load_user_data.len() + ALLOC_PROLOGUE.len();
    words[..load_user_data.len()].copy_from_slice(load_user_data);
    words[load_user_data.len()..start].copy_from_slice(ALLOC_PROLOGUE);
    let geometry = &mut words[start..start + GEOMETRY.len() + param1_export.len()];
    geometry[..GEOMETRY.len() - 1].copy_from_slice(&GEOMETRY[..GEOMETRY.len() - 1]);
    // The last execz branch skips the added export on a wave with no vertex lanes.
    const VERTEX_EXECZ_BRANCH: usize = 9;
    geometry[VERTEX_EXECZ_BRANCH] += param1_export.len() as u32;
    geometry[GEOMETRY.len() - 1..GEOMETRY.len() + 1].copy_from_slice(&param1_export);
    geometry[GEOMETRY.len() + 1] = GEOMETRY[GEOMETRY.len() - 1];

    let constants = POSITIONS.iter().flatten().chain(params.iter().flatten());
    for (word, value) in words[start + GEOMETRY_CONSTANTS..]
        .iter_mut()
        .zip(constants)
    {
        *word = value.to_bits();
    }
}

pub(super) fn covered(x: u32, y: u32) -> bool {
    (16..48).contains(&x) && (8..24).contains(&y)
}

fn verify_pixels(pixels: &[u8]) -> Result<(), String> {
    for (index, actual) in pixels.chunks_exact(4).enumerate() {
        let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
        let inside = covered(x, y);
        let expected = [if inside { 255 } else { 0 }, 0, 0, 255];
        if actual != expected {
            return Err(format!(
                "native NGG rectangle pixel ({x},{y}) {actual:?} differs from {expected:?}"
            ));
        }
    }
    Ok(())
}
