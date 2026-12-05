use super::ngg::{NggDataRange, NggIndexedDraw, draw_ngg_indexed};
use super::rectangle_fixture::{HEIGHT, WIDTH, covered};
use super::{LinearRgba8Target, SmokeFrame};
use crate::amdgpu::{DOMAIN_GTT, Device};

const BACKGROUND: [u8; 4] = [0, 0, 128, 64];
const BLENDED: [u8; 4] = [128, 0, 64, 160];
const INDEX_OFFSET: u64 = 16;
const INDEX_COUNT: u32 = 30;

// Authored wave64 GS. After the NGG allocation and primitive export, read from each user
// address, then derive four square corner positions from v5 bits 0 and 1. Offsets sum to zero.
const GEOMETRY: &[u32] = &[
    0x9380_ff03,
    0x0008_0008, // allocation counts from s3
    0x8701_ff03,
    0x0000_00ff,
    0x8f02_8c00,
    0x887c_0201,
    0xbf80_0000,
    0xbf90_0009,
    0xbf8f_0003,
    0x8f00_8803,
    0x94fe_00c1,
    0xbf88_0002,
    0xf800_0941,
    0x8080_8000, // export primitive indices
    0x9903_0380,
    0xbf8c_ff0f,
    0x94fe_03c1,
    0xbf88_0021, // enable vertex lanes
    0xf400_0404,
    0xfa00_0000, // s_load_dword s16, s[8:9], 0
    0xf404_0485,
    0xfa00_0000, // s_load_dwordx2 s[18:19], s[10:11], 0
    0xf400_0446,
    0xfa00_0000, // s_load_dword s17, s[12:13], 0
    0xf400_0507,
    0xfa00_0000, // s_load_dword s20, s[14:15], 0
    0xbf8c_c07f,
    0xf40c_0609,
    0xfa00_0000, // s_load_dwordx8 s[24:31], s[18:19], 0
    0xbf8c_c07f,
    0x8010_1110,
    0x8010_1410,
    0x8010_1810,
    0x4a0a_0a10, // add summed offsets to v5
    0x3600_0a81,
    0x2c02_0a81,
    0x7e00_0d00,
    0x7e02_0d01, // convert index bits to position
    0xd504_0000,
    0x0001_e100,
    0xd505_0001,
    0x0001_e101,
    0x7e04_0280,
    0x7e06_02f2,
    0x7e08_02f0, // v2=0, v3=1, v4=0.5
    0xf800_08cf,
    0x0302_0100, // POS0 (x,y,0,1)
    0xf800_020f,
    0x0302_0203, // PARAM0 (1,0,0,1)
    0xf800_021f,
    0x0402_0202, // PARAM1 (0,0,0,0.5)
    0xbf81_0000,
];

// No user SGPRs; s0 is the primitive mask/interpolation parameter. Use both attributes to
// export straight red with alpha 0.5, which must blend to red 0.5 over a nonzero destination.
const PIXEL: &[u32] = &[
    0xbefc_0300, // s_mov_b32 m0, s0
    0xc808_0000,
    0xc80c_0700, // v_interp_p1_f32 v2/v3, v0, attr0.x/attr1.w
    0xc809_0001,
    0xc80d_0701, // v_interp_p2_f32 v2/v3, v1, attr0.x/attr1.w
    0xd52f_0002,
    0x0001_0102,
    0x5e06_0680,
    0xf800_1c0f,
    0x0000_0302,
    0xbf81_0000,
];

/// Compare a native one-instance U16 DMA draw to exact triangle coverage and straight blending.
pub fn ngg_indexed_smoke(device: &Device) -> Result<SmokeFrame, String> {
    let layout = LinearRgba8Target::new(WIDTH, HEIGHT)?;
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    target.dwords().fill(u32::from_le_bytes(BACKGROUND));
    let mut geometry = device.alloc(4096, DOMAIN_GTT)?;
    geometry.dwords()[..GEOMETRY.len()].copy_from_slice(GEOMETRY);
    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    pixel.dwords()[..PIXEL.len()].copy_from_slice(PIXEL);

    let mut indices = device.alloc(4096, DOMAIN_GTT)?;
    let mut sequence = [3u16; INDEX_COUNT as usize];
    // One triangle uses the last corner and skips vertex 0. The remaining triangles degenerate.
    sequence[..3].copy_from_slice(&[1, 3, 2]);
    for (destination, i) in indices.bytes()[INDEX_OFFSET as usize..]
        .chunks_exact_mut(2)
        .zip(sequence)
    {
        destination.copy_from_slice(&i.to_le_bytes());
    }
    let mut global = device.alloc(4096, DOMAIN_GTT)?;
    global.dwords().fill(0);
    let mut constants = device.alloc(4096, DOMAIN_GTT)?;
    constants.dwords().fill(0);
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    root.bytes()[..8].copy_from_slice(&constants.va.to_le_bytes());
    let mut descriptors = device.alloc(4096, DOMAIN_GTT)?;
    descriptors.dwords().fill(0);
    let mut metadata = device.alloc(4096, DOMAIN_GTT)?;
    metadata.dwords().fill(0);

    let context = device.context()?;
    // The PS samples no BOs. All GS roots are initialized and the sole indirect address is root.
    unsafe {
        draw_ngg_indexed(
            device,
            &context,
            &NggIndexedDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                indices: NggDataRange {
                    buffer: &indices,
                    offset: INDEX_OFFSET,
                    bytes: u64::from(INDEX_COUNT) * 2,
                },
                index_count: INDEX_COUNT,
                gs_global: Some(NggDataRange {
                    buffer: &global,
                    offset: 0,
                    bytes: 8,
                }),
                gs_constants_root: NggDataRange {
                    buffer: &root,
                    offset: 0,
                    bytes: 8,
                },
                gs_descriptors: NggDataRange {
                    buffer: &descriptors,
                    offset: 0,
                    bytes: 512,
                },
                gs_metadata: NggDataRange {
                    buffer: &metadata,
                    offset: 0,
                    bytes: 12,
                },
                gs_constants: NggDataRange {
                    buffer: &constants,
                    offset: 0,
                    bytes: 32,
                },
                vertex_buffers: &[],
            },
        )?;
    }

    let pixels = &target.try_bytes()?[..(WIDTH * HEIGHT * 4) as usize];
    for (index, actual) in pixels.chunks_exact(4).enumerate() {
        let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
        // The diagonal checks x_center + 2*y_center >= 64, with half-integer pixel centers.
        let expected = if covered(x, y) && x + 2 * y >= 63 {
            BLENDED
        } else {
            BACKGROUND
        };
        if actual.iter().zip(expected).any(|(&a, e)| a.abs_diff(e) > 1) {
            return Err(format!(
                "native indexed NGG pixel ({x},{y}) {actual:?} differs from {expected:?}"
            ));
        }
    }
    Ok(SmokeFrame {
        width: WIDTH,
        height: HEIGHT,
        rgba: pixels.to_vec(),
    })
}
