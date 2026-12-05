use super::ngg::{NggCompositeDraw, NggDataRange, draw_ngg_composite};
use super::rectangle_fixture::{HEIGHT, WIDTH, covered, write_geometry_program};
use super::{LinearRgba8Target, SmokeFrame};
use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_texture::{PixelSource, TargetSource, TextureUpload};

const BACKGROUND: [u8; 4] = [0, 0, 128, 64];
const SOURCE: [u8; 4] = [128, 0, 0, 128];
const TEXELS: [u8; 16] = [
    0, 255, 0, 255, SOURCE[0], SOURCE[1], SOURCE[2], SOURCE[3], 0, 0, 255, 255, 255, 255, 255, 255,
];

// All three addresses are read independently; their authored offsets sum to zero.
const LOAD_GS_USER_DATA: &[u32] = &[
    0xf400_0384,
    0xfa00_0000, // s_load_dword s14, s[8:9], 0
    0xf400_03c5,
    0xfa00_0000, // s_load_dword s15, s[10:11], 0
    0xf400_0406,
    0xfa00_0000, // s_load_dword s16, s[12:13], 0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x8008_0f0e, // s_add_u32 s8, s14, s15
    0x8008_1008, // s_add_u32 s8, s8, s16
];
const PARAM1_EXPORT: [u32; 2] = [0xf800_021f, 0x0706_0604]; // exp param1 v4, v6, v6, v7
const PARAMS: [[f32; 4]; 3] = [[0.75, 0.75, 0.25, 1.0]; 3];

// Sample the T# from PS root + 0x10 at (PARAM0.x, PARAM1.y), then export packed RGBA.
const PIXEL: &[u32] = &[
    0xbefc_0302, // s_mov_b32 m0, s2
    0xf40c_0200,
    0xfa00_0010, // s_load_dwordx8 s[8:15], s[0:1], 0x10
    0xbe90_03ff,
    0x0000_0092, // s_mov_b32 s16, clamp to last texel
    0xbe91_03ff,
    0x00ff_f000, // s_mov_b32 s17, LOD range
    0xbe92_03ff,
    0x0500_0000, // s_mov_b32 s18, point filtering
    0xbe93_0380, // s_mov_b32 s19, 0
    0xc808_0000,
    0xc80c_0500, // v_interp_p1_f32 v2/v3, v0, attr0.x/attr1.y
    0xc809_0001,
    0xc80d_0501, // v_interp_p2_f32 v2/v3, v1, attr0.x/attr1.y
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf080_0f08,
    0x0082_0402, // image_sample v[4:7], v[2:3], s[8:15], s[16:19], 2D
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0x5e10_0b04,
    0x5e12_0f06, // v_cvt_pkrtz_f16_f32 v8/v9, v4/v6, v5/v7
    0xf800_1c0f,
    0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
    0xbf81_0000, // s_endpgm
];

/// Check the authored texture, perspective-center interpolation and premultiplied destination
/// blend by comparing all pixels of one native GFX1036 rectangle.
pub fn ngg_composite_smoke(device: &Device) -> Result<SmokeFrame, String> {
    let layout = LinearRgba8Target::new(WIDTH, HEIGHT)?;
    let mut target = device.alloc(layout.byte_size(), DOMAIN_GTT)?;
    target.dwords().fill(u32::from_le_bytes(BACKGROUND));

    const TEXTURE_GUEST_VA: u64 = 0x0020_0000;
    let texture_upload = TextureUpload::new(
        [
            (TEXTURE_GUEST_VA >> 8) as u32,
            56 << 20 | 1 << 30,
            1 << 14,
            9 << 28 | 0x0fac,
            0,
            0,
            0,
            0,
        ],
        TargetSource {
            guest_base: TEXTURE_GUEST_VA,
            width: 2,
            height: 2,
            pixels: PixelSource::ResolvedRgba8(&TEXELS),
        },
    )?;
    let texture = texture_upload.bind(device)?;
    let mut geometry = device.alloc(4096, DOMAIN_GTT)?;
    write_geometry_program(geometry.dwords(), LOAD_GS_USER_DATA, PARAM1_EXPORT, &PARAMS);
    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    pixel.dwords()[..PIXEL.len()].copy_from_slice(PIXEL);
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    root.dwords().fill(0);
    root.dwords()[4..12].copy_from_slice(&texture.descriptor);
    let mut descriptors = device.alloc(4096, DOMAIN_GTT)?;
    descriptors.dwords().fill(0);
    let mut metadata = device.alloc(4096, DOMAIN_GTT)?;
    metadata.dwords().fill(0);

    let context = device.context()?;
    let root = NggDataRange {
        buffer: &root,
        offset: 0,
        bytes: 0x38,
    };
    // All shader reads target the authored BOs and the checked 2D texture. Color is the sole output.
    unsafe {
        draw_ngg_composite(
            device,
            &context,
            &NggCompositeDraw {
                geometry: &geometry,
                pixel: &pixel,
                target: &target,
                layout: &layout,
                gs_root: root,
                gs_descriptors: NggDataRange {
                    buffer: &descriptors,
                    offset: 0,
                    bytes: 0x200,
                },
                gs_metadata: NggDataRange {
                    buffer: &metadata,
                    offset: 0,
                    bytes: 12,
                },
                ps_root: root,
                texture: NggDataRange {
                    buffer: &texture.buffer,
                    offset: 0,
                    bytes: texture_upload.bytes().len() as u64,
                },
                extra_buffers: &[],
            },
        )?;
    }

    let pixels = &target.try_bytes()?[..(WIDTH * HEIGHT * 4) as usize];
    let blended = std::array::from_fn::<_, 4, _>(|channel| {
        let inverse_alpha = 255 - u16::from(SOURCE[3]);
        let destination = (u16::from(BACKGROUND[channel]) * inverse_alpha + 127) / 255;
        (u16::from(SOURCE[channel]) + destination).min(255) as u8
    });
    for (index, actual) in pixels.chunks_exact(4).enumerate() {
        let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
        let expected = if covered(x, y) { blended } else { BACKGROUND };
        if actual.iter().zip(expected).any(|(&a, e)| a.abs_diff(e) > 1) {
            return Err(format!(
                "native NGG composite pixel ({x},{y}) {actual:?} differs from {expected:?}"
            ));
        }
    }
    Ok(SmokeFrame {
        width: WIDTH,
        height: HEIGHT,
        rgba: pixels.to_vec(),
    })
}
