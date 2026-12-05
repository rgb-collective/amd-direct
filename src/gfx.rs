//! Diagnostics on the GFX1036 graphics ring.
//!
//! `amd-direct info` reports the IP discovery revision and ring mask. `amd-direct gfx-smoke`
//! submits one confirmed WRITE_DATA to a local buffer and verifies its contents and guards.
//! Run it with the GPU idle. It checks the graphics ring, fence and mapped memory; it does not
//! execute a raster draw.
//!
//! Use an independent 64×32 linear RGBA8 RADV fixture when bringing up a draw: clear black, draw
//! a triangle in red with uint16 indices 0, 1, 2, and verify all 8192 bytes of output. Set
//! `RADV_DEBUG=allbos,dumpibs,nodcc,nongg,shaders` on the fixture to expand the chained preamble
//! and record vertex/pixel ABI, PM4 and target state. Compare CB_COLOR0 and DRAW_INDEX_2 against
//! this module and `pm4`, then check the shader exports, clip/raster state and cache transitions.
//! The fixture's addresses belong to a separate VM. Build a new command stream that refers only
//! to BOs owned by its submission, and verify the native fence and output before presenting it.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Ring, Wait};
use crate::pm4::Stream;
use std::time::Duration;

mod composite_fixture;
mod depth_stencil;
mod indexed_fixture;
mod ngg;
mod ngg_blur;
mod ngg_depth_rectangle;
mod ngg_fixture;
mod ngg_fullscreen_fp16;
mod ngg_mesh;
mod ngg_mrt;
mod ngg_procedural;
mod ngg_startup_mrt;
mod ngg_tile_list_color;
mod ngg_world_mrt;
pub(crate) use ngg_world_mrt::check_gs5aaf_arguments;
mod rectangle_fixture;
mod startup_target;
mod triangle;
mod triangle_state;

pub use composite_fixture::ngg_composite_smoke;
pub use depth_stencil::{
    DEPTH_STENCIL_EXTENT, DEPTH_STENCIL_PIXELS, DepthStencilOutput, NativeDepthStencil,
};
pub use indexed_fixture::ngg_indexed_smoke;
pub use ngg::{
    ALPHA_RECTANGLE_PS_ROOT_BYTES, ALPHA_RECTANGLE_PS_VGPRS, Alpha8Blend,
    INDEXED_IMAGE_LOAD_GS_VGPRS, INDEXED_IMAGE_LOAD_PS_VGPRS, INDEXED_TEXTURED_GS_VGPRS,
    INDEXED_TEXTURED_PS_VGPRS, NggCompositeDraw, NggDataRange, NggDraw, NggIndexedDraw,
    NggIndexedImageLoadDraw, NggIndexedNavigationDraw, NggIndexedProfile, NggIndexedTexturedDraw,
    NggIndexedVanityDither, NggIndexedVanityDraw, NggRectangleDraw, NggStripDraw, NggStripProfile,
    RectangleCull, STRIP_GS_VGPRS, STRIP_PS_VGPRS, draw_ngg, draw_ngg_alpha_rectangle,
    draw_ngg_alpha8_indexed, draw_ngg_alpha8_triangle, draw_ngg_composite, draw_ngg_indexed,
    draw_ngg_indexed_image_load, draw_ngg_indexed_navigation, draw_ngg_indexed_profile,
    draw_ngg_indexed_textured, draw_ngg_indexed_vanity, draw_ngg_indexed_vanity_alpha8,
    draw_ngg_rectangle, draw_ngg_rectangle_with_cull, draw_ngg_strip,
};
pub use ngg::{NggStartupColorDraw, draw_ngg_startup_color};
pub use ngg_blur::{
    BLUR_GS_VGPRS, BLUR_PS_VGPRS, BLUR_SRT_BYTES, NggBlurDraw, draw_ngg_blur,
    draw_ngg_blur_for_side,
};
pub use ngg_depth_rectangle::{
    DEPTH_RECTANGLE_EXTENT, DEPTH_RECTANGLE_PIXELS, DepthRectangle, DepthRectangleOutput,
    draw_ngg_depth_rectangle,
};
pub use ngg_fixture::{ngg_alloc_smoke, ngg_draw_smoke};
pub use ngg_fullscreen_fp16::{
    FULLSCREEN_FP16_BYTES, FULLSCREEN_FP16_GLOBAL_BYTES, FULLSCREEN_FP16_GS_VGPRS,
    FULLSCREEN_FP16_LOCAL_BYTES, FULLSCREEN_FP16_PS_VGPRS, NggFullscreenFp16Draw,
    draw_ngg_fullscreen_fp16,
};
pub(crate) use ngg_mesh::COVERAGE_PIXEL;
pub use ngg_mesh::{
    DEPTH_ATLAS_BYTES, DEPTH_ATLAS_EXTENT, MeshStencilWriteMask, NativeDepthAtlas,
    NggDepthAtlas10d4Draw, NggDepthAtlasDraw, NggIndirectDepthMesh, NggMeshColorDraw,
    NggMeshStencilDraw, draw_ngg_depth_atlas, draw_ngg_depth_atlas_8d0f, draw_ngg_depth_atlas_10d4,
    draw_ngg_depth_atlas_703e, draw_ngg_indirect_depth_mesh, draw_ngg_mesh_color,
    draw_ngg_mesh_color_for_side, draw_ngg_mesh_stencil, draw_ngg_mesh_stencil_for_side,
    draw_ngg_mesh_stencil_with_mask, emit_direct_skin_depth_points, mesh_stencil_extent,
};
pub(crate) use ngg_mesh::{
    NggDirectSkinDepthMesh, check_direct_skin_point_count, draw_ngg_direct_skin_depth_mesh,
    draw_ngg_indirect_depth_mesh_with_stencil_reference,
};
pub use ngg_mrt::{
    MATERIAL_PS_VGPRS, MRT_GS_VGPRS, MRT_PS_VGPRS, NggMaterialDraw, NggMaterialMrt2Draw,
    NggMrtDraw, draw_ngg_material, draw_ngg_material_for_side, draw_ngg_material_mrt2,
    draw_ngg_mrt,
};
pub use ngg_procedural::draw_ngg_procedural;
pub use ngg_startup_mrt::{
    NggStartupMrtDraw, STARTUP_MRT_GS_DWORDS, STARTUP_MRT_PLANE_BYTES, STARTUP_MRT_PS_DWORDS,
    STARTUP_MRT_SIDE, STARTUP_MRT_VERTEX_BYTES, execute_startup_mrt, validate_startup_mrt,
};
pub use ngg_tile_list_color::{draw_ngg_tile_list_color, draw_ngg_tile_list_stencil};
pub use ngg_world_mrt::indexed_world::{
    IndexedWorldProfile, NggIndexedWorldDraw, draw_ngg_indexed_world,
};
pub use ngg_world_mrt::{
    NativeWorldColorTargets, NggWorldMrtDraw, WORLD_MRT_COLOR_BYTES, WORLD_MRT_GS_VGPRS,
    WORLD_MRT_POINTS, WORLD_MRT_PS_VGPRS, WorldMrtRaster, draw_ngg_indirect_world_mrt,
    draw_ngg_world_mrt,
};
pub(crate) use ngg_world_mrt::{
    ShaderPair as WorldShaderPair, check_gs16d7_arguments, check_gs3e75_arguments, check_gs74df_arguments,
    check_gs7f03_arguments, check_gs93f3_arguments,
    check_gs8661_arguments, check_gs9302_arguments, draw_ordered_world,
};
pub use rectangle_fixture::ngg_rectangle_smoke;
pub use startup_target::NativeStartupTarget;
pub use triangle::{SmokeFrame, draw_smoke};

const TIMEOUT: Duration = Duration::from_secs(2);

const COLOR_TARGET_SLOTS: u32 = 8;
const CB_COLOR_SLOT_STRIDE: u32 = 0x3c;
const CB_COLOR0_BASE: u32 = 0x028c60;
const CB_COLOR0_DCC_BASE: u32 = 0x028c94;
const CB_COLOR0_BASE_EXT: u32 = 0x028e40;
const CB_COLOR0_CMASK_BASE_EXT: u32 = 0x028e60;
const CB_COLOR0_FMASK_BASE_EXT: u32 = 0x028e80;
const CB_COLOR0_DCC_BASE_EXT: u32 = 0x028ea0;
const CB_COLOR0_ATTRIB2: u32 = 0x028ec0;
const CB_COLOR0_ATTRIB3: u32 = 0x028ee0;
const COLOR_8: u32 = 1 << 2;
const COLOR_16: u32 = 3 << 2;
const COLOR_8_8_8_8: u32 = 10 << 2;
const COLOR_16_16: u32 = 5 << 2;
const COLOR_10_11_11: u32 = 6 << 2;
const COLOR_16_16_16_16: u32 = 12 << 2;
const COLOR_NUMBER_TYPE_SRGB: u32 = 6 << 8;
const COLOR_NUMBER_TYPE_FLOAT: u32 = 7 << 8;
const COLOR_SWAP_ALT_REV: u32 = 3 << 11;
const BLEND_CLAMP: u32 = 1 << 15;
const SIMPLE_FLOAT: u32 = 1 << 17;
const ROUND_TRUNCATE: u32 = 1 << 18;
const DCC_CONTROL: u32 = 0x0010_0038;
const RESOURCE_TYPE_2D: u32 = 1 << 24;
const CMASK_PIPE_ALIGNED: u32 = 1 << 26;
const RESOURCE_LEVEL: u32 = 1 << 27;

/// Color buffer encodings used by the audited GFX10.3 draw profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorTargetFormat {
    /// One physical UNORM byte supplied by the pixel shader's alpha component.
    A8Unorm,
    /// One physical UNORM byte supplied by the pixel shader's red component.
    R8Unorm,
    /// One physical UNORM halfword supplied by the pixel shader's red component.
    R16Unorm,
    Rgba8Unorm,
    Rgba8Srgb,
    Rgba16Float,
    R11G11B10Float,
    Rg16Float,
    Rg16Unorm,
}

impl ColorTargetFormat {
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::A8Unorm | Self::R8Unorm => 1,
            Self::R16Unorm => 2,
            Self::Rgba16Float => 8,
            Self::Rgba8Unorm
            | Self::Rgba8Srgb
            | Self::R11G11B10Float
            | Self::Rg16Float
            | Self::Rg16Unorm => 4,
        }
    }

    fn color_info(self) -> u32 {
        let float = COLOR_NUMBER_TYPE_FLOAT | ROUND_TRUNCATE;
        match self {
            Self::A8Unorm => COLOR_8 | COLOR_SWAP_ALT_REV | BLEND_CLAMP,
            Self::R8Unorm => COLOR_8 | BLEND_CLAMP,
            Self::R16Unorm => COLOR_16 | BLEND_CLAMP,
            Self::Rgba8Unorm => COLOR_8_8_8_8 | BLEND_CLAMP | SIMPLE_FLOAT,
            Self::Rgba8Srgb => COLOR_8_8_8_8 | COLOR_NUMBER_TYPE_SRGB | BLEND_CLAMP | SIMPLE_FLOAT,
            Self::Rgba16Float => COLOR_16_16_16_16 | float,
            Self::R11G11B10Float => COLOR_10_11_11 | float,
            Self::Rg16Float => COLOR_16_16 | float,
            Self::Rg16Unorm => COLOR_16_16 | BLEND_CLAMP,
        }
    }
}

/// Single-layer, single-sample, uncompressed color in GFX10.3's aligned linear layout.
/// The hardware row pitch is rounded to 256 bytes. Scissors and viewport use the logical extent.
pub struct LinearColorTarget {
    width: u32,
    height: u32,
    row_pitch: u32,
    format: ColorTargetFormat,
}

impl LinearColorTarget {
    pub fn new(width: u32, height: u32, format: ColorTargetFormat) -> Result<Self, String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err(format!("unsupported GFX10.3 color extent {width}x{height}"));
        }
        let row_pitch = (width * format.bytes_per_pixel()).next_multiple_of(256);
        Ok(Self {
            width,
            height,
            row_pitch,
            format,
        })
    }

    pub fn extent(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub fn row_pitch(&self) -> u32 {
        self.row_pitch
    }

    pub fn byte_size(&self) -> u64 {
        u64::from(self.row_pitch) * u64::from(self.height)
    }

    /// Encodes the CB_COLOR0 surface registers. The caller supplies compatible PS exports,
    /// write masks, raster and blend state, and retains the buffer through completion.
    pub fn bind(
        &self,
        stream: &mut Stream,
        buffer: &crate::amdgpu::Buffer<'_>,
    ) -> Result<(), String> {
        self.bind_at(stream, 0, buffer.va, buffer.size)
    }

    fn bind_at(
        &self,
        stream: &mut Stream,
        slot: u32,
        address: u64,
        buffer_size: u64,
    ) -> Result<(), String> {
        if slot >= COLOR_TARGET_SLOTS {
            return Err(format!("invalid GFX10.3 color target slot {slot}"));
        }
        if address == 0 || !address.is_multiple_of(256) || address > (1 << 48) - self.byte_size() {
            return Err("GFX10.3 color buffer requires a 48-bit, 256-byte-aligned address".into());
        }
        if buffer_size < self.byte_size() {
            return Err(format!(
                "GFX10.3 color target requires {} bytes",
                self.byte_size()
            ));
        }

        let base = (address >> 8) as u32;
        let base_ext = (address >> 40) as u32;
        let color_info = self.format.color_info();
        // GFX10.3 supports a custom linear pitch in the MIP0_WIDTH field.
        let pitch_pixels = self.row_pitch / self.format.bytes_per_pixel();
        let mip_dimensions = (pitch_pixels - 1) << 14 | (self.height - 1);
        let resource = RESOURCE_TYPE_2D | CMASK_PIPE_ALIGNED | RESOURCE_LEVEL;

        let surface_offset = slot * CB_COLOR_SLOT_STRIDE;
        let array_offset = slot * 4;
        stream.set_context(
            CB_COLOR0_BASE + surface_offset,
            &[base, 0, 0, 0, color_info, 0, DCC_CONTROL, base, 0, base, 0],
        );
        stream.set_context(CB_COLOR0_DCC_BASE + surface_offset, &[0]);
        stream.set_context(CB_COLOR0_BASE_EXT + array_offset, &[base_ext]);
        stream.set_context(CB_COLOR0_CMASK_BASE_EXT + array_offset, &[base_ext]);
        stream.set_context(CB_COLOR0_FMASK_BASE_EXT + array_offset, &[base_ext]);
        stream.set_context(CB_COLOR0_DCC_BASE_EXT + array_offset, &[0]);
        stream.set_context(CB_COLOR0_ATTRIB2 + array_offset, &[mip_dimensions]);
        stream.set_context(CB_COLOR0_ATTRIB3 + array_offset, &[resource]);
        Ok(())
    }
}

/// Aligned linear color storage with one byte per pixel, routed from shader alpha.
pub struct LinearAlpha8Target(LinearColorTarget);

impl LinearAlpha8Target {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        LinearColorTarget::new(width, height, ColorTargetFormat::A8Unorm).map(Self)
    }

    pub fn extent(&self) -> [u32; 2] {
        self.0.extent()
    }

    pub fn row_pitch(&self) -> u32 {
        self.0.row_pitch()
    }

    pub fn byte_size(&self) -> u64 {
        self.0.byte_size()
    }
}

/// Single-layer, single-sample, uncompressed RGBA8 in GFX10.3's aligned linear layout.
pub struct LinearRgba8Target(LinearColorTarget);

impl LinearRgba8Target {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        LinearColorTarget::new(width, height, ColorTargetFormat::Rgba8Unorm).map(Self)
    }

    pub fn new_srgb(width: u32, height: u32) -> Result<Self, String> {
        LinearColorTarget::new(width, height, ColorTargetFormat::Rgba8Srgb).map(Self)
    }

    pub fn extent(&self) -> [u32; 2] {
        self.0.extent()
    }

    pub fn row_pitch(&self) -> u32 {
        self.0.row_pitch()
    }

    pub fn byte_size(&self) -> u64 {
        self.0.byte_size()
    }

    pub fn bind(
        &self,
        stream: &mut Stream,
        buffer: &crate::amdgpu::Buffer<'_>,
    ) -> Result<(), String> {
        self.0.bind(stream, buffer)
    }

    /// Encodes the surface registers for a GFX10.3 color slot, from 0 through 7.
    /// The caller programs compatible exports and retains the buffer through completion.
    pub fn bind_slot(
        &self,
        stream: &mut Stream,
        slot: u32,
        buffer: &crate::amdgpu::Buffer<'_>,
    ) -> Result<(), String> {
        self.bind_at(stream, slot, buffer.va, buffer.size)
    }

    fn bind_at(
        &self,
        stream: &mut Stream,
        slot: u32,
        address: u64,
        buffer_size: u64,
    ) -> Result<(), String> {
        self.0.bind_at(stream, slot, address, buffer_size)
    }
}

pub fn graphics_ring(device: &Device) -> Result<Ring<'_>, String> {
    raphael_ring(device, IpType::Graphics)
}

pub(crate) fn raphael_ring(device: &Device, ip_type: IpType) -> Result<Ring<'_>, String> {
    let device_info = device.info()?;
    let ring = device.first_ring(ip_type)?;
    let ip = ring.info();
    // Every GFX10.3 APU (Raphael gfx1036, Van Gogh gfx1033) shares this ring IP. A legacy version
    // can say 10.0, so discovery_version decides when the kernel reports it.
    let gfx10_3 = if ip.discovery_version != 0 {
        ip.discovery_version >> 16 == 10 && (ip.discovery_version >> 8) & 0xff == 3
    } else {
        ip.major == 10
    };
    if !gfx10_3 {
        return Err(format!(
            "expected a GFX10.3 graphics ring, got PCI ID {:#06x}, family {}, {ip_type:?} IP {}.{} ({:#x})",
            device_info.device_id, device_info.family, ip.major, ip.minor, ip.discovery_version
        ));
    }
    Ok(ring)
}

/// Checks graphics-ring command submission and CPU-visible readback with one GTT dword write.
pub fn smoke(device: &Device) -> Result<(), String> {
    const GUARD: u32 = 0x91e0_2468;
    const MARKER: u32 = 0xb16b_00b5;
    const WRITE_DATA: u32 = 3 << 30 | 3 << 16 | 0x37 << 8;
    const WRITE_CONFIRM_TO_MEMORY: u32 = 5 << 8 | 1 << 20;
    const NOP: u32 = 0xffff_1000;

    let ring = graphics_ring(device)?;
    let alignment = ring.info().ib_size_alignment.max(4);
    if !alignment.is_power_of_two() || alignment > 4096 {
        return Err(format!("unsupported GFX IB size alignment {alignment}"));
    }
    let mut result = device.alloc(4096, DOMAIN_GTT)?;
    result.dwords()[..3].fill(GUARD);
    let destination = result.va + 4;

    // Same WRITE_DATA form as libdrm's GFX write-linear test, with only a single payload dword.
    let packet = [
        WRITE_DATA,
        WRITE_CONFIRM_TO_MEMORY,
        destination as u32,
        (destination >> 32) as u32,
        MARKER,
    ];
    let length = packet.len().next_multiple_of(alignment as usize / 4);
    let mut ib = device.alloc((length * 4) as u64, DOMAIN_GTT)?;
    ib.dwords()[..packet.len()].copy_from_slice(&packet);
    ib.dwords()[packet.len()..length].fill(NOP);

    let context = device.context()?;
    let completion = context.submit_on_and_wait(&ring, &ib, length, &[&ib, &result], TIMEOUT)?;
    let reset_flags = context.query_reset_flags()?;
    if reset_flags != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "GFX smoke did not complete cleanly ({completion:?}, reset flags {reset_flags:#x})"
        ));
    }
    let actual = &result.dwords()[..3];
    if actual != [GUARD, MARKER, GUARD] {
        return Err(format!("GFX ring wrote unexpected words {actual:08x?}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_color_targets_encode_the_measured_formats() {
        for (format, [width, height], pitch, size, info, mip_dimensions) in [
            (
                ColorTargetFormat::A8Unorm,
                [3840, 2160],
                3840,
                8_294_400,
                0x0000_9804,
                0x03bf_c86f,
            ),
            (
                ColorTargetFormat::Rgba16Float,
                [256, 256],
                2048,
                524288,
                0x0004_0730,
                0x003f_c0ff,
            ),
            (
                ColorTargetFormat::R11G11B10Float,
                [64, 2],
                256,
                512,
                0x0004_0718,
                0x000f_c001,
            ),
            (
                ColorTargetFormat::Rg16Float,
                [256, 256],
                1024,
                262144,
                0x0004_0714,
                0x003f_c0ff,
            ),
            (
                ColorTargetFormat::Rg16Unorm,
                [128, 128],
                512,
                65536,
                0x0000_8014,
                0x001f_c07f,
            ),
        ] {
            let target = LinearColorTarget::new(width, height, format).unwrap();
            assert_eq!(target.extent(), [width, height]);
            assert_eq!(target.row_pitch(), pitch);
            assert_eq!(target.byte_size(), size);
            let mut stream = Stream::default();
            target
                .bind_at(&mut stream, 0, 0x1234_5678_aa00, size)
                .unwrap();
            assert_eq!(stream.dw[6], info);
            assert_eq!(stream.dw[13..16], [0xc001_6900, 0x325, 0]);
            assert_eq!(
                stream.dw[28..],
                [
                    0xc001_6900,
                    0x3b0,
                    mip_dimensions,
                    0xc001_6900,
                    0x3b8,
                    0x0d00_0000
                ]
            );
        }
    }

    #[test]
    fn linear_rgba16_target_bounds_guard_the_padded_byte_stride() {
        let target = LinearColorTarget::new(65, 3, ColorTargetFormat::Rgba16Float).unwrap();
        assert_eq!(target.row_pitch(), 768);
        assert_eq!(target.byte_size(), 2304);
        let size = target.byte_size();
        let last_base = (1u64 << 48) - size;
        let mut stream = Stream::default();
        for (address, bytes) in [
            (0, size),
            (0x1010, size),
            (0x1000, 65 * 3 * 8),
            (0x1000, size - 1),
            (last_base + 256, size),
        ] {
            assert!(target.bind_at(&mut stream, 0, address, bytes).is_err());
        }
        assert!(stream.dw.is_empty());
        target.bind_at(&mut stream, 0, last_base, size).unwrap();
        assert_eq!(stream.dw[28..31], [0xc001_6900, 0x3b0, 0x17c002]);
    }

    #[test]
    fn linear_target_encodes_split_base_and_aligned_pitch() {
        let target = LinearRgba8Target::new(17, 5).unwrap();
        assert_eq!(target.extent(), [17, 5]);
        assert_eq!(target.row_pitch(), 256);
        assert_eq!(target.byte_size(), 1280);
        let mut stream = Stream::default();
        let base = 0x3456_78aa;
        target
            .bind_at(&mut stream, 0, 0x1234_5678_aa00, 4096)
            .unwrap();
        assert_eq!(
            stream.dw,
            [
                0xc00b_6900,
                0x318,
                base,
                0,
                0,
                0,
                0x28028,
                0,
                0x0010_0038,
                base,
                0,
                base,
                0,
                0xc001_6900,
                0x325,
                0, // CB_COLOR0_DCC_BASE
                0xc001_6900,
                0x390,
                0x12, // CB_COLOR0_BASE_EXT
                0xc001_6900,
                0x398,
                0x12, // CB_COLOR0_CMASK_BASE_EXT
                0xc001_6900,
                0x3a0,
                0x12, // CB_COLOR0_FMASK_BASE_EXT
                0xc001_6900,
                0x3a8,
                0, // CB_COLOR0_DCC_BASE_EXT
                0xc001_6900,
                0x3b0,
                0xfc004, // Pitch 64 and height 5
                0xc001_6900,
                0x3b8,
                0x0d00_0000, // Linear, 2D, one layer
            ]
        );
    }

    #[test]
    fn linear_target_slots_keep_color_format_and_address_banks_separate() {
        let unorm = LinearRgba8Target::new(256, 256).unwrap();
        let srgb = LinearRgba8Target::new_srgb(256, 256).unwrap();
        let mut stream = Stream::default();
        for (slot, layout, address, base, base_ext, info, registers) in [
            (
                1,
                &srgb,
                0x9a12_3456_bc00,
                0x1234_56bc,
                0x9a,
                0x28628,
                [0x327, 0x334, 0x391, 0x399, 0x3a1, 0x3a9, 0x3b1, 0x3b9],
            ),
            (
                2,
                &unorm,
                0x1234_5678_aa00,
                0x3456_78aa,
                0x12,
                0x28028,
                [0x336, 0x343, 0x392, 0x39a, 0x3a2, 0x3aa, 0x3b2, 0x3ba],
            ),
            (
                7,
                &unorm,
                0xabcd_1234_8000,
                0xcd12_3480,
                0xab,
                0x28028,
                [0x381, 0x38e, 0x397, 0x39f, 0x3a7, 0x3af, 0x3b7, 0x3bf],
            ),
        ] {
            let start = stream.dw.len();
            layout
                .bind_at(&mut stream, slot, address, layout.byte_size())
                .unwrap();
            let encoded = &stream.dw[start..];
            assert_eq!(
                &encoded[..13],
                &[
                    0xc00b_6900,
                    registers[0],
                    base,
                    0,
                    0,
                    0,
                    info,
                    0,
                    0x0010_0038,
                    base,
                    0,
                    base,
                    0
                ]
            );
            assert_eq!(encoded.len(), 34);
            let values = [0, base_ext, base_ext, base_ext, 0, 0x3fc0ff, 0x0d00_0000];
            for ((packet, reg), value) in encoded[13..]
                .chunks_exact(3)
                .zip(&registers[1..])
                .zip(values)
            {
                assert_eq!(packet, &[0xc001_6900, *reg, value]);
            }
        }
        let before = stream.dw.clone();
        for slot in [8, u32::MAX] {
            assert!(
                srgb.bind_at(&mut stream, slot, 0x1000, srgb.byte_size())
                    .is_err()
            );
        }
        assert_eq!(stream.dw, before);
    }

    #[test]
    fn rejects_invalid_target_before_emitting() {
        let target = LinearRgba8Target::new(64, 32).unwrap();
        let mut stream = Stream::default();
        assert!(target.bind_at(&mut stream, 0, 0x1010, 8192).is_err());
        assert!(target.bind_at(&mut stream, 0, 0x1000, 4096).is_err());
        assert!(LinearRgba8Target::new(0, 32).is_err());
        assert!(stream.dw.is_empty());
    }
}
