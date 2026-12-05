//! GFX1036 passthrough NGG draws for triangle lists, strips, and 2D rectangles.
//! Register layout and desktop defaults come from the Mesa gfx103 database and a Raphael
//! RADV trace of a nonindexed interpolated triangle, with one linear RGBA8 color attachment.

use super::{
    LinearAlpha8Target, LinearColorTarget, LinearRgba8Target, TIMEOUT, graphics_ring,
    triangle_state,
};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device, Wait};
use crate::guest_indexed_vanity::{PS_SAMPLER_INDEX, Profile as VanityProfile};
use crate::guest_navigation_shader::{self as navigation, Profile as NavigationProfile};
use crate::pm4::{IndexType, Stream};
use std::time::Duration;

const GUEST_VERTEX_DATA_BYTES: u64 = 112;
const NATIVE_FENCE_MARKER: u32 = 2;
const RECTANGLE_DESCRIPTOR_BYTES: u64 = 32 * 16;
const RECTANGLE_METADATA_BYTES: u64 = 3 * 4;
const RECTANGLE_PS_ROOT_BYTES: u64 = 8;
const RECTANGLE_MAX_EXTRA_BUFFERS: usize = 4;
pub const ALPHA_RECTANGLE_PS_ROOT_BYTES: u64 = 0x48;
pub const ALPHA_RECTANGLE_PS_VGPRS: u32 = 12;
const COMPOSITE_GS_ROOT_BYTES: u64 = 0x38;
const COMPOSITE_PS_ROOT_BYTES: u64 = 0x30;
const COMPOSITE_MAX_EXTRA_BUFFERS: usize = 5;
const INDEXED_MAX_VERTEX_BUFFERS: usize = 3;
pub const INDEXED_TEXTURED_GS_VGPRS: u32 = 12;
pub const INDEXED_TEXTURED_PS_VGPRS: u32 = 8;
pub const INDEXED_IMAGE_LOAD_GS_VGPRS: u32 = 32;
pub const INDEXED_IMAGE_LOAD_PS_VGPRS: u32 = 12;
const INDEXED_TEXTURED_SAMPLER_SLOT: u32 = 5;
// Raphael RADV's ONE / ONE_MINUS_SRC_ALPHA ADD for both color and alpha.
const PREMULTIPLIED_BLEND: u32 = 0x4000_0501;
const SX_PREMULTIPLIED_BLEND: u32 = 0x0151_0151;
// SRC_ALPHA / ONE_MINUS_SRC_ALPHA RGB, ONE / ONE_MINUS_SRC_ALPHA alpha, both ADD.
const STRAIGHT_ALPHA_BLEND: u32 = 0x6501_0504;
const SX_STRAIGHT_ALPHA_BLEND: u32 = 0x0151_0154;
// SRC_ALPHA / ONE_MINUS_SRC_ALPHA ADD for both color and alpha.
const STRIP_BLEND: u32 = 0x6504_0504;
const SX_STRIP_BLEND: u32 = 0x0154_0154;
// SX_OPT_COMB_FCN values for both color and alpha.
const SX_BLEND_DISABLED: u32 = 0x0600_0600;

/// Host BO bindings for the three-vertex GFX1010 passthrough ABI supported by this path.
/// Shader programs start at the base of their BOs. The data range contains the compact
/// position/color records and is encoded into GS and PS user SGPRs using the host BO address.
pub struct NggDraw<'a, 'd, L = LinearRgba8Target> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub vertex_data: &'a Buffer<'d>,
    pub vertex_data_offset: u64,
    pub vertex_data_bytes: u64,
    pub target: &'a Buffer<'d>,
    pub layout: &'a L,
}

/// Executes a single-instance, nonindexed triangle with a negative-Y full-target viewport.
/// The shader pair uses wave64 NGG passthrough with GS allocation messages and exports one
/// position, one flat color varying and one FP16-packed MRT0 value. The caller initializes
/// the target if a specific background is needed.
///
/// # Safety
/// Shader BOs must contain audited GFX1036 executables for this exact ABI. The GS may read
/// the declared vertex data range, and the PS may read its varying through the hardware
/// interpolator. The programs must complete and must not access any other GPU resources.
pub unsafe fn draw_ngg(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDraw<'_, '_>,
) -> Result<Duration, String> {
    draw_guest_triangle(device, context, draw, &draw.layout.0, None)
}

/// Bindings for the captured startup fullscreen triangle targeting R8, RG16F or R16.
pub struct NggStartupColorDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub vertex_data: &'a Buffer<'d>,
    pub vertex_data_offset: u64,
    pub vertex_data_bytes: u64,
    pub target: &'a super::NativeStartupTarget<'d>,
}

/// Draw the captured passthrough triangle with standard red or red/green channel routing.
///
/// # Safety
/// The shader and resource requirements of [draw_ngg] apply. The caller must bind the
/// supported startup program and full-target geometry, and verify the readback pixels.
pub unsafe fn draw_ngg_startup_color(
    device: &Device,
    context: &Context<'_>,
    draw: &NggStartupColorDraw<'_, '_>,
) -> Result<Duration, String> {
    let target = draw.target;
    let bindings = NggDraw {
        geometry: draw.geometry,
        pixel: draw.pixel,
        vertex_data: draw.vertex_data,
        vertex_data_offset: draw.vertex_data_offset,
        vertex_data_bytes: draw.vertex_data_bytes,
        target: &target.buffer,
        layout: &target.layout,
    };
    draw_guest_triangle(device, context, &bindings, &target.layout, None)
}

/// Executes the measured fullscreen triangle into the one-byte alpha target.
///
/// # Safety
/// The shader and resource requirements of [draw_ngg] apply. The draw uses the
/// ordinary FP16_ABGR pixel export and routes its alpha component through CB0.
pub unsafe fn draw_ngg_alpha8_triangle(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDraw<'_, '_, LinearAlpha8Target>,
) -> Result<Duration, String> {
    validate_alpha8_extent(draw.layout)?;
    draw_guest_triangle(
        device,
        context,
        draw,
        &draw.layout.0,
        Some(Alpha8Blend::Replace),
    )
}

fn draw_guest_triangle<L>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDraw<'_, '_, L>,
    color_layout: &LinearColorTarget,
    alpha8_blend: Option<Alpha8Blend>,
) -> Result<Duration, String> {
    if draw.vertex_data_bytes != GUEST_VERTEX_DATA_BYTES {
        return Err(format!(
            "NGG vertex input requires {GUEST_VERTEX_DATA_BYTES} bytes"
        ));
    }
    if std::ptr::eq(draw.vertex_data, draw.target) {
        return Err("NGG vertex input and target must be distinct allocations".into());
    }
    let user_data = packed_vertex_data(
        draw.vertex_data.va,
        draw.vertex_data.size,
        draw.vertex_data_offset,
        draw.vertex_data_bytes,
    )?;
    submit_color_draw(
        device,
        context,
        Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: draw.layout,
            inputs: &[draw.vertex_data],
            geometry_user_data: [user_data[0], user_data[1], 0, 0, 0, 0, 0, 0],
            pixel_user_data: &user_data,
            indices: None,
            program: Program::GuestAlloc,
        },
        color_layout,
        alpha8_blend,
    )
}

/// A readable host GPU subrange for a shader user-data pointer.
#[derive(Clone, Copy)]
pub struct NggDataRange<'a, 'd> {
    pub buffer: &'a Buffer<'d>,
    pub offset: u64,
    pub bytes: u64,
}

impl NggDataRange<'_, '_> {
    pub(super) fn pointer(
        &self,
        name: &str,
        alignment: u64,
        minimum_bytes: u64,
    ) -> Result<[u32; 2], String> {
        pointer_user_data(
            self.buffer.va,
            self.buffer.size,
            self.offset,
            self.bytes,
            alignment,
            minimum_bytes,
        )
        .ok_or_else(|| {
            format!(
                "NGG {name} requires an aligned host BO range of at least {minimum_bytes} bytes"
            )
        })
    }
}

/// Host-owned bindings for a three-corner rectangle with an explicitly allocating wave64
/// geometry shader, two PARAM exports, and one perspective-center pixel interpolant.
pub struct NggRectangleDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub target: &'a Buffer<'d>,
    pub layout: &'a LinearRgba8Target,
    pub gs_descriptors: NggDataRange<'a, 'd>,
    pub gs_metadata: NggDataRange<'a, 'd>,
    pub ps_root: NggDataRange<'a, 'd>,
    /// BOs referenced indirectly through the table or PS root, such as vertex data and constants.
    pub extra_buffers: &'a [&'a Buffer<'d>],
}

/// Back-face culling state for the native 2D rectangle pipeline.
#[derive(Clone, Copy)]
pub enum RectangleCull {
    Back,
    None,
}

/// Executes one back-face-culled rectangle into a caller-owned linear RGBA8 target.
/// The safety and resource requirements are those of [draw_ngg_rectangle_with_cull].
///
/// # Safety
/// Both shaders and their complete reachable resources must be audited for this draw.
pub unsafe fn draw_ngg_rectangle(
    device: &Device,
    context: &Context<'_>,
    draw: &NggRectangleDraw<'_, '_>,
) -> Result<Duration, String> {
    unsafe { draw_ngg_rectangle_with_cull(device, context, draw, RectangleCull::Back) }
}

/// Executes one depth-disabled, unblended rectangle into a caller-owned linear RGBA8 target.
/// The existing contents of the surface are preserved outside the rendered area.
///
/// # Safety
/// Both programs must be audited GFX1036 executables for this register and user SGPR layout.
/// All accessed ranges, including every indirect address encoded in a descriptor or a root table,
/// must be within the corresponding bound BO. The caller audits descriptor semantics, metadata
/// indices and shader termination. The programs may only write the declared color export.
pub unsafe fn draw_ngg_rectangle_with_cull(
    device: &Device,
    context: &Context<'_>,
    draw: &NggRectangleDraw<'_, '_>,
    cull: RectangleCull,
) -> Result<Duration, String> {
    draw_rectangle_profile(device, context, draw, Program::GuestRectangle(cull))
}

/// Execute the measured dual-alpha rectangle with two sampled image descriptors in the PS root.
///
/// # Safety
/// The caller must audit shader code and every indirectly accessed range. Include both sampled
/// image BOs and all vertex and scalar data referenced indirectly by the roots in `extra_buffers`.
pub unsafe fn draw_ngg_alpha_rectangle(
    device: &Device,
    context: &Context<'_>,
    draw: &NggRectangleDraw<'_, '_>,
) -> Result<Duration, String> {
    if draw.layout.extent() != [3840, 2160] {
        return Err("NGG dual-alpha rectangle requires a 3840x2160 target".into());
    }
    draw_rectangle_profile(device, context, draw, Program::GuestAlphaRectangle)
}

fn draw_rectangle_profile(
    device: &Device,
    context: &Context<'_>,
    draw: &NggRectangleDraw<'_, '_>,
    program: Program,
) -> Result<Duration, String> {
    let (root_bytes, indirect_capacity) = match program {
        Program::GuestAlphaRectangle => (
            ALPHA_RECTANGLE_PS_ROOT_BYTES,
            RECTANGLE_MAX_EXTRA_BUFFERS + 2,
        ),
        _ => (RECTANGLE_PS_ROOT_BYTES, RECTANGLE_MAX_EXTRA_BUFFERS),
    };
    if draw.extra_buffers.len() > indirect_capacity {
        return Err(format!(
            "NGG rectangle supports at most {indirect_capacity} indirectly accessed BOs"
        ));
    }
    let [gs0, gs1] =
        draw.gs_descriptors
            .pointer("GS descriptors", 16, RECTANGLE_DESCRIPTOR_BYTES)?;
    let [gs2, gs3] = draw
        .gs_metadata
        .pointer("GS metadata", 8, RECTANGLE_METADATA_BYTES)?;
    let pixel_user_data = draw.ps_root.pointer("PS root", 8, root_bytes)?;
    let mut inputs = vec![
        draw.gs_descriptors.buffer,
        draw.gs_metadata.buffer,
        draw.ps_root.buffer,
    ];
    inputs.extend_from_slice(draw.extra_buffers);

    submit(
        device,
        context,
        Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: draw.layout,
            inputs: &inputs,
            geometry_user_data: [gs0, gs1, gs2, gs3, 0, 0, 0, 0],
            pixel_user_data: &pixel_user_data,
            indices: None,
            program,
        },
    )
}

/// Host BO bindings for a premultiplied, textured three-corner rectangle with two interpolants.
pub struct NggCompositeDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub target: &'a Buffer<'d>,
    pub layout: &'a LinearRgba8Target,
    pub gs_root: NggDataRange<'a, 'd>,
    pub gs_descriptors: NggDataRange<'a, 'd>,
    pub gs_metadata: NggDataRange<'a, 'd>,
    pub ps_root: NggDataRange<'a, 'd>,
    pub texture: NggDataRange<'a, 'd>,
    /// Other BOs reached through the GS root and vertex descriptors.
    pub extra_buffers: &'a [&'a Buffer<'d>],
}

/// Composites one depth-disabled rectangle over the existing linear RGBA8 target.
/// Color and alpha use ADD with source ONE and destination ONE_MINUS_SRC_ALPHA.
///
/// # Safety
/// The shader executables and every descriptor must be audited for this profile. All shader reads
/// must be covered by the supplied BO ranges. The T# in the PS root must describe the declared
/// texture range, including its footprint and format. The programs must terminate and the only
/// resulting memory writes are the target's blended pixels.
pub unsafe fn draw_ngg_composite(
    device: &Device,
    context: &Context<'_>,
    draw: &NggCompositeDraw<'_, '_>,
) -> Result<Duration, String> {
    if draw.extra_buffers.len() > COMPOSITE_MAX_EXTRA_BUFFERS {
        return Err("NGG composite supports at most five additional indirect BOs".into());
    }
    let [gs0, gs1] = draw
        .gs_root
        .pointer("GS root", 8, COMPOSITE_GS_ROOT_BYTES)?;
    let [gs2, gs3] =
        draw.gs_descriptors
            .pointer("GS descriptors", 16, RECTANGLE_DESCRIPTOR_BYTES)?;
    let [gs4, gs5] = draw
        .gs_metadata
        .pointer("GS metadata", 8, RECTANGLE_METADATA_BYTES)?;
    let pixel_user_data = draw
        .ps_root
        .pointer("PS root", 8, COMPOSITE_PS_ROOT_BYTES)?;
    draw.texture.pointer("texture surface", 256, 4)?;
    let mut inputs = vec![
        draw.gs_root.buffer,
        draw.gs_descriptors.buffer,
        draw.gs_metadata.buffer,
        draw.ps_root.buffer,
        draw.texture.buffer,
    ];
    inputs.extend_from_slice(draw.extra_buffers);
    submit(
        device,
        context,
        Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: draw.layout,
            inputs: &inputs,
            geometry_user_data: [gs0, gs1, gs2, gs3, gs4, gs5, 0, 0],
            pixel_user_data: &pixel_user_data,
            indices: None,
            program: Program::GuestComposite,
        },
    )
}

/// Supported resource layouts for the four-vertex textured NGG triangle strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NggStripProfile {
    /// Three single-channel 2D planes and an optional 3D lookup table.
    ColorLookup,
    /// A single 2D color texture.
    Composite,
}

impl NggStripProfile {
    /// Minimum byte extent of the shared GS and PS root table.
    pub const fn root_bytes(self) -> u64 {
        match self {
            Self::ColorLookup => 0xa0,
            Self::Composite => COMPOSITE_GS_ROOT_BYTES,
        }
    }

    fn validate_inputs(self, textures: usize, extra_buffers: usize) -> Result<(), String> {
        let texture_counts = match self {
            Self::ColorLookup => 3..=4,
            Self::Composite => 1..=1,
        };
        if !texture_counts.contains(&textures) {
            return Err(format!(
                "NGG {self:?} strip requires {texture_counts:?} texture BO ranges"
            ));
        }
        let limit = match self {
            Self::ColorLookup => 6,
            Self::Composite => COMPOSITE_MAX_EXTRA_BUFFERS,
        };
        if extra_buffers > limit {
            return Err(format!(
                "NGG {self:?} strip supports at most {limit} extra BOs"
            ));
        }
        Ok(())
    }
}

/// Wave64 VGPR allocations for the audited strip shaders, including lowering temporaries.
pub const STRIP_GS_VGPRS: u32 = 16;
pub const STRIP_PS_VGPRS: u32 = 32;

/// Host BO bindings for a four-vertex strip with one RGBA8 target and two smooth inputs.
pub struct NggStripDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub target: &'a Buffer<'d>,
    pub layout: &'a LinearRgba8Target,
    /// GS USER_DATA[0:1] and PS USER_DATA[0:1] point at this same table.
    pub shared_root: NggDataRange<'a, 'd>,
    pub gs_descriptors: NggDataRange<'a, 'd>,
    pub gs_metadata: NggDataRange<'a, 'd>,
    pub textures: &'a [NggDataRange<'a, 'd>],
    /// BOs referenced through user-data tables or vertex descriptors.
    pub extra_buffers: &'a [&'a Buffer<'d>],
}

/// Blends one depth-disabled, four-vertex NGG triangle strip over a linear RGBA8 target.
/// Both RGBA blend equations use ADD with source SRC_ALPHA and destination ONE_MINUS_SRC_ALPHA.
///
/// # Safety
/// Both shaders must implement the specified GFX1036 wave64 ABI, explicitly allocate NGG
/// output, and fit the native VGPR allocations. The caller must validate the vertex reads and
/// every indirect address and texture footprint against the listed BO ranges. The optional LUT
/// must be bound whenever the shader can reach its sample. The programs must terminate and may
/// write only the declared color export.
pub unsafe fn draw_ngg_strip(
    device: &Device,
    context: &Context<'_>,
    draw: &NggStripDraw<'_, '_>,
    profile: NggStripProfile,
) -> Result<Duration, String> {
    profile.validate_inputs(draw.textures.len(), draw.extra_buffers.len())?;
    let root = draw
        .shared_root
        .pointer("shared strip root", 8, profile.root_bytes())?;
    let [gs2, gs3] =
        draw.gs_descriptors
            .pointer("GS descriptors", 16, RECTANGLE_DESCRIPTOR_BYTES)?;
    let [gs4, gs5] = draw
        .gs_metadata
        .pointer("GS metadata", 8, RECTANGLE_METADATA_BYTES)?;
    let mut inputs = vec![
        draw.shared_root.buffer,
        draw.gs_descriptors.buffer,
        draw.gs_metadata.buffer,
    ];
    for texture in draw.textures {
        texture.pointer("strip texture", 256, 4)?;
        inputs.push(texture.buffer);
    }
    inputs.extend_from_slice(draw.extra_buffers);

    submit(
        device,
        context,
        Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: draw.layout,
            inputs: &inputs,
            geometry_user_data: [root[0], root[1], gs2, gs3, gs4, gs5, 0, 0],
            pixel_user_data: &root,
            indices: None,
            program: Program::GuestStrip,
        },
    )
}

/// Supported resource layouts for audited wave64 indexed NGG triangle lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NggIndexedProfile {
    /// Two parameters with a fixed 32-byte GS constant range.
    FixedTwoParams,
    /// Two parameters with an 8 KiB GS constant table.
    TableTwoParams,
    /// Four parameters with a 16 KiB GS constant table.
    TableFourParams,
    /// Four parameters with a fixed 64-byte GS constant range.
    FixedFourParams,
}

#[derive(Clone, Copy)]
pub(super) struct IndexedProfileLayout {
    gs_vgprs: u32,
    ps_vgprs: u32,
    parameter_count: usize,
    pixel_input_mask: u32,
    constants_bytes: u64,
    constants_alignment: u64,
    root_bytes: u64,
    metadata_bytes: u64,
    raster: IndexedRaster,
}

#[derive(Clone, Copy)]
enum IndexedRaster {
    Standard,
    Vanity,
    Fullscreen,
}

const INDEXED_TEXTURED_LAYOUT: IndexedProfileLayout = IndexedProfileLayout {
    gs_vgprs: INDEXED_TEXTURED_GS_VGPRS,
    ps_vgprs: INDEXED_TEXTURED_PS_VGPRS,
    parameter_count: 2,
    pixel_input_mask: 2,
    constants_bytes: 64,
    constants_alignment: 16,
    root_bytes: 40,
    metadata_bytes: 8,
    raster: IndexedRaster::Standard,
};

const INDEXED_IMAGE_LOAD_LAYOUT: IndexedProfileLayout = IndexedProfileLayout {
    gs_vgprs: INDEXED_IMAGE_LOAD_GS_VGPRS,
    ps_vgprs: INDEXED_IMAGE_LOAD_PS_VGPRS,
    parameter_count: 4,
    pixel_input_mask: 0x302, // Perspective center plus floating-point X/Y position.
    constants_bytes: 16 * 1024,
    constants_alignment: 8,
    root_bytes: 0x50,
    metadata_bytes: RECTANGLE_METADATA_BYTES,
    raster: IndexedRaster::Standard,
};

impl NggIndexedProfile {
    const fn layout(self) -> IndexedProfileLayout {
        let (gs_vgprs, ps_vgprs, parameter_count, constants_bytes) = match self {
            Self::FixedTwoParams => (16, 8, 2, 32),
            Self::TableTwoParams => (24, 8, 2, 8 * 1024),
            Self::TableFourParams => (32, 16, 4, 16 * 1024),
            Self::FixedFourParams => (24, 16, 4, 64),
        };
        IndexedProfileLayout {
            gs_vgprs,
            ps_vgprs,
            parameter_count,
            pixel_input_mask: 2,
            constants_bytes,
            constants_alignment: 8,
            root_bytes: 8,
            metadata_bytes: RECTANGLE_METADATA_BYTES,
            raster: IndexedRaster::Standard,
        }
    }

    /// Minimum captured byte extent of the range reached by the GS constant root.
    pub const fn constants_bytes(self) -> u64 {
        self.layout().constants_bytes
    }

    /// Native wave64 VGPR allocation for the lowered geometry shader.
    pub const fn gs_vgprs(self) -> u32 {
        self.layout().gs_vgprs
    }
}

/// Audited input bindings for an indexed NGG triangle list with straight-alpha blending.
pub struct NggIndexedDraw<'a, 'd, L = LinearRgba8Target> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub target: &'a Buffer<'d>,
    pub layout: &'a L,
    /// The available packed, little-endian unsigned 16-bit index data.
    pub indices: NggDataRange<'a, 'd>,
    pub index_count: u32,
    /// Use None only after verifying the shader overwrites both initial SGPRs before use.
    pub gs_global: Option<NggDataRange<'a, 'd>>,
    pub gs_constants_root: NggDataRange<'a, 'd>,
    pub gs_descriptors: NggDataRange<'a, 'd>,
    pub gs_metadata: NggDataRange<'a, 'd>,
    /// The constants or table read indirectly through gs_constants_root.
    pub gs_constants: NggDataRange<'a, 'd>,
    pub vertex_buffers: &'a [&'a Buffer<'d>],
}

/// Indexed triangle bindings with a 40-byte GS/PS resource table and two GS fetch entries.
pub struct NggIndexedTexturedDraw<'a, 'd> {
    /// The shared resource table is `gs_constants_root` and its 64-byte matrix is `gs_constants`.
    pub draw: NggIndexedDraw<'a, 'd>,
    /// A 16-byte buffer descriptor for the sampler table.
    pub ps_global: NggDataRange<'a, 'd>,
    /// The complete 16-byte sampler at offset 0x50 from the buffer descriptor's base.
    pub sampler: NggDataRange<'a, 'd>,
    /// The native texture addressed by the 32-byte descriptor at shared resource table +0x8.
    pub texture: NggDataRange<'a, 'd>,
}

/// Indexed bindings for a pixel shader that reads two-dimensional images at pixel coordinates.
pub struct NggIndexedImageLoadDraw<'a, 'd> {
    /// The shared `gs_constants_root` is 0x50 bytes and its +0x8 pointer addresses `gs_constants`.
    pub draw: NggIndexedDraw<'a, 'd>,
    /// The 32-byte scalar block addressed by the pointer at the shared root.
    pub ps_constants: NggDataRange<'a, 'd>,
    /// Required image at shared root +0x30, followed by the conditionally read image at +0x10.
    pub images: &'a [NggDataRange<'a, 'd>],
}

/// The measured dithered pixel shader addresses a frame scalar and a tiled 2D noise array.
pub struct NggIndexedVanityDither<'a, 'd> {
    pub frame: NggDataRange<'a, 'd>,
    pub noise: NggDataRange<'a, 'd>,
}

/// Checked native resources for the captured indexed vanity shader family.
pub struct NggIndexedVanityDraw<'a, 'd, L = LinearRgba8Target> {
    pub draw: NggIndexedDraw<'a, 'd, L>,
    pub ps_global: NggDataRange<'a, 'd>,
    pub sampler: NggDataRange<'a, 'd>,
    pub texture: NggDataRange<'a, 'd>,
    pub dither: Option<NggIndexedVanityDither<'a, 'd>>,
}

/// Indexed overlay drawing with the checked sampler and ordered A8 texture.
pub struct NggIndexedNavigationDraw<'a, 'd> {
    pub draw: NggIndexedDraw<'a, 'd>,
    pub ps_global: NggDataRange<'a, 'd>,
    pub sampler: NggDataRange<'a, 'd>,
    pub static_alpha: Option<NggDataRange<'a, 'd>>,
    pub ordered_alpha: NggDataRange<'a, 'd>,
}

fn indexed_navigation_layout(profile: NavigationProfile) -> IndexedProfileLayout {
    let [gs_vgprs, ps_vgprs] = profile.native_vgprs();
    IndexedProfileLayout {
        gs_vgprs,
        ps_vgprs,
        parameter_count: profile.parameter_count(),
        pixel_input_mask: 2,
        constants_bytes: profile.constant_bytes() as u64,
        constants_alignment: 16,
        root_bytes: profile.srt_bytes() as u64,
        metadata_bytes: RECTANGLE_METADATA_BYTES,
        raster: IndexedRaster::Fullscreen,
    }
}

fn indexed_vanity_layout(profile: VanityProfile) -> IndexedProfileLayout {
    let [gs_vgprs, ps_vgprs] = profile.native_vgprs();
    let (parameter_count, pixel_input_mask) = match profile {
        VanityProfile::Dithered => (4, 0x302),
        VanityProfile::DitheredTexture => (2, 0x302),
        VanityProfile::Color => (4, 2),
        VanityProfile::AlphaMask => (2, 2),
    };
    IndexedProfileLayout {
        gs_vgprs,
        ps_vgprs,
        parameter_count,
        pixel_input_mask,
        constants_bytes: profile.gs_constants_bytes() as u64,
        constants_alignment: 4,
        root_bytes: profile.srt_bytes() as u64,
        metadata_bytes: (profile.vertex_attributes() * 4) as u64,
        raster: IndexedRaster::Vanity,
    }
}

#[cfg(test)]
#[test]
fn indexed_vanity_preserves_measured_pipeline_routes() {
    for (profile, expected_ps, count, constants, roots, metadata) in [
        (VanityProfile::Dithered, 0x302, 4, 96, 80, 8),
        (VanityProfile::DitheredTexture, 0x302, 2, 64, 80, 8),
        (VanityProfile::Color, 2, 4, 96, 40, 8),
        (VanityProfile::AlphaMask, 2, 2, 64, 40, 12),
    ] {
        let layout = indexed_vanity_layout(profile);
        assert_eq!(layout.constants_bytes, constants);
        assert_eq!(layout.root_bytes, roots);
        assert_eq!(layout.metadata_bytes, metadata);
        let program = Program::GuestIndexed(layout);
        let mut stream = Stream::default();
        emit_shaders(
            &mut stream,
            0x1000_0000,
            0x1001_0000,
            [0; 8],
            &[1, 2, 3, 4, 5],
            program,
        );
        emit_raster_for_extent(&mut stream, [3840, 2160], program);
        for packet in [
            [0xc002_6900, 0x204, 0x0008_0000, 0x0100_0248],
            [0xc002_6900, 0x1b3, expected_ps, expected_ps],
        ] {
            assert!(stream.dw.windows(4).any(|p| p == packet));
        }
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_6900, 0x1b6, count])
        );
        assert!(
            stream
                .dw
                .windows(7)
                .any(|p| p == [0xc005_7600, 0x0c, 1, 2, 3, 4, 5])
        );
    }
}

/// Execute a one-instance NGG triangle list over the existing linear RGBA8 target.
/// Depth and stencil are disabled. The PS uses two perspective-center interpolants and no
/// user SGPRs. RGB uses straight alpha and the separate alpha equation uses source ONE.
///
/// # Safety
/// The programs must implement this wave64 register layout. The caller must audit the indices,
/// fetch metadata, effective vertex reads and indirect constant address against the supplied BOs.
/// Shader reads must stay within those ranges and the only writes must be the color export.
pub unsafe fn draw_ngg_indexed(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedDraw<'_, '_>,
) -> Result<Duration, String> {
    // SAFETY: the advertised two-interpolant, fixed-constant ABI is this profile.
    unsafe { draw_ngg_indexed_profile(device, context, draw, NggIndexedProfile::FixedTwoParams) }
}

/// Execute an audited indexed profile with the same raster and blend state as
/// [draw_ngg_indexed]. The PS has no user SGPRs.
///
/// # Safety
/// Both programs must implement the selected resource and wave64 register layout. The caller
/// must validate the indices, fetch metadata, and all shader addresses against the supplied
/// BOs. With a table profile, this includes bounding every shader-computed table offset.
/// The programs must terminate and their only writes must be the color export.
pub unsafe fn draw_ngg_indexed_profile(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedDraw<'_, '_>,
    profile: NggIndexedProfile,
) -> Result<Duration, String> {
    submit_indexed(device, context, draw, profile.layout(), &[], &[])
}

/// Fixed-function alpha equations for the measured A8 color draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha8Blend {
    Replace,
    SourceOver,
}

/// Execute the four-interpolant indexed draw into an initialized one-byte alpha target.
///
/// # Safety
/// The shader and range requirements of [draw_ngg_indexed_profile] apply for
/// [NggIndexedProfile::FixedFourParams]. The selected blend must match the guest state.
pub unsafe fn draw_ngg_alpha8_indexed(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedDraw<'_, '_, LinearAlpha8Target>,
    blend: Alpha8Blend,
) -> Result<Duration, String> {
    validate_alpha8_extent(draw.layout)?;
    submit_indexed_for_layout(
        device,
        context,
        draw,
        NggIndexedProfile::FixedFourParams.layout(),
        &[],
        &[],
        (&draw.layout.0, Some(blend)),
    )
}

fn validate_alpha8_extent(layout: &LinearAlpha8Target) -> Result<(), String> {
    if layout.extent() != [3840, 2160] {
        return Err("NGG A8 draw requires the measured 3840x2160 target".into());
    }
    Ok(())
}

/// Draws the textured, two-parameter indexed profile with the existing straight-alpha blend.
///
/// # Safety
/// The caller must audit the shader pair and all direct and indirect reads, including that
/// the sampler and texture descriptors address the declared BO ranges with compatible
/// formats and extents. Neither shader may write memory or export outside the color target.
pub unsafe fn draw_ngg_indexed_textured(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedTexturedDraw<'_, '_>,
) -> Result<Duration, String> {
    let [ps0, ps1] = draw
        .ps_global
        .pointer("PS global sampler descriptor", 8, 16)?;
    let [ps2, ps3] = draw.draw.gs_constants_root.pointer(
        "shared GS/PS root",
        8,
        INDEXED_TEXTURED_LAYOUT.root_bytes,
    )?;
    draw.sampler.pointer("PS sampler slot", 16, 16)?;
    draw.texture.pointer("PS texture surface", 256, 4)?;
    submit_indexed(
        device,
        context,
        &draw.draw,
        INDEXED_TEXTURED_LAYOUT,
        &[ps0, ps1, ps2, ps3, INDEXED_TEXTURED_SAMPLER_SLOT],
        &[
            draw.ps_global.buffer,
            draw.sampler.buffer,
            draw.texture.buffer,
        ],
    )
}

/// Draws the four-parameter indexed profile with perspective-center and pixel-position inputs.
///
/// # Safety
/// The caller must audit the shader pair and every memory read, including the geometry table
/// indices and the image descriptors. The pixel shader must overwrite its first two user
/// registers before reading them. Omit the second image only when its load cannot be reached.
/// Both programs must terminate with writes confined to the declared color export.
pub unsafe fn draw_ngg_indexed_image_load(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedImageLoadDraw<'_, '_>,
) -> Result<Duration, String> {
    if !matches!(draw.images.len(), 1 | 2) {
        return Err("NGG indexed image loads require one or two bound images".into());
    }
    let [ps2, ps3] = draw.draw.gs_constants_root.pointer(
        "shared GS/PS root",
        8,
        INDEXED_IMAGE_LOAD_LAYOUT.root_bytes,
    )?;
    draw.ps_constants.pointer("PS scalar constants", 8, 32)?;
    let mut inputs = vec![draw.ps_constants.buffer];
    for image in draw.images {
        image.pointer("PS image surface", 256, 1)?;
        inputs.push(image.buffer);
    }
    submit_indexed(
        device,
        context,
        &draw.draw,
        INDEXED_IMAGE_LOAD_LAYOUT,
        &[0, 0, ps2, ps3],
        &inputs,
    )
}

/// Draw the audited vanity triangle list with its original blend and raster modes.
///
/// # Safety
/// Both programs must match the selected audited vanity profile. The caller proves all vertex
/// reads, scalar pointers, texture layouts, and the selected sampler contents against the BOs.
/// The shader pair must terminate without memory writes, with only its declared color export.
pub unsafe fn draw_ngg_indexed_vanity(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedVanityDraw<'_, '_>,
    profile: VanityProfile,
) -> Result<Duration, String> {
    submit_vanity_for_layout(device, context, draw, profile, (&draw.draw.layout.0, None))
}

/// Draw the six-index, dithered vanity overlay into an initialized 4K A8 attachment.
///
/// # Safety
/// The shader and range requirements of [draw_ngg_indexed_vanity] apply for
/// the two dithered vanity profiles. The caller establishes the measured A8 raster state.
pub unsafe fn draw_ngg_indexed_vanity_alpha8(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedVanityDraw<'_, '_, LinearAlpha8Target>,
    profile: VanityProfile,
) -> Result<Duration, String> {
    submit_vanity_for_layout(
        device,
        context,
        draw,
        profile,
        (&draw.draw.layout.0, Some(Alpha8Blend::SourceOver)),
    )
}

fn submit_vanity_for_layout<'d, L>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedVanityDraw<'_, 'd, L>,
    profile: VanityProfile,
    output: (&LinearColorTarget, Option<Alpha8Blend>),
) -> Result<Duration, String> {
    let alpha8 = output.1.is_some();
    let count_valid = if alpha8 {
        matches!(
            profile,
            VanityProfile::Dithered | VanityProfile::DitheredTexture
        ) && draw.draw.index_count == 6
            && draw.draw.indices.bytes == 12
    } else {
        profile == VanityProfile::AlphaMask || draw.draw.index_count == 30
    };
    if !count_valid
        || output.0.extent() != [3840, 2160]
        || draw.draw.gs_global.is_some()
        || profile.uses_noise() != draw.dither.is_some()
    {
        return Err("NGG indexed vanity draw differs from its measured profile".into());
    }
    let mut layout = indexed_vanity_layout(profile);
    if alpha8 {
        layout.raster = IndexedRaster::Fullscreen;
    }
    let [ps0, ps1] = draw
        .ps_global
        .pointer("vanity PS sampler table descriptor", 16, 16)?;
    let [ps2, ps3] =
        draw.draw
            .gs_constants_root
            .pointer("vanity shared root", 8, layout.root_bytes)?;
    draw.sampler.pointer("vanity sampler slot", 16, 16)?;
    draw.texture.pointer("vanity sampled texture", 256, 1)?;
    let mut inputs = vec![
        draw.ps_global.buffer,
        draw.sampler.buffer,
        draw.texture.buffer,
    ];
    if let Some(dither) = &draw.dither {
        dither.frame.pointer("vanity frame scalar", 4, 4)?;
        dither.noise.pointer("vanity noise array", 256, 1)?;
        inputs.extend([dither.frame.buffer, dither.noise.buffer]);
    }
    submit_indexed_for_layout(
        device,
        context,
        &draw.draw,
        layout,
        &[ps0, ps1, ps2, ps3, PS_SAMPLER_INDEX],
        &inputs,
        output,
    )
}

/// Draws the verified setup overlay with the original source-over alpha equations.
///
/// # Safety
/// The caller must validate the digest-bound shaders, indexed reads and all bound
/// resource bytes. The PS SRT must refer to these native alpha textures with the
/// checked sampler; the GS table profile must have normalized unsigned Z data.
pub unsafe fn draw_ngg_indexed_navigation(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedNavigationDraw<'_, '_>,
    profile: NavigationProfile,
) -> Result<Duration, String> {
    if draw.draw.layout.extent() != navigation::EXTENT
        || draw.draw.layout.0.format != super::ColorTargetFormat::Rgba8Unorm
        || draw.draw.index_count > navigation::MAX_INDICES
        || draw.draw.gs_global.is_some()
        || draw.static_alpha.is_some() != (profile == NavigationProfile::DualAlpha)
    {
        return Err("NGG navigation draw differs from the measured profile".into());
    }
    let layout = indexed_navigation_layout(profile);
    let [s0, s1] = draw
        .ps_global
        .pointer("navigation PS sampler descriptor", 16, 16)?;
    let [s2, s3] =
        draw.draw
            .gs_constants_root
            .pointer("navigation shared root", 8, layout.root_bytes)?;
    draw.sampler.pointer("navigation PS sampler slot", 16, 16)?;
    draw.ordered_alpha.pointer(
        "navigation ordered alpha",
        256,
        navigation::ORDERED_ALPHA_BYTES as u64,
    )?;
    let mut inputs = vec![
        draw.ps_global.buffer,
        draw.sampler.buffer,
        draw.ordered_alpha.buffer,
    ];
    if let Some(texture) = draw.static_alpha {
        texture.pointer(
            "navigation static alpha",
            256,
            navigation::STATIC_ALPHA_BYTES as u64,
        )?;
        inputs.push(texture.buffer);
    }
    submit_indexed(
        device,
        context,
        &draw.draw,
        layout,
        &[s0, s1, s2, s3, navigation::SAMPLER_INDEX],
        &inputs,
    )
}

fn submit_indexed<'d>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedDraw<'_, 'd>,
    profile: IndexedProfileLayout,
    pixel_user_data: &[u32],
    pixel_inputs: &[&Buffer<'d>],
) -> Result<Duration, String> {
    submit_indexed_for_layout(
        device,
        context,
        draw,
        profile,
        pixel_user_data,
        pixel_inputs,
        (&draw.layout.0, None),
    )
}

fn submit_indexed_for_layout<'d, L>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndexedDraw<'_, 'd, L>,
    profile: IndexedProfileLayout,
    pixel_user_data: &[u32],
    pixel_inputs: &[&Buffer<'d>],
    (color_layout, alpha8_blend): (&LinearColorTarget, Option<Alpha8Blend>),
) -> Result<Duration, String> {
    if draw.vertex_buffers.len() > INDEXED_MAX_VERTEX_BUFFERS {
        return Err("NGG indexed draw supports at most three vertex BOs".into());
    }
    let available = indexed_available(draw.indices.bytes, draw.index_count)?;
    draw.indices.pointer("U16 indices", 2, 2)?;
    let [gs0, gs1] = draw
        .gs_global
        .map(|range| range.pointer("GS global table", 8, 8))
        .transpose()?
        .unwrap_or([0; 2]);
    let [gs2, gs3] = draw
        .gs_constants_root
        .pointer("GS constants root", 8, profile.root_bytes)?;
    let [gs4, gs5] =
        draw.gs_descriptors
            .pointer("GS descriptors", 16, RECTANGLE_DESCRIPTOR_BYTES)?;
    let [gs6, gs7] = draw
        .gs_metadata
        .pointer("GS metadata", 8, profile.metadata_bytes)?;
    draw.gs_constants.pointer(
        "GS constants",
        profile.constants_alignment,
        profile.constants_bytes,
    )?;
    let mut inputs = vec![
        draw.gs_constants_root.buffer,
        draw.gs_descriptors.buffer,
        draw.gs_metadata.buffer,
        draw.gs_constants.buffer,
        draw.indices.buffer,
    ];
    inputs.extend(draw.gs_global.map(|range| range.buffer));
    inputs.extend_from_slice(draw.vertex_buffers);
    inputs.extend_from_slice(pixel_inputs);
    submit_color_draw(
        device,
        context,
        Bindings {
            geometry: draw.geometry,
            pixel: draw.pixel,
            target: draw.target,
            layout: draw.layout,
            inputs: &inputs,
            geometry_user_data: [gs0, gs1, gs2, gs3, gs4, gs5, gs6, gs7],
            pixel_user_data,
            indices: Some(IndexedBindings {
                buffer: draw.indices.buffer,
                offset: draw.indices.offset,
                available,
                count: draw.index_count,
            }),
            program: Program::GuestIndexed(profile),
        },
        color_layout,
        alpha8_blend,
    )
}

fn indexed_available(bytes: u64, count: u32) -> Result<u32, String> {
    let available =
        u32::try_from(bytes / 2).map_err(|_| "NGG U16 index capacity exceeds a dword")?;
    if !bytes.is_multiple_of(2) || count == 0 || !count.is_multiple_of(3) || count > available {
        return Err(
            "NGG indexed draw requires complete U16 triangles within the index range".into(),
        );
    }
    Ok(available)
}

#[derive(Clone, Copy)]
pub(super) enum Program {
    GuestAlloc,
    GuestRectangle(RectangleCull),
    GuestAlphaRectangle,
    GuestComposite,
    GuestStrip,
    GuestIndexed(IndexedProfileLayout),
    GuestMrt,
    GuestMaterial,
    GuestMaterialMrt2,
    GuestBlur,
    GuestFullscreenFp16,
    GuestProcedural {
        ps_vgprs: u32,
        color_exports: u32,
        shader_mask: u32,
    },
    RadV,
}

pub(super) struct IndexedBindings<'a, 'd> {
    buffer: &'a Buffer<'d>,
    offset: u64,
    available: u32,
    count: u32,
}

pub(super) struct Bindings<'a, 'd, L = LinearRgba8Target> {
    pub(super) geometry: &'a Buffer<'d>,
    pub(super) pixel: &'a Buffer<'d>,
    pub(super) target: &'a Buffer<'d>,
    pub(super) layout: &'a L,
    pub(super) inputs: &'a [&'a Buffer<'d>],
    pub(super) geometry_user_data: [u32; 8],
    pub(super) pixel_user_data: &'a [u32],
    pub(super) indices: Option<IndexedBindings<'a, 'd>>,
    pub(super) program: Program,
}

pub(super) fn submit(
    device: &Device,
    context: &Context<'_>,
    draw: Bindings<'_, '_>,
) -> Result<Duration, String> {
    let layout = &draw.layout.0;
    submit_color_draw(device, context, draw, layout, None)
}

fn submit_color_draw<L>(
    device: &Device,
    context: &Context<'_>,
    draw: Bindings<'_, '_, L>,
    color_layout: &LinearColorTarget,
    alpha8_blend: Option<Alpha8Blend>,
) -> Result<Duration, String> {
    let gs = shader_base(draw.geometry)?;
    let ps = shader_base(draw.pixel)?;
    let output_addresses = [gs, ps, draw.target.va];
    if gs == ps
        || [gs, ps].contains(&draw.target.va)
        || draw
            .inputs
            .iter()
            .any(|input| output_addresses.contains(&input.va))
    {
        return Err(
            "NGG shader and render target BOs must be distinct from each other and inputs".into(),
        );
    }

    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    acquire_memory(&mut stream);
    emit_shaders(
        &mut stream,
        gs,
        ps,
        draw.geometry_user_data,
        draw.pixel_user_data,
        draw.program,
    );
    emit_raster_for_extent(&mut stream, color_layout.extent(), draw.program);
    if let Some(blend) = alpha8_blend {
        emit_alpha8_state(&mut stream, draw.program, blend);
    }
    color_layout.bind(&mut stream, draw.target)?;
    match draw.program {
        Program::GuestRectangle(_) | Program::GuestAlphaRectangle | Program::GuestComposite => {
            stream.draw_rectangle()
        }
        Program::GuestStrip => stream.draw_quad_strip(),
        Program::GuestIndexed(_) => {
            let indices = draw
                .indices
                .ok_or("NGG indexed profile is missing its index buffer")?;
            stream.draw_indexed_triangles(
                indices.buffer,
                indices.offset,
                indices.available,
                indices.count,
                IndexType::U16,
            )?;
        }
        _ => stream.draw_triangles(3)?,
    }

    let mut buffers = vec![draw.geometry, draw.pixel, draw.target];
    buffers.extend_from_slice(draw.inputs);
    submit_color(device, context, stream, &buffers)
}

pub(super) fn submit_color(
    device: &Device,
    context: &Context<'_>,
    mut stream: Stream,
    buffers: &[&Buffer<'_>],
) -> Result<Duration, String> {
    let ring = graphics_ring(device)?;
    let mut marker = device.alloc(4096, DOMAIN_GTT)?;
    marker.try_dwords()?[0] = 0;
    flush_color(&mut stream, marker.va);
    stream.pad();

    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut bound = vec![&ib, &marker];
    bound.extend_from_slice(buffers);
    if device.defers() {
        // The caller settles the device before its CPU reads the target.
        unsafe {
            context.submit_on_deferred(
                &ring,
                &ib,
                stream.dw.len(),
                &bound,
                &marker,
                NATIVE_FENCE_MARKER,
            )
        }?;
        return Ok(Duration::ZERO);
    }
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bound, TIMEOUT)?;
    let reset_flags = context.query_reset_flags()?;
    match completion {
        Wait::Done(elapsed)
            if reset_flags == 0 && marker.try_dwords()?[0] == NATIVE_FENCE_MARKER =>
        {
            Ok(elapsed)
        }
        _ => Err(format!(
            "GFX1036 NGG draw did not complete cleanly ({completion:?}, reset flags {reset_flags:#x})"
        )),
    }
}

pub(super) fn shader_base(buffer: &Buffer<'_>) -> Result<u64, String> {
    if buffer.va == 0 || buffer.va >> 48 != 0 || !buffer.va.is_multiple_of(256) || buffer.size < 4 {
        return Err("NGG shader requires a nonempty 48-bit buffer aligned to 256 bytes".into());
    }
    Ok(buffer.va)
}

pub(super) fn packed_vertex_data(
    base: u64,
    size: u64,
    offset: u64,
    len: u64,
) -> Result<[u32; 2], String> {
    let addr = base
        .checked_add(offset)
        .ok_or("NGG vertex data address overflows")?;
    if len == 0
        || !addr.is_multiple_of(16)
        || !len.is_multiple_of(16)
        || len / 16 >= 1 << 20
        || offset.checked_add(len).is_none_or(|end| end > size)
        || addr.checked_add(len).is_none_or(|end| end > 1 << 48)
    {
        return Err("NGG vertex input must be an aligned range in its host BO".into());
    }
    let packed = (addr >> 4) | ((len / 16) << 44);
    Ok([packed as u32, (packed >> 32) as u32])
}

fn pointer_user_data(
    base: u64,
    size: u64,
    offset: u64,
    len: u64,
    alignment: u64,
    minimum_bytes: u64,
) -> Option<[u32; 2]> {
    let address = base.checked_add(offset)?;
    if address == 0
        || len < minimum_bytes
        || !address.is_multiple_of(alignment)
        || offset.checked_add(len)? > size
        || address.checked_add(len)? > 1 << 48
    {
        return None;
    }
    Some([address as u32, (address >> 32) as u32])
}

pub(super) fn acquire_memory(stream: &mut Stream) {
    // ACQUIRE_MEM, full range, forward-ordered shader I$/K$/L1/L2 invalidation and L2
    // writeback. Same pre-draw GCR_CNTL as the Raphael oracle.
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
}

fn flush_color(stream: &mut Stream, address: u64) {
    let lo = address as u32;
    let hi = (address >> 32) as u32;
    // RADV's before-host-read sequence: flush CB metadata, issue a timestamp event with
    // GL2 writeback/invalidate, and wait for the release marker in a submission-owned BO.
    stream.dw.extend([
        0xc000_4600,
        0x2e, // EVENT_WRITE FLUSH_AND_INV_CB_META
        0xc006_4900,
        0x0070_3514,
        0x2300_0000,
        lo,
        hi,
        NATIVE_FENCE_MARKER,
        0,
        0,
        0xc005_3c00,
        0x13,
        lo,
        hi,
        NATIVE_FENCE_MARKER,
        u32::MAX,
        4,
        0xc000_4200,
        0, // PFP_SYNC_ME
    ]);
}

pub(super) fn emit_shaders(
    stream: &mut Stream,
    gs: u64,
    ps: u64,
    geometry_user_data: [u32; 8],
    pixel_user_data: &[u32],
    program: Program,
) {
    let rectangle = matches!(
        program,
        Program::GuestRectangle(_) | Program::GuestAlphaRectangle | Program::GuestComposite
    );
    let (gs_rsrc1, gs_rsrc2, ps_rsrc1, gs_user_sgprs, subgroup, no_alloc_msg) = match program {
        // Explicit per-wave allocation, VGPR component counts match the audited shader ABI.
        Program::GuestAlloc => (0x622c_0002, 0x0003_0004, 0x022c_0000, 2, 64, false),
        Program::GuestRectangle(_) => (0x622c_0002, 0x0003_0008, 0x022c_0001, 4, 64, false),
        Program::GuestAlphaRectangle => (
            0x622c_0002,
            0x0003_0008,
            0x022c_0000 | (ALPHA_RECTANGLE_PS_VGPRS / 4 - 1),
            4,
            64,
            false,
        ),
        // The translated composite needs 16 GS and 12 PS VGPRs at wave64.
        Program::GuestComposite => (0x622c_0003, 0x0003_000c, 0x022c_0002, 6, 64, false),
        Program::GuestStrip => (
            0x622c_0000 | (STRIP_GS_VGPRS / 4 - 1),
            0x0003_000c,
            0x022c_0000 | (STRIP_PS_VGPRS / 4 - 1),
            6,
            64,
            false,
        ),
        Program::GuestIndexed(profile) => (
            0x622c_0000 | (profile.gs_vgprs / 4 - 1),
            0x0003_0010,
            0x022c_0000 | (profile.ps_vgprs / 4 - 1),
            8,
            64,
            false,
        ),
        Program::GuestMrt | Program::GuestMaterial | Program::GuestMaterialMrt2 => {
            let ps_vgprs = match program {
                Program::GuestMaterial | Program::GuestMaterialMrt2 => super::MATERIAL_PS_VGPRS,
                _ => super::MRT_PS_VGPRS,
            };
            (
                0x622c_0000 | (super::MRT_GS_VGPRS / 4 - 1),
                0x0003_0000,
                0x022c_0000 | (ps_vgprs / 4 - 1),
                0,
                64,
                false,
            )
        }
        Program::GuestBlur => (
            0x622c_0000 | (super::BLUR_GS_VGPRS / 4 - 1),
            0x0003_0000,
            0x022c_0000 | (super::BLUR_PS_VGPRS / 4 - 1),
            0,
            64,
            false,
        ),
        Program::GuestFullscreenFp16 => (
            0x622c_0002,
            0x0003_0000,
            0x022c_0000 | (super::FULLSCREEN_FP16_PS_VGPRS / 4 - 1),
            0,
            64,
            false,
        ),
        Program::GuestProcedural { ps_vgprs, .. } => (
            0x622c_0002,
            0x0003_0008,
            0x022c_0000 | (ps_vgprs.div_ceil(4) - 1),
            4,
            64,
            false,
        ),
        // RADV's passthrough path on Raphael uses no GS allocation message.
        Program::RadV => (0x022c_0003, 0x0000_0004, 0x022c_0001, 2, 128, true),
    };

    // The merged NGG program uses the ES base and GS resources on this GFX revision.
    stream.set_sh(0x0c8, &[(gs >> 8) as u32, (gs >> 40) as u32]); // PGM_LO_ES, PGM_HI_ES
    stream.set_sh(0x08a, &[gs_rsrc1, gs_rsrc2]); // PGM_RSRC{1,2}_GS
    stream.set_sh_indexed(0x087, 3, 0x003f_ffff); // PGM_RSRC3_GS, apply kernel CU mask
    stream.set_sh_indexed(0x081, 3, 0x0000_ffff); // PGM_RSRC4_GS
    if gs_user_sgprs != 0 {
        stream.set_sh(0x08c, &geometry_user_data[..gs_user_sgprs]); // USER_DATA_GS
    }
    let ps_rsrc2 = (pixel_user_data.len() as u32) << 1;
    stream.set_sh(
        0x008,
        &[(ps >> 8) as u32, (ps >> 40) as u32, ps_rsrc1, ps_rsrc2],
    );
    if !pixel_user_data.is_empty() {
        stream.set_sh(0x00c, pixel_user_data); // USER_DATA_PS
    }

    let (parameter_count, pixel_input_mask) = match program {
        Program::GuestIndexed(profile) => (profile.parameter_count, profile.pixel_input_mask),
        Program::GuestMrt | Program::GuestMaterial | Program::GuestMaterialMrt2 => (1, 0x302),
        Program::GuestFullscreenFp16 => (0, 0x302),
        Program::GuestRectangle(_)
        | Program::GuestAlphaRectangle
        | Program::GuestComposite
        | Program::GuestStrip
        | Program::GuestProcedural { .. } => (2, 2),
        _ => (1, 2),
    };
    let vs_out_config = match parameter_count {
        0 => 0x80, // NO_PC_EXPORT
        count => (count as u32 - 1) << 1,
    };
    stream.set_context(0x0286c4, &[vs_out_config]); // SPI_VS_OUT_CONFIG
    stream.set_context(0x028708, &[1, 4]); // SPI_SHADER_IDX_FORMAT, SPI_SHADER_POS_FORMAT
    stream.set_context(0x02881c, &[0]); // PA_CL_VS_OUT_CNTL
    stream.set_context(0x028a84, &[0]); // VGT_PRIMITIVEID_EN
    stream.set_context(0x028a98, &[0]); // VGT_DRAW_PAYLOAD_CNTL
    stream.set_context(0x028ab4, &[0]); // VGT_REUSE_OFF
    stream.set_context(0x028b4c, &[1]); // GE_NGG_SUBGRP_CNTL, PRIM_AMP_FACTOR=1
    stream.set_context(0x028a44, &[subgroup << 22 | subgroup << 11 | subgroup]);
    stream.set_context(0x0287fc, &[subgroup]); // GE_MAX_OUTPUT_PER_SUBGROUP
    stream.set_context(0x028b38, &[0]); // VGT_GS_MAX_VERT_OUT
    stream.set_context(0x028b90, &[4]); // VGT_GS_INSTANCE_CNT, one invocation disabled
    stream.set_context(0x028a6c, &[if rectangle { 3 } else { 2 }]); // VGT_GS_OUT_PRIM_TYPE
    stream.set_uconfig(0x03096c, &[subgroup << 9 | subgroup]); // GE_CNTL
    stream.set_uconfig(0x030980, &[0x7fe]); // GE_PC_ALLOC, 1023 parameter cache lines

    // ES_STAGE_REAL, PRIMGEN_EN, MAX_PRIMGRP_IN_WAVE=2, PRIMGEN_PASSTHRU_EN.
    // GFX10.3 can skip GS allocation only when both the shader and the draw state opt in.
    let stages = 0x0201_2010 | u32::from(no_alloc_msg) << 26;
    stream.set_context(0x028b54, &[stages]); // VGT_SHADER_STAGES_EN

    stream.set_context(0x0286cc, &[pixel_input_mask; 2]); // SPI_PS_INPUT_ENA, SPI_PS_INPUT_ADDR
    let inputs: &[u32] = match program {
        Program::GuestAlloc => &[0x400],
        Program::GuestFullscreenFp16 => &[],
        Program::GuestAlphaRectangle => &[1], // PS attr0 uses the GS PARAM1 UV export.
        Program::GuestRectangle(_)
        | Program::GuestMrt
        | Program::GuestMaterial
        | Program::GuestMaterialMrt2
        | Program::GuestBlur
        | Program::GuestProcedural { .. }
        | Program::RadV => &[0],
        Program::GuestComposite | Program::GuestStrip | Program::GuestIndexed(_) => {
            &[0, 1, 2, 3, 4][..parameter_count]
        }
    };
    stream.set_context(0x0286d8, &[inputs.len() as u32]); // SPI_PS_IN_CONTROL, wave64
    if !inputs.is_empty() {
        stream.set_context(0x028644, inputs); // SPI_PS_INPUT_CNTL_n, PARAMn
    }
    stream.set_context(
        0x0286e0, // SPI_BARYC_CNTL
        &[match program {
            Program::GuestAlloc
            | Program::GuestRectangle(_)
            | Program::GuestAlphaRectangle
            | Program::GuestComposite
            | Program::GuestStrip
            | Program::GuestIndexed(_)
            | Program::GuestMrt
            | Program::GuestMaterial
            | Program::GuestMaterialMrt2
            | Program::GuestProcedural { .. }
            | Program::GuestFullscreenFp16
            | Program::GuestBlur => 0x0100_0000,
            Program::RadV => 0,
        }],
    );
    let color_exports = match program {
        Program::GuestMrt => 0x444,
        Program::GuestMaterialMrt2 => 0x44,
        Program::GuestProcedural { color_exports, .. } => color_exports,
        _ => 4,
    };
    stream.set_context(0x028710, &[0, color_exports]); // SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT
    stream.set_context(0x028c40, &[0]); // PA_SC_SHADER_CONTROL
}

pub(super) fn emit_raster(stream: &mut Stream, layout: &LinearRgba8Target, program: Program) {
    emit_raster_for_extent(stream, layout.extent(), program);
}

fn emit_alpha8_state(stream: &mut Stream, program: Program, blend: Alpha8Blend) {
    let (sx_blend, control) = match blend {
        Alpha8Blend::Replace => (SX_BLEND_DISABLED, 0x2001_0001),
        Alpha8Blend::SourceOver => (SX_STRAIGHT_ALPHA_BLEND, STRAIGHT_ALPHA_BLEND),
    };
    stream.set_context(0x028780, &[control]);
    stream.set_context(0x028760, &[sx_blend]);
    if matches!(program, Program::GuestAlloc) {
        // The captured fullscreen clear uses an oversized triangle, the exact guard
        // band for this extent, and disables clipping against the near/far planes.
        stream.set_context(0x028234, &[0x0044_0078]);
        stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]);
        stream.set_context(
            0x028be8,
            &[0x41ea_aaab, 0x3f80_0000, 0x4180_8887, 0x3f80_0000],
        );
        stream.set_context(0x028810, &[0x0c08_0000, 0x0100_0248]);
    }
}

pub(super) fn emit_raster_for_extent(
    stream: &mut Stream,
    [width, height]: [u32; 2],
    program: Program,
) {
    let rect = height << 16 | width;
    let xs = width as f32 / 2.0;
    let ys = height as f32 / 2.0;
    let ys_scale = match program {
        Program::GuestAlloc
        | Program::GuestRectangle(_)
        | Program::GuestAlphaRectangle
        | Program::GuestComposite
        | Program::GuestStrip
        | Program::GuestIndexed(_)
        | Program::GuestMrt
        | Program::GuestMaterial
        | Program::GuestMaterialMrt2
        | Program::GuestProcedural { .. }
        | Program::GuestFullscreenFp16
        | Program::GuestBlur => -ys,
        Program::RadV => ys,
    };
    stream.set_context(0x028204, &[0, rect]); // PA_SC_WINDOW_SCISSOR_{TL,BR}
    stream.set_context(0x028030, &[0, rect]); // PA_SC_SCREEN_SCISSOR_{TL,BR}
    stream.set_context(0x028250, &[0x8000_0000, rect]); // PA_SC_VPORT_SCISSOR_0_{TL,BR}
    let captured_fullscreen = matches!(
        program,
        Program::GuestAlphaRectangle
            | Program::GuestIndexed(IndexedProfileLayout {
                raster: IndexedRaster::Fullscreen,
                ..
            })
    );
    let fullscreen_fp16 = matches!(program, Program::GuestFullscreenFp16);
    if fullscreen_fp16 {
        stream.set_context(0x028234, &[0x0004_0004]); // PA_SU_HARDWARE_SCREEN_OFFSET
        stream.set_context(0x028240, &[0x8000_0000, rect]); // PA_SC_GENERIC_SCISSOR
    } else if captured_fullscreen {
        stream.set_context(0x028234, &[0x0044_0078]); // PA_SU_HARDWARE_SCREEN_OFFSET
        stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // PA_SC_GENERIC_SCISSOR
    }
    stream.set_context(0x02820c, &[0xffff]); // PA_SC_CLIPRECT_RULE
    stream.set_context(
        0x02843c,
        &[
            xs.to_bits(),
            xs.to_bits(),
            ys_scale.to_bits(),
            ys.to_bits(),
            if fullscreen_fp16 { 0 } else { 1.0f32.to_bits() },
            if fullscreen_fp16 { 1.0f32.to_bits() } else { 0 },
        ],
    );
    stream.set_context(0x0282d0, &[0, 1.0f32.to_bits()]); // PA_SC_VPORT_ZMIN/MAX_0
    // 16.8 fixed-point guard band for a window origin of zero (triangles).
    let guard_band = if fullscreen_fp16 {
        [0x43ff_7ffe, 0x3f80_0000, 0x43ff_7ffe, 0x3f80_0000]
    } else if captured_fullscreen {
        [0x41ea_aaab, 0x3f80_0000, 0x4180_8887, 0x3f80_0000]
    } else {
        [
            (32767.0 / ys - 1.0).to_bits(),
            1.0f32.to_bits(),
            (32767.0 / xs - 1.0).to_bits(),
            1.0f32.to_bits(),
        ]
    };
    stream.set_context(0x028be8, &guard_band);
    let cull_back = u32::from(matches!(
        program,
        Program::GuestRectangle(RectangleCull::Back)
    )) << 1;
    let clip_and_polygon = match program {
        Program::GuestIndexed(IndexedProfileLayout {
            raster: IndexedRaster::Vanity | IndexedRaster::Fullscreen,
            ..
        }) => [0x0008_0000, 0x0100_0248],
        Program::GuestAlphaRectangle => [0x0008_0000, 0x0100_024a],
        Program::GuestFullscreenFp16 => [0x0008_0000, 0x0100_0248],
        _ => [0x0108_0000, 0x0000_0240 | cull_back],
    };
    stream.set_context(0x028810, &clip_and_polygon); // PA_CL_CLIP_CNTL, PA_SU_SC_MODE_CNTL
    stream.set_context(0x028830, &[0x41]); // PA_SU_SMALL_PRIM_FILTER_CNTL
    stream.set_context(0x02882c, &[0xc000_0000]); // PA_SU_PRIM_FILTER_CNTL
    stream.set_context(0x028c44, &[0x19fc_0120]); // PA_SC_BINNER_CNTL_0, binning disabled
    stream.set_context(0x028a48, &[0x22, 0x7602_01bc]); // PA_SC_MODE_CNTL_{0,1}
    stream.set_context(0x028c38, &[u32::MAX, u32::MAX]); // PA_SC_AA_MASK
    stream.set_context(0x028be0, &[0]); // PA_SC_AA_CONFIG
    stream.set_context(0x028064, &[0]); // DB_VRS_OVERRIDE_CNTL
    stream.set_context(0x028848, &[0]); // PA_CL_VRS_CNTL
    stream.set_uconfig(0x03098c, &[0]); // GE_VRS_RATE
    stream.set_uconfig(0x03092c, &[0]); // GE_MULTI_PRIM_IB_RESET_EN
    stream.set_uconfig(0x030928, &[0]); // GE_INDX_OFFSET

    stream.set_context(0x028000, &[0, 1]); // DB_RENDER_CONTROL, DB_COUNT_CONTROL
    stream.set_context(0x028040, &[0, 0]); // DB_Z_INFO, DB_STENCIL_INFO
    stream.set_context(0x02800c, &[0, 0x0800_0000]); // DB_RENDER_OVERRIDE{,2}
    let db_shader_control = if fullscreen_fp16 { 0x50 } else { 0x10 };
    stream.set_context(
        0x028800,
        &[0x0070_0770, 0x0013_0000, 0x00cc_0010, db_shader_control],
    );
    stream.set_context(0x028b70, &[0x0001_8700]); // DB_ALPHA_TO_MASK
    stream.set_context(0x028424, &[0x418]); // CB_DCC_CONTROL, image binding disables DCC
    let (downconvert, epsilon, targets, first_unused) = match program {
        Program::GuestMrt => (0x555, 0x666, 0xfff, 2),
        Program::GuestMaterialMrt2 => (0x55, 0x66, 0xff, 1),
        Program::GuestProcedural { .. } => (0, 0, 0xf, 0),
        Program::GuestFullscreenFp16 => (0, 0, 0x7, 0),
        _ => (5, 6, 0xf, 0),
    };
    stream.set_context(0x028754, &[downconvert, epsilon, 0]); // SX_PS_DOWNCONVERT and blend optimization
    let mut sx_blend = [SX_BLEND_DISABLED; 8];
    let mut blend = [0; 8];
    (sx_blend[0], blend[0]) = match program {
        Program::GuestComposite => (SX_PREMULTIPLIED_BLEND, PREMULTIPLIED_BLEND),
        Program::GuestStrip => (SX_STRIP_BLEND, STRIP_BLEND),
        Program::GuestIndexed(_) => (SX_STRAIGHT_ALPHA_BLEND, STRAIGHT_ALPHA_BLEND),
        Program::GuestAlphaRectangle | Program::GuestFullscreenFp16 => {
            (SX_BLEND_DISABLED, 0x2001_0001)
        }
        _ => (SX_BLEND_DISABLED, 0),
    };
    stream.set_context(0x028780, &blend); // CB_BLENDn_CONTROL
    stream.set_context(0x028760, &sx_blend); // SX_MRTn_BLEND_OPT
    let shader_mask = match program {
        Program::GuestProcedural { shader_mask, .. } => shader_mask,
        Program::GuestFullscreenFp16 => 0xf,
        _ => targets,
    };
    stream.set_context(0x028238, &[targets, shader_mask]); // CB_TARGET_MASK, CB_SHADER_MASK
    let other_color_infos = [
        0x028cac, 0x028ce8, 0x028d24, 0x028d60, 0x028d9c, 0x028dd8, 0x028e14,
    ];
    for &unused_color in &other_color_infos[first_unused..] {
        stream.set_context(unused_color, &[0]); // CB_COLORn_INFO, no surface
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_user_sgprs_encode_host_address_and_checked_length() {
        let result = packed_vertex_data(0x10_4ae1_f000, 4096, 0xf90, 112);
        assert_eq!(result.unwrap(), [0x04ae_1ff9, 0x0000_7001]);
        assert!(packed_vertex_data(0xa000, 4096, 4096 - 16, 112).is_err());
        assert!(packed_vertex_data(0xa000, 4096, 1, 112).is_err());
        assert!(packed_vertex_data(0xa000, 4096, 0, 127).is_err());
        assert!(packed_vertex_data(1 << 48, 4096, 0, 112).is_err());
    }

    #[test]
    fn native_ngg_has_es_program_address_and_alloc_message_capability() {
        let mut stream = Stream::default();
        emit_shaders(
            &mut stream,
            0x123_4556_7800,
            0x123_4444_4400,
            [5, 6, 0, 0, 0, 0, 0, 0],
            &[5, 6],
            Program::GuestAlloc,
        );
        assert!(stream.dw.starts_with(&[0xc002_7600, 0xc8, 0x2345_5678, 1]));
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_6900, 0x2d5, 0x0201_2010])
        );
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_7900, 0x25b, 0x8040])
        );
        assert!(stream.dw.windows(4).any(|p| p == [0xc002_7600, 0x8c, 5, 6]));
        assert!(stream.dw.windows(4).any(|p| p == [0xc002_7600, 0x0c, 5, 6]));
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_6900, 0x191, 0x400])
        );
    }

    #[test]
    fn rectangle_binds_independent_user_sgpr_pairs_and_raster_state() {
        let mut stream = Stream::default();
        let program = Program::GuestRectangle(RectangleCull::Back);
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [5, 6, 7, 8, 0, 0, 0, 0],
            &[9, 10],
            program,
        );
        emit_raster(
            &mut stream,
            &LinearRgba8Target::new(64, 32).unwrap(),
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0002, 0x0003_0008],
            &[0xc004_7600, 0x08c, 5, 6, 7, 8],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0001, 4],
            &[0xc002_7600, 0x00c, 9, 10],
            &[0xc001_6900, 0x1b1, 2],                  // two GS exports
            &[0xc002_6900, 0x1b3, 2, 2],               // perspective center
            &[0xc001_6900, 0x1b6, 1],                  // one PS interpolant
            &[0xc001_6900, 0x191, 0],                  // smooth PARAM0
            &[0xc001_6900, 0x29b, 3],                  // GS RECTLIST
            &[0xc002_6900, 0x204, 0x0108_0000, 0x242], // cull back
            &[
                0xc004_6900,
                0x200,
                0x0070_0770,
                0x0013_0000,
                0x00cc_0010,
                0x10,
            ], // depth/stencil disabled
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing rectangle packet {packet:x?}"
            );
        }
    }

    #[test]
    fn alpha8_draws_preserve_the_packed_shader_export_and_select_the_color_equation() {
        let layout = LinearAlpha8Target::new(3840, 2160).unwrap();
        assert!(validate_alpha8_extent(&layout).is_ok());
        assert!(validate_alpha8_extent(&LinearAlpha8Target::new(3840, 2159).unwrap()).is_err());
        for (program, blend, control) in [
            (Program::GuestAlloc, Alpha8Blend::Replace, 0x2001_0001),
            (
                Program::GuestIndexed(NggIndexedProfile::FixedFourParams.layout()),
                Alpha8Blend::SourceOver,
                STRAIGHT_ALPHA_BLEND,
            ),
        ] {
            let mut stream = Stream::default();
            emit_shaders(&mut stream, 0x1000, 0x2000, [0; 8], &[], program);
            emit_raster_for_extent(&mut stream, layout.extent(), program);
            emit_alpha8_state(&mut stream, program, blend);
            assert!(
                stream
                    .dw
                    .windows(4)
                    .any(|p| p == [0xc002_6900, 0x1c4, 0, 4])
            );
            assert!(
                stream
                    .dw
                    .windows(4)
                    .any(|p| p == [0xc002_6900, 0x08e, 0xf, 0xf])
            );
            assert!(
                stream
                    .dw
                    .windows(3)
                    .any(|p| p == [0xc001_6900, 0x1e0, control])
            );
            if matches!(program, Program::GuestAlloc) {
                assert!(
                    stream
                        .dw
                        .windows(4)
                        .any(|p| p == [0xc002_6900, 0x204, 0x0c08_0000, 0x0100_0248])
                );
            }
        }
    }

    #[test]
    fn alpha8_vanity_emits_the_measured_fullscreen_raster_and_blend() {
        for (profile, input_count, vs_out_config) in [
            (VanityProfile::Dithered, 4, 6),
            (VanityProfile::DitheredTexture, 2, 2),
        ] {
            let mut layout = indexed_vanity_layout(profile);
            layout.raster = IndexedRaster::Fullscreen;
            let program = Program::GuestIndexed(layout);
            let mut stream = Stream::default();
            emit_shaders(&mut stream, 0x1000, 0x2000, [0; 8], &[0; 5], program);
            emit_raster_for_extent(&mut stream, [3840, 2160], program);
            emit_alpha8_state(&mut stream, program, Alpha8Blend::SourceOver);
            for packet in [
                &[0xc001_6900, 0x08d, 0x0044_0078][..],
                &[
                    0xc004_6900,
                    0x2fa,
                    0x41ea_aaab,
                    0x3f80_0000,
                    0x4180_8887,
                    0x3f80_0000,
                ],
                &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_0248],
                &[0xc001_6900, 0x1b1, vs_out_config],
                &[0xc002_6900, 0x1b3, 0x302, 0x302],
                &[0xc001_6900, 0x1b6, input_count],
                &[0xc001_6900, 0x1e0, 0x6501_0504],
            ] {
                assert!(
                    stream.dw.windows(packet.len()).any(|part| part == packet),
                    "{profile:?} {packet:x?}"
                );
            }
        }
    }

    #[test]
    fn alpha_rectangle_routes_the_pixel_interpolant_to_uv_and_preserves_raster() {
        let mut stream = Stream::default();
        let program = Program::GuestAlphaRectangle;
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [5, 6, 7, 8, 0, 0, 0, 0],
            &[9, 10],
            program,
        );
        emit_raster_for_extent(&mut stream, [3840, 2160], program);
        stream.draw_rectangle();
        let packets: &[&[u32]] = &[
            &[0xc004_7600, 0x08c, 5, 6, 7, 8],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0002, 4],
            &[0xc002_7600, 0x00c, 9, 10],
            &[0xc001_6900, 0x1b1, 2],
            &[0xc001_6900, 0x191, 1],
            &[0xc001_6900, 0x1b6, 1],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc001_6900, 0x8d, 0x0044_0078],
            &[0xc008_6900, 0x1e0, 0x2001_0001, 0, 0, 0, 0, 0, 0, 0],
            &[0xc001_2d00, 3, 2],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing dual-alpha rectangle packet {packet:x?}"
            );
        }
    }

    #[test]
    fn rectangle_cull_selection_changes_only_the_back_face_bit() {
        let layout = LinearRgba8Target::new(64, 32).unwrap();
        let mut back = Stream::default();
        let mut none = Stream::default();
        emit_raster(
            &mut back,
            &layout,
            Program::GuestRectangle(RectangleCull::Back),
        );
        emit_raster(
            &mut none,
            &layout,
            Program::GuestRectangle(RectangleCull::None),
        );
        let backface = back
            .dw
            .windows(4)
            .position(|packet| packet == [0xc002_6900, 0x204, 0x0108_0000, 0x242])
            .unwrap();
        back.dw[backface + 3] &= !2;
        assert_eq!(back.dw, none.dw);
    }

    #[test]
    fn rectangle_declared_user_ranges_require_alignment_and_bounds() {
        assert_eq!(
            pointer_user_data(0x10_0400_0000, 4096, 0x20, 512, 16, 512),
            Some([0x0400_0020, 0x10])
        );
        assert!(pointer_user_data(0x1000, 4096, 8, 512, 16, 512).is_none());
        assert!(pointer_user_data(0x1000, 4096, 16, 511, 16, 512).is_none());
        assert!(pointer_user_data(0x1000, 4096, 4096, 12, 8, 12).is_none());
        assert!(pointer_user_data((1 << 48) - 8, 4096, 0, 12, 8, 12).is_none());
        assert!(pointer_user_data(u64::MAX, 4096, 8, 12, 8, 12).is_none());
    }

    #[test]
    fn composite_layout_uses_perspective_inputs_and_destination_preserving_blend() {
        let mut stream = Stream::default();
        let program = Program::GuestComposite;
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [1, 2, 3, 4, 5, 6, 0, 0],
            &[7, 8],
            program,
        );
        emit_raster(
            &mut stream,
            &LinearRgba8Target::new(64, 32).unwrap(),
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0003, 0x0003_000c],
            &[0xc006_7600, 0x08c, 1, 2, 3, 4, 5, 6],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0002, 4],
            &[0xc002_7600, 0x00c, 7, 8],
            &[0xc001_6900, 0x1b1, 2],                  // two GS exports
            &[0xc002_6900, 0x1b3, 2, 2],               // perspective center VGPRs
            &[0xc001_6900, 0x1b6, 2],                  // two PS interpolants
            &[0xc002_6900, 0x191, 0, 1],               // smooth PARAM0 and PARAM1
            &[0xc001_6900, 0x29b, 3],                  // GS RECTLIST
            &[0xc002_6900, 0x204, 0x0108_0000, 0x240], // fill, no cull
            &[0xc003_6900, 0x1d5, 5, 6, 0],            // SX blend optimization control
            &[
                0xc008_6900,
                0x1d8,
                0x0151_0151,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
            ], // use the programmed MRT0 blend
            &[0xc008_6900, 0x1e0, 0x4000_0501, 0, 0, 0, 0, 0, 0, 0], // blend only MRT0
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing composite packet {packet:x?}"
            );
        }
    }

    #[test]
    fn strip_binds_shared_root_two_smooth_parameters_and_source_alpha_blend() {
        let mut stream = Stream::default();
        let program = Program::GuestStrip;
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [1, 2, 3, 4, 5, 6, 0, 0],
            &[1, 2],
            program,
        );
        emit_raster(
            &mut stream,
            &LinearRgba8Target::new(64, 32).unwrap(),
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0003, 0x0003_000c],
            &[0xc006_7600, 0x08c, 1, 2, 3, 4, 5, 6],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0007, 4],
            &[0xc002_7600, 0x00c, 1, 2],
            &[0xc001_6900, 0x1b1, 2],
            &[0xc002_6900, 0x1b3, 2, 2],
            &[0xc001_6900, 0x1b6, 2],
            &[0xc002_6900, 0x191, 0, 1],
            &[0xc001_6900, 0x29b, 2],
            &[0xc001_6900, 0x2d5, 0x0201_2010],
            &[0xc008_6900, 0x1d8, 0x0154_0154],
            &[0xc008_6900, 0x1e0, 0x6504_0504, 0, 0, 0, 0, 0, 0, 0],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing strip packet {packet:x?}"
            );
        }
    }

    #[test]
    fn strip_profiles_require_their_own_root_and_texture_counts() {
        let lookup = NggStripProfile::ColorLookup;
        assert_eq!(lookup.root_bytes(), 0xa0);
        assert!(lookup.validate_inputs(2, 0).is_err());
        assert!(lookup.validate_inputs(3, 6).is_ok());
        assert!(lookup.validate_inputs(4, 6).is_ok());
        assert!(lookup.validate_inputs(4, 7).is_err());
        assert!(lookup.validate_inputs(5, 0).is_err());

        let composite = NggStripProfile::Composite;
        assert_eq!(composite.root_bytes(), 0x38);
        assert!(composite.validate_inputs(0, 0).is_err());
        assert!(composite.validate_inputs(1, 5).is_ok());
        assert!(composite.validate_inputs(1, 6).is_err());
        assert!(composite.validate_inputs(2, 0).is_err());
    }

    #[test]
    fn indexed_profile_uses_eight_gs_users_and_separate_alpha_blend() {
        let mut stream = Stream::default();
        let program = Program::GuestIndexed(NggIndexedProfile::FixedTwoParams.layout());
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [1, 2, 3, 4, 5, 6, 7, 8],
            &[],
            program,
        );
        emit_raster(
            &mut stream,
            &LinearRgba8Target::new(64, 32).unwrap(),
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0003, 0x0003_0010],
            &[0xc008_7600, 0x08c, 1, 2, 3, 4, 5, 6, 7, 8],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0001, 0], // PS no user SGPRs
            &[0xc001_6900, 0x1b1, 2],                       // two GS exports
            &[0xc001_6900, 0x1b6, 2],                       // two PS interpolants
            &[0xc002_6900, 0x191, 0, 1],
            &[0xc001_6900, 0x29b, 2], // GS triangle strip output
            &[0xc008_6900, 0x1e0, 0x6501_0504, 0, 0, 0, 0, 0, 0, 0],
            &[
                0xc008_6900,
                0x1d8,
                0x0151_0154,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
                0x0600_0600,
            ],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing indexed packet {packet:x?}"
            );
        }
        assert!(!stream.dw.windows(2).any(|p| p == [0xc002_7600, 0x00c]));
    }

    #[test]
    fn indexed_variations_encode_shader_allocations_and_perspective_routes() {
        let two_params = &[0xc002_6900, 0x191, 0, 1][..];
        let four_params = &[0xc004_6900, 0x191, 0, 1, 2, 3][..];
        let variations = [
            (NggIndexedProfile::TableTwoParams, 5, 1, 2, 8192, two_params),
            (
                NggIndexedProfile::TableFourParams,
                7,
                3,
                4,
                16384,
                four_params,
            ),
            (NggIndexedProfile::FixedFourParams, 5, 3, 4, 64, four_params),
        ];
        for (profile, gs_alloc, ps_alloc, count, constants_bytes, routes) in variations {
            let mut stream = Stream::default();
            emit_shaders(
                &mut stream,
                0x1000,
                0x2000,
                [1, 2, 3, 4, 5, 6, 7, 8],
                &[],
                Program::GuestIndexed(profile.layout()),
            );
            let packets: &[&[u32]] = &[
                &[0xc002_7600, 0x08a, 0x622c_0000 | gs_alloc, 0x0003_0010],
                &[0xc008_7600, 0x08c, 1, 2, 3, 4, 5, 6, 7, 8],
                &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0000 | ps_alloc, 0],
                &[0xc001_6900, 0x1b1, (count - 1) << 1],
                &[0xc002_6900, 0x1b3, 2, 2],
                &[0xc001_6900, 0x1b6, count],
                routes,
            ];
            for packet in packets {
                assert!(
                    stream
                        .dw
                        .windows(packet.len())
                        .any(|words| words == *packet),
                    "missing {profile:?} packet {packet:x?}"
                );
            }
            assert_eq!(profile.constants_bytes(), constants_bytes);
        }
    }

    #[test]
    fn textured_indexed_profile_binds_five_ps_users_and_two_smooth_parameters() {
        let mut stream = Stream::default();
        let program = Program::GuestIndexed(INDEXED_TEXTURED_LAYOUT);
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [0, 0, 3, 4, 5, 6, 7, 8],
            &[1, 2, 3, 4, INDEXED_TEXTURED_SAMPLER_SLOT],
            program,
        );
        emit_raster(
            &mut stream,
            &LinearRgba8Target::new(64, 32).unwrap(),
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0002, 0x0003_0010],
            &[0xc008_7600, 0x08c, 0, 0, 3, 4, 5, 6, 7, 8],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0001, 0xa],
            &[0xc005_7600, 0x00c, 1, 2, 3, 4, 5],
            &[0xc001_6900, 0x1b1, 2],
            &[0xc002_6900, 0x1b3, 2, 2],
            &[0xc001_6900, 0x1b6, 2],
            &[0xc002_6900, 0x191, 0, 1],
            &[0xc008_6900, 0x1e0, 0x6501_0504, 0, 0, 0, 0, 0, 0, 0],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing textured indexed packet {packet:x?}"
            );
        }
        assert_eq!(INDEXED_TEXTURED_LAYOUT.root_bytes, 40);
        assert_eq!(INDEXED_TEXTURED_LAYOUT.metadata_bytes, 8);
        assert_eq!(INDEXED_TEXTURED_LAYOUT.constants_bytes, 64);
    }

    #[test]
    fn indexed_image_load_profile_binds_pixel_position_and_four_smooth_parameters() {
        let mut stream = Stream::default();
        let program = Program::GuestIndexed(INDEXED_IMAGE_LOAD_LAYOUT);
        emit_shaders(
            &mut stream,
            0x1000,
            0x2000,
            [0, 0, 3, 4, 5, 6, 7, 8],
            &[0, 0, 3, 4],
            program,
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x622c_0007, 0x0003_0010],
            &[0xc004_7600, 0x008, 0x20, 0, 0x022c_0002, 8],
            &[0xc004_7600, 0x00c, 0, 0, 3, 4],
            &[0xc001_6900, 0x1b1, 6],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc001_6900, 0x1b6, 4],
            &[0xc004_6900, 0x191, 0, 1, 2, 3],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing indexed image-load packet {packet:x?}"
            );
        }
    }

    #[test]
    fn indexed_range_holds_complete_u16_triangle_lists() {
        assert_eq!(indexed_available(60, 30).unwrap(), 30);
        assert_eq!(indexed_available(62, 30).unwrap(), 31);
        assert!(indexed_available(59, 27).is_err());
        assert!(indexed_available(58, 30).is_err());
        assert!(indexed_available(60, 29).is_err());
        assert!(indexed_available(60, 0).is_err());
        assert!(indexed_available((u64::from(u32::MAX) + 1) * 2, 3).is_err());
    }
}
