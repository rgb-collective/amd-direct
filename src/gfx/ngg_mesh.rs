//! GFX1036 allocating NGG with point input, triangle output, and native color or depth targets.

use super::{
    DEPTH_STENCIL_EXTENT, LinearRgba8Target, NativeDepthStencil, TIMEOUT, graphics_ring, ngg,
    triangle_state,
};
use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device, Wait};
use crate::gfx::NggDataRange;
use crate::guest_indirect_point_shader::{DIRECT_SKIN_GEOMETRY_VGPRS, PixelProfile};
use crate::guest_stencil::NativeStencil;
use crate::pm4::Stream;
use std::time::Duration;

#[path = "depth_atlas.rs"]
mod depth_atlas;
pub use depth_atlas::{
    DEPTH_ATLAS_BYTES, DEPTH_ATLAS_EXTENT, NativeDepthAtlas, NggDepthAtlas10d4Draw,
    NggDepthAtlasDraw, draw_ngg_depth_atlas, draw_ngg_depth_atlas_8d0f, draw_ngg_depth_atlas_10d4,
    draw_ngg_depth_atlas_703e,
};

const STENCIL_POINT_COUNT: u32 = 92;
const GS_VGPRS: u32 = 20;
const FENCE_VALUE: u32 = 2;
// The admitted cull producer can append at most one draw point per lane.
const MAX_INDIRECT_DEPTH_POINTS: u32 =
    crate::guest_cull_plan::MAX_GROUPS * crate::guest_cull_plan::THREADS[0];
// Keep the raster-supplied coverage and complete without exporting color.
pub(crate) const COVERAGE_PIXEL: &[u32] = &[0xf800_1890, 0, 0xbf81_0000, 0xbf9f_0000];

/// Bindings for the captured allocating NGG stencil pass.
pub struct NggMeshStencilDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub point_count: u32,
    pub srt: NggDataRange<'a, 'd>,
    pub vertex_stream: NggDataRange<'a, 'd>,
    pub inputs: &'a [&'a Buffer<'d>],
    pub stencil: &'a NativeStencil<'d>,
}

/// Rebased bindings for the measured indirect allocating NGG depth/stencil draw.
pub struct NggIndirectDepthMesh<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub point_count: u32,
    pub gs_user_data: [u32; 11],
    pub ps_user_data: [u32; 2],
    pub pixel_profile: PixelProfile,
    /// All BOs reachable from shader user data, including nested descriptors and data.
    pub inputs: &'a [&'a Buffer<'d>],
    pub depth_stencil: &'a NativeDepthStencil<'d>,
}

/// Ordered bindings for the captured skinned direct point draw.
pub struct NggDirectSkinDepthMesh<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub point_count: u32,
    pub gs_user_data: [u32; 10],
    pub ps_user_data: [u32; 2],
    pub pixel_profile: PixelProfile,
    pub inputs: &'a [&'a Buffer<'d>],
    pub depth_stencil: &'a NativeDepthStencil<'d>,
}

/// The front-face stencil write bits measured for the supported point meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshStencilWriteMask {
    BitZero = 1,
    BitOne = 2,
}

impl MeshStencilWriteMask {
    pub fn for_point_count(point_count: u32, mask: u32) -> Result<Self, String> {
        match (point_count, mask) {
            (130, 1) => Ok(Self::BitZero),
            (23 | 52 | 92 | 130, 2) => Ok(Self::BitOne),
            _ => Err("unsupported NGG mesh stencil write mask for this point count".into()),
        }
    }

    pub fn bits(self) -> u8 {
        self as u8
    }
}

/// The captured color passes with checked inputs and an initialized sRGB target.
/// The 92-point profile uses 256×256 or 2048×2048. The 23- and 52-point profiles use 256×256,
/// and the 130-point profile uses 256×256, 1024×1024, or 2048×2048.
pub struct NggMeshColorDraw<'a, 'd> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub ps_vgprs: u32,
    pub point_count: u32,
    pub srt: NggDataRange<'a, 'd>,
    pub vertex_stream: NggDataRange<'a, 'd>,
    pub global: NggDataRange<'a, 'd>,
    pub inputs: &'a [&'a Buffer<'d>],
    pub target: &'a Buffer<'d>,
}

fn mesh_extent(point_count: u32) -> Result<[u32; 2], String> {
    match point_count {
        STENCIL_POINT_COUNT => Ok([2048; 2]),
        23 | 52 | 130 => Ok([256; 2]),
        _ => Err("unsupported allocating NGG mesh point count".into()),
    }
}

fn mesh_extent_for_side(point_count: u32, side: u32) -> Result<[u32; 2], String> {
    if matches!((point_count, side), (92, 256) | (130, 1024 | 2048))
        || mesh_extent(point_count)? == [side; 2]
    {
        Ok([side; 2])
    } else {
        Err("allocating NGG mesh requires a measured point count and extent".into())
    }
}

/// Validates the captured stencil target extent and write mask without GPU access.
pub fn mesh_stencil_extent(
    point_count: u32,
    mask: MeshStencilWriteMask,
    side: u32,
) -> Result<[u32; 2], String> {
    let extent = mesh_extent_for_side(point_count, side)?;
    MeshStencilWriteMask::for_point_count(point_count, u32::from(mask.bits()))?;
    if matches!(
        (point_count, side, mask),
        (130, 1024 | 2048, MeshStencilWriteMask::BitOne)
    ) {
        return Err("large 130-point stencil requires the measured bit-zero mask".into());
    }
    Ok(extent)
}

fn geometry_user_data(
    srt: NggDataRange<'_, '_>,
    vertex: NggDataRange<'_, '_>,
) -> Result<[u32; 10], String> {
    let mut data = [0; 10];
    data[4..6].copy_from_slice(&srt.pointer("NGG mesh SRT", 8, 72)?);
    data[8..10].copy_from_slice(&ngg::packed_vertex_data(
        vertex.buffer.va,
        vertex.buffer.size,
        vertex.offset,
        vertex.bytes,
    )?);
    Ok(data)
}

/// Execute the verified stencil-only profile over its initialized native S8 target.
///
/// # Safety
/// The geometry shader must implement the described wave64 profile. The caller must verify all
/// addresses and indirect indices, bind each referenced BO through the ranges or `inputs`, and
/// guarantee that geometry exports fit the 128-vertex workgroup and programmed LDS. The original
/// pixel shader must preserve raster coverage and have no observable side effects with color
/// writes disabled.
pub unsafe fn draw_ngg_mesh_stencil(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMeshStencilDraw<'_, '_>,
) -> Result<Duration, String> {
    unsafe { draw_ngg_mesh_stencil_with_mask(device, context, draw, MeshStencilWriteMask::BitOne) }
}

/// Execute the verified stencil-only profile using the selected front-face write mask.
///
/// # Safety
/// The shader and BO requirements of [draw_ngg_mesh_stencil] apply.
pub unsafe fn draw_ngg_mesh_stencil_with_mask(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMeshStencilDraw<'_, '_>,
    mask: MeshStencilWriteMask,
) -> Result<Duration, String> {
    let [side, _] = mesh_extent(draw.point_count)?;
    unsafe { draw_ngg_mesh_stencil_for_side(device, context, draw, mask, side) }
}

/// Execute a stencil mesh with an explicitly selected, measured target extent.
///
/// # Safety
/// The shader and BO requirements of [draw_ngg_mesh_stencil] apply.
pub unsafe fn draw_ngg_mesh_stencil_for_side(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMeshStencilDraw<'_, '_>,
    mask: MeshStencilWriteMask,
    side: u32,
) -> Result<Duration, String> {
    let extent = mesh_stencil_extent(draw.point_count, mask, side)?;
    let stencil = draw.stencil.buffer();
    if draw.stencil.layout().extent() != extent || draw.inputs.len() > 8 {
        return Err("NGG stencil draw differs from the verified profile".into());
    }
    let gs = ngg::shader_base(draw.geometry)?;
    if stencil.va == 0
        || !stencil.va.is_multiple_of(65536)
        || stencil.va >> 48 != 0
        || stencil.size < draw.stencil.layout().storage_bytes() as u64
        || gs == stencil.va
    {
        return Err("NGG stencil draw requires disjoint shader and aligned S8 BOs".into());
    }
    let data = geometry_user_data(draw.srt, draw.vertex_stream)?;
    let mut input_bos = vec![draw.srt.buffer, draw.vertex_stream.buffer];
    input_bos.extend_from_slice(draw.inputs);
    if input_bos
        .iter()
        .any(|buffer| [gs, stencil.va].contains(&buffer.va))
    {
        return Err("NGG stencil shader inputs alias an output or program BO".into());
    }

    let mut pixel = device.alloc(4096, DOMAIN_GTT)?;
    let pixel_code = pixel.try_dwords()?;
    pixel_code.fill(0xbf9f_0000); // s_code_end for instruction prefetch
    pixel_code[..COVERAGE_PIXEL.len()].copy_from_slice(COVERAGE_PIXEL);
    let ps = ngg::shader_base(&pixel)?;
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    emit_shaders(&mut stream, gs, ps, &data, 4, &[]);
    emit_raster(&mut stream, extent);
    emit_stencil(&mut stream, stencil.va, extent, mask);
    stream.draw_points(draw.point_count);
    let mut buffers = vec![draw.geometry, &pixel, stencil];
    buffers.extend(input_bos);
    submit_mesh(device, context, stream, &buffers, 0x2c)
}

/// Execute the colored variant using desktop sRGB encoding and the captured overwrite blend.
///
/// # Safety
/// The caller must fully audit the wave64 shader pair, geometry and pixel address computation.
/// Every shader address must be in one of the declared BOs, with no writes except the specified
/// MRT0 color export. The two shaders must implement the exact allocating mesh profile.
pub unsafe fn draw_ngg_mesh_color(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMeshColorDraw<'_, '_>,
) -> Result<Duration, String> {
    let [side, _] = mesh_extent(draw.point_count)?;
    unsafe { draw_ngg_mesh_color_for_side(device, context, draw, side) }
}

/// Execute a colored mesh with an explicitly selected, measured target extent.
///
/// # Safety
/// The shader and BO requirements of [draw_ngg_mesh_color] apply.
pub unsafe fn draw_ngg_mesh_color_for_side(
    device: &Device,
    context: &Context<'_>,
    draw: &NggMeshColorDraw<'_, '_>,
    side: u32,
) -> Result<Duration, String> {
    let extent = mesh_extent_for_side(draw.point_count, side)?;
    if !(1..=256).contains(&draw.ps_vgprs) || draw.inputs.len() > 32 {
        return Err("NGG color draw differs from the verified mesh profile".into());
    }
    let gs = ngg::shader_base(draw.geometry)?;
    let ps = ngg::shader_base(draw.pixel)?;
    if gs == ps || draw.target.va == 0 || [gs, ps].contains(&draw.target.va) {
        return Err("NGG color output and shader BOs must be distinct".into());
    }
    let geometry_data = geometry_user_data(draw.srt, draw.vertex_stream)?;
    let mut pixel_data = [0; 10];
    pixel_data[0..2].copy_from_slice(&draw.global.pointer("NGG mesh PS global table", 16, 32)?);
    pixel_data[4..6].copy_from_slice(&geometry_data[4..6]);
    let mut reads = vec![
        draw.srt.buffer,
        draw.vertex_stream.buffer,
        draw.global.buffer,
    ];
    reads.extend_from_slice(draw.inputs);
    if reads
        .iter()
        .any(|input| [gs, ps, draw.target.va].contains(&input.va))
    {
        return Err("NGG color shader inputs alias a target or program BO".into());
    }
    let [width, height] = extent;
    let layout = LinearRgba8Target::new_srgb(width, height)?;
    if (draw.point_count, side) != (STENCIL_POINT_COUNT, 2048)
        && draw.target.size != layout.byte_size()
    {
        return Err(format!(
            "{}-point NGG color draw requires the complete {side}×{side} mip target",
            draw.point_count
        ));
    }
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    emit_shaders(
        &mut stream,
        gs,
        ps,
        &geometry_data,
        draw.ps_vgprs,
        &pixel_data,
    );
    emit_raster(&mut stream, extent);
    stream.set_context(0x028040, &[0, 0]); // DB_Z_INFO and DB_STENCIL_INFO
    stream.set_context(0x028800, &[0x0070_0770, 0, 0x00cc_0010, 0x10]);
    stream.set_context(0x028780, &[0x2001_0001]); // CB_BLEND0_CONTROL, disabled
    stream.set_context(0x028238, &[0xf, 0xf]); // CB_TARGET_MASK and CB_SHADER_MASK
    stream.set_context(0x028754, &[5, 6, 0]); // SX_PS_DOWNCONVERT and blend optimization
    layout.bind(&mut stream, draw.target)?;
    stream.draw_points(draw.point_count);
    let mut buffers = vec![draw.geometry, draw.pixel, draw.target];
    buffers.extend(reads);
    submit_mesh(device, context, stream, &buffers, 0x2e)
}

/// Draw checked point work into the resident D32/S8 planes with no color attachments.
/// The caller resolves the ordered indirect arguments before calling this function.
///
/// # Safety
/// Bind only the audited lowered geometry and pixel programs from
/// `guest_indirect_point_shader`. The ordered draw has one instance and zero base vertex
/// and instance. The caller proves all accesses, resource bounds and primitive allocations
/// against the supplied BOs and effective count. Discard these planes after a failed draw.
pub unsafe fn draw_ngg_indirect_depth_mesh(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndirectDepthMesh<'_, '_>,
) -> Result<Duration, String> {
    unsafe { draw_ngg_indirect_depth_mesh_with_stencil_reference(device, context, draw, 0) }
}

/// The indirect point planner authenticates the stencil reference with the shader pair.
pub(crate) unsafe fn draw_ngg_indirect_depth_mesh_with_stencil_reference(
    device: &Device,
    context: &Context<'_>,
    draw: &NggIndirectDepthMesh<'_, '_>,
    stencil_reference: u8,
) -> Result<Duration, String> {
    check_indirect_point_count(draw.point_count)?;
    submit_depth_points(
        device,
        context,
        [draw.geometry, draw.pixel],
        draw.inputs,
        draw.depth_stencil,
        |stream, addresses| {
            emit_indirect_depth_shaders(
                stream,
                addresses,
                &draw.gs_user_data,
                &draw.ps_user_data,
                draw.pixel_profile,
            );
            emit_mesh_raster(stream, DEPTH_STENCIL_EXTENT, true);
            if draw.pixel_profile != PixelProfile::ConstantColor {
                stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // Generic scissor.
            }
            emit_depth_point_tests(stream, stencil_reference);
            stream.draw_points(draw.point_count);
        },
    )
}

pub(crate) fn check_direct_skin_point_count(
    points: u32,
    pixel_profile: PixelProfile,
) -> Result<(), String> {
    if (1..=4).contains(&points)
        || (matches!(points, 34 | 68) && pixel_profile == PixelProfile::Procedural)
    {
        Ok(())
    } else {
        Err("direct skinned depth draw count differs from the verified shader profile".into())
    }
}

/// Submit the measured direct skinned point shader on the depth-only GFX1036 path.
///
/// # Safety
/// Programs and all input ranges must be sealed and validated by the direct skin
/// planner. The ordered draw has one instance, zero base vertex and stencil reference 64.
/// Discard the depth and stencil planes after a failed draw.
pub(crate) unsafe fn draw_ngg_direct_skin_depth_mesh(
    device: &Device,
    context: &Context<'_>,
    draw: &NggDirectSkinDepthMesh<'_, '_>,
) -> Result<Duration, String> {
    check_direct_skin_point_count(draw.point_count, draw.pixel_profile)?;
    submit_depth_points(
        device,
        context,
        [draw.geometry, draw.pixel],
        draw.inputs,
        draw.depth_stencil,
        |stream, addresses| {
            emit_direct_skin_depth_state(
                stream,
                addresses,
                &draw.gs_user_data,
                &draw.ps_user_data,
                draw.pixel_profile,
            );
            stream.draw_points(draw.point_count);
        },
    )
}

fn submit_depth_points<'d>(
    device: &Device,
    context: &Context<'_>,
    [geometry, pixel]: [&Buffer<'d>; 2],
    inputs: &[&Buffer<'d>],
    attachments: &NativeDepthStencil<'d>,
    emit: impl FnOnce(&mut Stream, [u64; 2]),
) -> Result<Duration, String> {
    if inputs.is_empty() {
        return Err("native depth point draw has no bound shader data".into());
    }
    if context.query_reset_flags()? != 0 {
        return Err("preexisting graphics context reset".into());
    }
    let gs = ngg::shader_base(geometry)?;
    let ps = ngg::shader_base(pixel)?;
    let [depth, stencil] = attachments.buffers();
    let own = [gs, ps, depth.va, stencil.va];
    for (index, address) in own.iter().enumerate() {
        if own[..index].contains(address) || inputs.iter().any(|input| input.va == *address) {
            return Err(
                "native depth point programs, inputs and writable planes must be disjoint".into(),
            );
        }
    }
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    attachments.bind(&mut stream, true);
    emit(&mut stream, [gs, ps]);
    let mut buffers = vec![geometry, pixel, depth, stencil];
    buffers.extend_from_slice(inputs);
    submit_mesh(device, context, stream, &buffers, 0x2c)
}

fn check_indirect_point_count(points: u32) -> Result<(), String> {
    if !(1..=MAX_INDIRECT_DEPTH_POINTS).contains(&points) {
        return Err(
            "native indirect depth mesh point count exceeds the ordered cull profile".into(),
        );
    }
    Ok(())
}

fn submit_mesh(
    device: &Device,
    context: &Context<'_>,
    mut stream: Stream,
    resources: &[&Buffer<'_>],
    flush_metadata: u32,
) -> Result<Duration, String> {
    let ring = graphics_ring(device)?;
    let mut marker = device.alloc(4096, DOMAIN_GTT)?;
    marker.try_dwords()?[0] = 0;
    flush_output(&mut stream, marker.va, flush_metadata);
    stream.pad();

    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut buffers = vec![&ib, &marker];
    buffers.extend_from_slice(resources);
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &buffers, TIMEOUT)?;
    let reset = context.query_reset_flags()?;
    match completion {
        Wait::Done(elapsed) if reset == 0 && marker.try_dwords()?[0] == FENCE_VALUE => Ok(elapsed),
        _ => Err(format!(
            "GFX1036 NGG mesh draw did not complete cleanly ({completion:?}, reset {reset:#x})"
        )),
    }
}

fn emit_shaders(
    stream: &mut Stream,
    gs: u64,
    ps: u64,
    geometry_user: &[u32; 10],
    ps_vgprs: u32,
    pixel_user: &[u32],
) {
    emit_mesh_programs(
        stream,
        [gs, ps],
        [0x022c_0000 | (GS_VGPRS / 4 - 1), 0x0009_0014],
        0x022c_0000 | (ps_vgprs.div_ceil(4) - 1),
        geometry_user,
        pixel_user,
    );
    emit_mesh_stages(stream, 2, &[0, 1]);
}

fn emit_indirect_depth_shaders(
    stream: &mut Stream,
    addresses: [u64; 2],
    gs_user: &[u32; 11],
    ps_user: &[u32; 2],
    pixel_profile: PixelProfile,
) {
    match pixel_profile {
        PixelProfile::ConstantColor => {
            emit_depth_point_shaders(
                stream,
                addresses,
                [0x022c_01c3, 0x0009_0016],
                gs_user,
                ps_user,
            );
        }
        PixelProfile::Procedural | PixelProfile::MaskedMaterial => {
            let ps_rsrc1 = if pixel_profile == PixelProfile::MaskedMaterial {
                0x022c_0000
            } else {
                0x022c_0002
            };
            emit_mesh_programs(
                stream,
                addresses,
                [0x022c_01c3, 0x0009_0016],
                ps_rsrc1,
                gs_user,
                &[],
            );
            emit_mesh_stages(stream, 0x80, &[0]);
        }
    }
}

/// Append the measured four-point A0f7 direct skinned draw and its fixed pipeline state.
///
/// A submitter must first bind the audited shader programs, a writable 2560×1440 D32/S8
/// attachment and the complete ordered read footprint for the mesh and the skinning inputs.
/// This builds the draw packets; it performs no GPU submission or guest writeback.
pub fn emit_direct_skin_depth_points(
    stream: &mut Stream,
    addresses: [u64; 2],
    gs_user: &[u32; 10],
    ps_user: &[u32; 2],
) {
    emit_direct_skin_depth_state(
        stream,
        addresses,
        gs_user,
        ps_user,
        PixelProfile::ConstantColor,
    );
    stream.draw_points(4);
}

fn emit_direct_skin_depth_state(
    stream: &mut Stream,
    addresses: [u64; 2],
    gs_user: &[u32; 10],
    ps_user: &[u32; 2],
    pixel_profile: PixelProfile,
) {
    const GS_RSRC1: u32 = 0x022c_0180 | (DIRECT_SKIN_GEOMETRY_VGPRS / 4 - 1);
    let procedural = pixel_profile == PixelProfile::Procedural;
    let (ps_rsrc1, ps_user): (_, &[u32]) = if procedural {
        (0x022c_0002, &[])
    } else {
        (0x022c_0001, ps_user)
    };
    emit_mesh_programs(
        stream,
        addresses,
        [GS_RSRC1, 0x0009_0014],
        ps_rsrc1,
        gs_user,
        ps_user,
    );
    emit_mesh_stages(stream, 0x80, &[0]);
    emit_mesh_raster(stream, DEPTH_STENCIL_EXTENT, true);
    if procedural {
        stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // Generic scissor.
    }
    emit_depth_point_tests(stream, 64);
}

fn emit_depth_point_shaders(
    stream: &mut Stream,
    addresses: [u64; 2],
    gs_rsrc: [u32; 2],
    gs_user: &[u32],
    ps_user: &[u32; 2],
) {
    emit_mesh_programs(stream, addresses, gs_rsrc, 0x022c_0001, gs_user, ps_user);
    // The authentic GS exports position only. PS1a89's original input mapping and masked
    // color export stay in place so the native program uses the captured SPI/DB interface.
    emit_mesh_stages(stream, 0x80, &[0]);
}

fn emit_mesh_programs(
    stream: &mut Stream,
    [gs, ps]: [u64; 2],
    gs_rsrc: [u32; 2],
    ps_rsrc1: u32,
    geometry_user: &[u32],
    pixel_user: &[u32],
) {
    stream.set_sh(0x0c8, &[(gs >> 8) as u32, (gs >> 40) as u32]);
    stream.set_sh(0x08a, &gs_rsrc);
    stream.set_sh_indexed(0x087, 3, 0x003f_ffff);
    stream.set_sh_indexed(0x081, 3, 0x0000_ffff);
    stream.set_sh(0x08c, geometry_user);
    stream.set_sh(
        0x008,
        &[
            (ps >> 8) as u32,
            (ps >> 40) as u32,
            ps_rsrc1,
            (pixel_user.len() as u32) << 1,
        ],
    );
    if !pixel_user.is_empty() {
        stream.set_sh(0x00c, pixel_user);
    }
}

fn emit_mesh_stages(stream: &mut Stream, vs_out_config: u32, pixel_inputs: &[u32]) {
    stream.set_context(0x0286c4, &[vs_out_config]); // SPI_VS_OUT_CONFIG
    stream.set_context(0x028708, &[1, 4]); // SPI_SHADER_IDX_FORMAT, SPI_SHADER_POS_FORMAT
    stream.set_context(0x02881c, &[0]); // PA_CL_VS_OUT_CNTL
    stream.set_context(0x028a98, &[0]); // VGT_DRAW_PAYLOAD_CNTL
    stream.set_context(0x028b4c, &[128]); // GE_NGG_SUBGRP_CNTL, PRIM_AMP_FACTOR
    stream.set_context(0x028a44, &[0x0040_0801]); // VGT_GS_ONCHIP_CNTL
    stream.set_context(0x028aac, &[4]); // VGT_ESGS_RING_ITEMSIZE
    stream.set_context(0x0287fc, &[128]); // GE_MAX_OUTPUT_PER_SUBGROUP
    stream.set_context(0x028b38, &[128]); // VGT_GS_MAX_VERT_OUT
    stream.set_context(0x028b90, &[0]); // VGT_GS_INSTANCE_CNT
    stream.set_context(0x028a6c, &[2]); // VGT_GS_OUT_PRIM_TYPE, triangle strip
    stream.set_uconfig(0x03096c, &[0x201]); // GE_CNTL, one input primitive and vertex
    stream.set_uconfig(0x030980, &[0x7fe]); // GE_PC_ALLOC
    stream.set_context(0x028b54, &[0x0008_2030]); // VGT_SHADER_STAGES_EN, allocating fast launch
    stream.set_context(0x0286cc, &[2, 2]); // SPI_PS_INPUT_ENA/ADDR
    stream.set_context(0x0286d8, &[pixel_inputs.len() as u32]); // SPI_PS_IN_CONTROL
    stream.set_context(0x028644, pixel_inputs); // SPI_PS_INPUT_CNTL_n
    stream.set_context(0x0286e0, &[0x0100_0000]); // SPI_BARYC_CNTL
    stream.set_context(0x028710, &[0, 4]); // SPI_SHADER_Z_FORMAT/COL_FORMAT
}

fn emit_raster(stream: &mut Stream, extent: [u32; 2]) {
    emit_mesh_raster(stream, extent, false);
}

fn emit_mesh_raster(stream: &mut Stream, [width, height]: [u32; 2], indirect_depth: bool) {
    let extent = height << 16 | width;
    let x_mid = (width as f32 * 0.5).to_bits();
    let y_mid = (height as f32 * 0.5).to_bits();
    stream.set_context(0x028030, &[0, extent]); // PA_SC_SCREEN_SCISSOR_TL/BR
    stream.set_context(0x028204, &[0x8000_0000, 0x3fff_3fff]); // PA_SC_WINDOW_SCISSOR_TL/BR
    let screen_offset = if indirect_depth {
        0x002c_0050
    } else {
        0x0040_0040
    };
    stream.set_context(0x028234, &[screen_offset]); // PA_SU_HARDWARE_SCREEN_OFFSET
    if indirect_depth {
        // Keep the prior rectangle's 64 scanlines at each edge outside these draws.
        stream.set_context(0x028240, &[0x8040_0000, 0x0560_0a00]); // PA_SC_GENERIC_SCISSOR
        stream.set_uconfig(0x030928, &[0, 0]); // GE_INDX_OFFSET, GE_MULTI_PRIM_IB_RESET_EN
        stream.set_uconfig(0x030988, &[0]); // GE_USER_VGPR_EN
    }
    stream.set_context(0x028250, &[0x8000_0000, extent]); // PA_SC_VPORT_SCISSOR_0_TL/BR
    stream.set_context(0x02820c, &[0xffff]); // PA_SC_CLIPRECT_RULE
    stream.set_context(
        0x02843c,
        &[x_mid, x_mid, y_mid | 0x8000_0000, y_mid, 0x3f80_0000, 0],
    );
    stream.set_context(0x0282d0, &[0, 0x3f80_0000]); // PA_SC_VPORT_ZMIN/MAX_0
    let [guard_y, guard_x] = if indirect_depth {
        [0x4231_f49e, 0x41c4_cccb]
    } else if width == 1024 {
        [0x427b_fffe; 2]
    } else {
        [0x41f7_fffe; 2]
    };
    stream.set_context(0x028be8, &[guard_y, 0x3f80_0000, guard_x, 0x3f80_0000]);
    let polygon = if indirect_depth {
        0x0100_024a
    } else {
        0x0100_0248
    };
    stream.set_context(0x028810, &[0x0008_0000, polygon]); // PA_CL_CLIP_CNTL/PA_SU_SC_MODE_CNTL
    stream.set_context(0x028818, &[0x43f]); // PA_CL_VTE_CNTL
    stream.set_context(0x028a48, &[0x22, 0x7602_01bc]); // PA_SC_MODE_CNTL_0/1
    stream.set_context(0x028c40, &[0]); // PA_SC_SHADER_CONTROL
    stream.set_context(0x028c4c, &[0x6000]); // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    stream.set_context(0x028c38, &[u32::MAX, u32::MAX]); // PA_SC_AA_MASK
    stream.set_context(0x028be0, &[0]); // PA_SC_AA_CONFIG
}

fn emit_depth_point_tests(stream: &mut Stream, reference: u8) {
    // Late-Z, GEQUAL with depth writes, always-pass stencil and no shader depth export.
    stream.set_context(0x028800, &[0x0070_0767, 0, 0x00cc_0010, 0]);
    stream.set_context(0x028b78, &[0x1e9]); // D32_FLOAT polygon-offset format, offset disabled
    // REPLACE_TEST uses STENCILTESTVAL and a full front-face write mask. Keep on failure.
    let reference = u32::from(reference);
    stream.set_context(
        0x02842c,
        &[
            0x0003_0030,
            0x01ff_ff00 | reference,
            0x0100_0000 | reference,
        ],
    );
    stream.set_context(0x028238, &[0, 0]); // CB_TARGET_MASK/CB_SHADER_MASK
}

fn emit_stencil(
    stream: &mut Stream,
    address: u64,
    [width, height]: [u32; 2],
    mask: MeshStencilWriteMask,
) {
    stream.set_context(0x028000, &[0, 1]); // DB_RENDER_CONTROL/DB_COUNT_CONTROL
    stream.set_context(0x028008, &[0]); // DB_DEPTH_VIEW
    stream.set_context(0x02800c, &[0, 0x0800_0000]); // DB_RENDER_OVERRIDE/2
    stream.set_context(0x028014, &[0]); // DB_HTILE_DATA_BASE
    stream.set_context(0x02801c, &[(height - 1) << 16 | (width - 1)]); // DB_DEPTH_SIZE_XY
    stream.set_context(
        0x028040,
        &[0, 0x181, 0, (address >> 8) as u32, 0, (address >> 8) as u32],
    );
    stream.set_context(
        0x028068,
        &[0, (address >> 40) as u32, 0, (address >> 40) as u32, 0],
    );
    stream.set_context(0x028abc, &[0]); // DB_HTILE_SURFACE
    stream.set_context(0x028800, &[0x0070_0771, 0, 0x00cc_0010, 0x10]);
    let front_refmask = 0x0100_ffff | u32::from(mask.bits()) << 16;
    stream.set_context(0x02842c, &[0x0003_0030, front_refmask, 0x0100_00ff]);
    stream.set_context(0x028238, &[0, 0xf]); // CB_TARGET_MASK/CB_SHADER_MASK
}

fn flush_output(stream: &mut Stream, address: u64, flush_metadata: u32) {
    let lo = address as u32;
    let hi = (address >> 32) as u32;
    stream.dw.extend([
        0xc000_4600,
        flush_metadata,
        0xc006_4900,
        0x0070_3514,
        0x2300_0000,
        lo,
        hi,
        FENCE_VALUE,
        0,
        0,
        0xc005_3c00,
        0x13,
        lo,
        hi,
        FENCE_VALUE,
        u32::MAX,
        4,
        0xc000_4200,
        0, // PFP_SYNC_ME
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_stencil::StencilLayout;

    #[test]
    fn indirect_depth_stencil_reference_changes_only_the_test_values() {
        let mut original = Stream::default();
        let mut reference_eight = Stream::default();
        emit_depth_point_tests(&mut original, 0);
        emit_depth_point_tests(&mut reference_eight, 8);
        let start = original
            .dw
            .windows(5)
            .position(|words| words == [0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff00, 0x0100_0000])
            .unwrap();
        original.dw[start + 3] = 0x01ff_ff08;
        original.dw[start + 4] = 0x0100_0008;
        assert_eq!(reference_eight.dw, original.dw);
    }

    #[test]
    fn indirect_depth_points_program_the_measured_allocating_ngg_and_depth_state() {
        assert!(check_indirect_point_count(0).is_err());
        assert!(check_indirect_point_count(1).is_ok());
        assert!(check_indirect_point_count(MAX_INDIRECT_DEPTH_POINTS).is_ok());
        assert!(check_indirect_point_count(MAX_INDIRECT_DEPTH_POINTS + 1).is_err());

        let mut stream = Stream::default();
        emit_indirect_depth_shaders(
            &mut stream,
            [0x1080_0000, 0x1080_1000],
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            &[21, 22],
            PixelProfile::ConstantColor,
        );
        emit_mesh_raster(&mut stream, DEPTH_STENCIL_EXTENT, true);
        emit_depth_point_tests(&mut stream, 0);
        stream.draw_points(173);
        flush_output(&mut stream, 0x1080_4000, 0x2c);

        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x022c_01c3, 0x0009_0016],
            &[
                0xc00b_7600,
                0x08c,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
            ],
            &[0xc004_7600, 0x008, 0x0010_8010, 0, 0x022c_0001, 4],
            &[0xc002_7600, 0x00c, 21, 22],
            &[0xc001_6900, 0x1b1, 0x80],
            &[0xc002_6900, 0x1b3, 2, 2],
            &[0xc001_6900, 0x1b6, 1],
            &[0xc001_6900, 0x191, 0],
            &[0xc001_6900, 0x2d5, 0x0008_2030],
            &[0xc001_6900, 0x2d3, 128],
            &[0xc001_6900, 0x1ff, 128],
            &[0xc002_6900, 0x00c, 0, 0x05a0_0a00],
            &[0xc001_6900, 0x08d, 0x002c_0050],
            &[0xc002_6900, 0x090, 0x8040_0000, 0x0560_0a00],
            &[0xc002_6900, 0x094, 0x8000_0000, 0x05a0_0a00],
            &[
                0xc004_6900,
                0x2fa,
                0x4231_f49e,
                0x3f80_0000,
                0x41c4_cccb,
                0x3f80_0000,
            ],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff00, 0x0100_0000],
            &[0xc002_6900, 0x08e, 0, 0],
            &[
                0xc001_7a00,
                0x1000_0242,
                1,
                0xc000_2f00,
                1,
                0xc001_2d00,
                173,
                2,
            ],
            &[
                0xc000_4600,
                0x2c,
                0xc006_4900,
                0x0070_3514,
                0x2300_0000,
                0x1080_4000,
                0,
                2,
            ],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "missing native indirect depth mesh packet {packet:x?}"
            );
        }
    }

    #[test]
    fn direct_skin_programs_four_points_with_ten_gs_words_and_stencil_reference_64() {
        let mut stream = Stream::default();
        emit_direct_skin_depth_points(
            &mut stream,
            [0x1080_0000, 0x1080_1000],
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            &[21, 22],
        );
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x08a, 0x022c_0188, 0x0009_0014],
            &[0xc00a_7600, 0x08c, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            &[0xc004_7600, 0x008, 0x0010_8010, 0, 0x022c_0001, 4],
            &[0xc002_7600, 0x00c, 21, 22],
            &[0xc001_6900, 0x1b1, 0x80],
            &[0xc001_6900, 0x2d5, 0x0008_2030],
            &[0xc002_6900, 0x090, 0x8040_0000, 0x0560_0a00],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040],
            &[0xc002_6900, 0x08e, 0, 0],
            &[
                0xc001_7a00,
                0x1000_0242,
                1,
                0xc000_2f00,
                1,
                0xc001_2d00,
                4,
                2,
            ],
        ];
        for packet in packets {
            assert!(
                stream
                    .dw
                    .windows(packet.len())
                    .any(|words| words == *packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn direct_skin_procedural_uses_full_scissor_and_no_pixel_user_registers() {
        for count in [34, 68] {
            assert!(check_direct_skin_point_count(count, PixelProfile::Procedural).is_ok());
            assert!(check_direct_skin_point_count(count, PixelProfile::ConstantColor).is_err());
            assert!(check_direct_skin_point_count(count, PixelProfile::MaskedMaterial).is_err());
        }
        for count in [0, 5, 33, 35, 67, 69] {
            assert!(check_direct_skin_point_count(count, PixelProfile::Procedural).is_err());
        }
        let mut stream = Stream::default();
        emit_direct_skin_depth_state(
            &mut stream,
            [0x1080_0000, 0x1080_1000],
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            &[0; 2],
            PixelProfile::Procedural,
        );
        assert!(
            stream
                .dw
                .windows(6)
                .any(|words| { words == [0xc004_7600, 0x008, 0x0010_8010, 0, 0x022c_0002, 0] })
        );
        assert!(
            !stream
                .dw
                .windows(2)
                .any(|words| words == [0xc002_7600, 0x00c])
        );
        assert_eq!(
            stream
                .dw
                .windows(4)
                .rfind(|words| words[..2] == [0xc002_6900, 0x090]),
            Some([0xc002_6900, 0x090, 0x8000_0000, 0x3fff_3fff].as_slice()),
        );
        assert!(
            stream.dw.windows(5).any(|words| {
                words == [0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040]
            })
        );
    }

    #[test]
    fn measured_mesh_extent_programs_scissors_viewport_and_stencil() {
        for (points, side, half) in [
            (92, 2048, 0x4480_0000),
            (92, 256, 0x4300_0000),
            (52, 256, 0x4300_0000),
            (23, 256, 0x4300_0000),
            (130, 256, 0x4300_0000),
        ] {
            let extent = mesh_stencil_extent(points, MeshStencilWriteMask::BitOne, side).unwrap();
            assert_eq!(extent, [side; 2]);
            let mut stream = Stream::default();
            emit_raster(&mut stream, extent);
            emit_stencil(&mut stream, 0x12_0000, extent, MeshStencilWriteMask::BitOne);
            stream.draw_points(points);
            let screen = side << 16 | side;
            let db_size = (side - 1) << 16 | (side - 1);
            assert!(
                stream
                    .dw
                    .windows(4)
                    .any(|p| p == [0xc002_6900, 0x0c, 0, screen])
            );
            assert!(
                stream
                    .dw
                    .windows(4)
                    .any(|p| p == [0xc002_6900, 0x94, 0x8000_0000, screen])
            );
            assert!(stream.dw.windows(8).any(|p| p
                == [
                    0xc006_6900,
                    0x10f,
                    half,
                    half,
                    half | 0x8000_0000,
                    half,
                    0x3f80_0000,
                    0,
                ]));
            assert!(stream.dw.windows(3).any(|p| p == [0xc001_6900, 7, db_size]));
            assert!(stream.dw.ends_with(&[0xc001_2d00, points, 2]));
            assert_eq!(
                StencilLayout::new(side, side).unwrap().storage_bytes(),
                side as usize * side as usize
            );
        }
        assert_eq!(mesh_extent(92).unwrap(), [2048; 2]);
        assert!(mesh_extent(22).is_err());
        assert!(mesh_extent(24).is_err());
        assert!(mesh_extent(51).is_err());
        assert!(mesh_extent(93).is_err());
        assert!(mesh_extent(129).is_err());
        assert!(mesh_extent(131).is_err());
    }

    #[test]
    fn measured_stencil_masks_change_only_the_front_write_bits() {
        for points in [23, 52, 92, 130] {
            assert_eq!(
                MeshStencilWriteMask::for_point_count(points, 2).unwrap(),
                MeshStencilWriteMask::BitOne
            );
        }
        for (points, mask) in [(23, 1), (52, 1), (92, 1), (129, 2), (130, 0), (130, 3)] {
            assert!(MeshStencilWriteMask::for_point_count(points, mask).is_err());
        }
        let mut packets = [Stream::default(), Stream::default()];
        for (index, stream) in packets.iter_mut().enumerate() {
            let mask = MeshStencilWriteMask::for_point_count(130, index as u32 + 1).unwrap();
            emit_stencil(stream, 0x12_0000, [256; 2], mask);
        }
        let [bit_zero, bit_one] = packets.map(|stream| stream.dw);
        let packet = bit_zero
            .windows(5)
            .position(|p| p == [0xc003_6900, 0x10b, 0x0003_0030, 0x0101_ffff, 0x0100_00ff])
            .unwrap();
        let mut expected = bit_zero;
        expected[packet + 3] = 0x0102_ffff;
        assert_eq!(bit_one, expected);
    }

    #[test]
    fn full_resolution_130_point_mesh_uses_measured_stencil_mask_and_extent() {
        let extent = mesh_stencil_extent(130, MeshStencilWriteMask::BitZero, 2048).unwrap();
        assert_eq!(extent, [2048; 2]);
        assert_eq!(mesh_extent_for_side(130, 2048).unwrap(), extent);
        assert_eq!(mesh_extent(130).unwrap(), [256; 2]);
        assert!(mesh_stencil_extent(130, MeshStencilWriteMask::BitOne, 2048).is_err());
        assert!(mesh_extent_for_side(23, 2048).is_err());
        assert!(mesh_extent_for_side(52, 2048).is_err());
        assert!(mesh_stencil_extent(92, MeshStencilWriteMask::BitZero, 256).is_err());
        assert!(mesh_extent_for_side(130, 512).is_err());

        let mut stream = Stream::default();
        emit_raster(&mut stream, extent);
        emit_stencil(
            &mut stream,
            0x12_0000,
            extent,
            MeshStencilWriteMask::BitZero,
        );
        stream.draw_points(130);
        assert!(
            stream
                .dw
                .windows(4)
                .any(|p| p == [0xc002_6900, 0x94, 0x8000_0000, 0x0800_0800])
        );
        assert!(
            stream
                .dw
                .windows(3)
                .any(|p| p == [0xc001_6900, 7, 0x07ff_07ff])
        );
        assert!(
            stream
                .dw
                .windows(5)
                .any(|p| p == [0xc003_6900, 0x10b, 0x0003_0030, 0x0101_ffff, 0x0100_00ff])
        );
        assert!(stream.dw.ends_with(&[0xc001_2d00, 130, 2]));
    }

    #[test]
    fn measured_1024_mesh_programs_its_guard_band_and_bit_zero_stencil() {
        let extent = mesh_stencil_extent(130, MeshStencilWriteMask::BitZero, 1024).unwrap();
        assert_eq!(extent, [1024; 2]);
        assert_eq!(mesh_extent_for_side(130, 1024).unwrap(), extent);
        assert!(mesh_stencil_extent(130, MeshStencilWriteMask::BitOne, 1024).is_err());
        assert!(mesh_extent_for_side(92, 1024).is_err());
        assert_eq!(
            StencilLayout::new(1024, 1024).unwrap().storage_bytes(),
            0x10_0000
        );
        let mut stream = Stream::default();
        emit_raster(&mut stream, extent);
        emit_stencil(
            &mut stream,
            0x12_0000,
            extent,
            MeshStencilWriteMask::BitZero,
        );
        stream.draw_points(130);
        for packet in [
            &[0xc002_6900, 0x94, 0x8000_0000, 0x0400_0400][..],
            &[
                0xc006_6900,
                0x10f,
                0x4400_0000,
                0x4400_0000,
                0xc400_0000,
                0x4400_0000,
                0x3f80_0000,
                0,
            ],
            &[
                0xc004_6900,
                0x2fa,
                0x427b_fffe,
                0x3f80_0000,
                0x427b_fffe,
                0x3f80_0000,
            ],
            &[0xc001_6900, 7, 0x03ff_03ff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x0101_ffff, 0x0100_00ff],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|p| p == packet),
                "{packet:x?}"
            );
        }
        assert!(stream.dw.ends_with(&[0xc001_2d00, 130, 2]));
    }

    // Authored GFX1036 wave64 fixture. Wave 0 resets EXEC, allocates three vertices and
    // one primitive, then exports the same triangle for every input point.
    const TRIANGLE_MESH: &[u32] = &[
        0xbefe04c1, 0x9380ff03, 0x00040018, 0xbf068000, 0xbf840028, 0xbefc03ff, 0x00001003,
        0xbf800000, 0xbf900009, 0xd7650000, 0x000100c1, 0xd7660000, 0x000200c1, 0xd4c20006,
        0x00020080, 0xbe882406, 0x7e0202ff, 0x00200400, 0xf8000941, 0x00000001, 0xbf8cff0f,
        0xbefe0408, 0xd4c40006, 0x00020083, 0x87fe067e, 0x7e0202f1, 0x7e0402f1, 0x7e060280,
        0x7e0802f2, 0xd4c2006a, 0x00020081, 0xd5010001, 0x01a9e101, 0xd4c2006a, 0x00020082,
        0xd5010001, 0x01a90101, 0xd5010002, 0x01a9e102, 0xf80008cf, 0x04030201, 0xf800020f,
        0x04030303, 0xf800021f, 0x04030303, 0xbf810000, 0xbf9f0000,
    ];

    #[test]
    #[ignore = "requires an idle GFX1036 render node"]
    fn native_stencil_preserves_bits_and_updates_triangle_coverage() {
        let path = std::env::var("AMD_DIRECT_RENDER_NODE")
            .unwrap_or_else(|_| "/dev/dri/renderD129".into());
        let device = Device::open(&path).unwrap();
        let context = device.context().unwrap();
        for points in [52, STENCIL_POINT_COUNT] {
            verify_native_stencil(&device, &context, points);
        }
    }

    fn verify_native_stencil(device: &Device, context: &Context<'_>, points: u32) {
        let [width, height] = mesh_extent(points).unwrap();
        let layout = StencilLayout::new(width, height).unwrap();
        let before: Vec<_> = (0..width * height)
            .map(|index| (index ^ (index >> 11) ^ (index >> 7)) as u8)
            .collect();
        let mut stencil = NativeStencil::upload(device, layout, &before).unwrap();

        let mut geometry = device.alloc(4096, DOMAIN_GTT).unwrap();
        let code = geometry.try_dwords().unwrap();
        code.fill(0xbf9f_0000);
        code[..TRIANGLE_MESH.len()].copy_from_slice(TRIANGLE_MESH);
        let mut resources = device.alloc(4096, DOMAIN_GTT).unwrap();
        resources.try_bytes().unwrap().fill(0);
        let range = |offset, bytes| NggDataRange {
            buffer: &resources,
            offset,
            bytes,
        };
        // SAFETY: the authored geometry has no memory accesses and exports a fixed triangle.
        unsafe {
            draw_ngg_mesh_stencil(
                device,
                context,
                &NggMeshStencilDraw {
                    geometry: &geometry,
                    point_count: points,
                    srt: range(0, 72),
                    vertex_stream: range(256, 16),
                    inputs: &[],
                    stencil: &stencil,
                },
            )
        }
        .unwrap();
        let after = stencil.read_rows().unwrap();

        let top = (height / 4) as f32;
        let middle = (width / 2) as f32;
        let mut changed = 0;
        for (i, (&old, &new)) in before.iter().zip(&after).enumerate() {
            let px = (i as u32 % width) as f32 + 0.5;
            let py = (i as u32 / width) as f32 + 0.5;
            let horizontal = (py - top) * 0.5;
            let delta = (px - middle).abs();
            let covered = (top..3.0 * top).contains(&py) && delta < horizontal;
            let expected = old | if covered { 2 } else { 0 };
            assert_eq!(new, expected, "wrong stencil at ({px},{py})");
            changed += usize::from(old != new);
        }
        assert_eq!(changed, width as usize * height as usize / 16);
    }
}
