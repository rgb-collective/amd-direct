//! The captured world draws on private Raphael color and depth planes.

#[path = "ngg_indexed_world.rs"]
pub(super) mod indexed_world;

use super::{
    ColorTargetFormat, DEPTH_STENCIL_EXTENT, LinearColorTarget, NativeDepthStencil,
    depth_stencil::{guarded_payload, guarded_plane_initialized},
    graphics_ring, ngg, ngg_mrt, triangle_state,
};
use crate::{
    amdgpu::{Buffer, Context, Device},
    guest_cull_plan,
    guest_world_mrt::{ACE_GROUPED_MAX_POINTS, GS7F03_MAX_INLINE_ITEMS, check_a209_arguments, check_f7ca_arguments},
    pm4::Stream,
};
use std::time::Duration;

pub const WORLD_MRT_COLOR_BYTES: usize =
    DEPTH_STENCIL_EXTENT[0] as usize * DEPTH_STENCIL_EXTENT[1] as usize * 4;
pub const WORLD_MRT_GS_VGPRS: u32 = 72;
pub const WORLD_MRT_PS_VGPRS: u32 = 40;
pub const WORLD_MRT_POINTS: u32 = 14;
const MAX_DIRECT_POINTS: u32 = 128;
const MAX_INDIRECT_POINTS: u32 = guest_cull_plan::MAX_GROUPS * guest_cull_plan::THREADS[0];

pub(crate) fn check_gs9302_arguments(
    point_count: u32,
    selector: u32,
    ordered_args: [u32; 4],
) -> Result<(), String> {
    if ordered_args != [point_count, 1, 0, 0]
        || !(1..=2).contains(&point_count)
        || (selector != 0
            && (point_count != 1
                || selector & 0x0800_0000 == 0
                || !(1..=4).contains(&(selector >> 29))))
    {
        return Err("GS9302 requires checked standalone point arguments".into());
    }
    Ok(())
}

pub(crate) fn check_gs7f03_arguments(
    point_count: u32,
    selector: u32,
    ordered_args: [u32; 4],
) -> Result<(), String> {
    if !(1..=GS7F03_MAX_INLINE_ITEMS.div_ceil(2)).contains(&point_count)
        || ordered_args != [point_count, 1, 0, 0]
        || selector & 0xf800_0000 != 0x3800_0000
    {
        return Err("GS7F03 requires its checked grouped point arguments".into());
    }
    Ok(())
}

pub(crate) fn check_gs8661_arguments(
    point_count: u32,
    selector: u32,
    ordered_args: [u32; 4],
) -> Result<(), String> {
    if point_count != 1 || ordered_args != [1, 1, 0, 0] || selector & 0xf800_0000 != 0x5800_0000 {
        return Err("GS8661 requires its checked shift-two point arguments".into());
    }
    Ok(())
}

pub(crate) fn check_gs93f3_arguments(
    point_count: u32,
    selector: u32,
    ordered_args: [u32; 4],
) -> Result<(), String> {
    let mode = selector & 0xf800_0000;
    let count = match (selector, mode) {
        (0, 0) | (_, 0x1800_0000 | 0x3800_0000) => 1,
        (_, 0x5800_0000) => 2,
        _ => return Err("GS93F3 selector differs from the checked draw profiles".into()),
    };
    if point_count != count || ordered_args != [count, 1, 0, 0] {
        return Err("GS93F3 arguments differ from its checked selector mode".into());
    }
    Ok(())
}

pub(crate) fn check_gs74df_arguments(
    point_count: u32,
    selector: u32,
    ordered_args: [u32; 4],
) -> Result<(), String> {
    if point_count != 1 || ordered_args != [1, 1, 0, 0] || selector & 0xf800_0000 != 0x5800_0000 {
        return Err("GS74DF requires one ordered shift-two compact point".into());
    }
    Ok(())
}

fn check_a57e_arguments(
    point_count: u32,
    selector: u32,
    arguments: [u32; 4],
) -> Result<(), String> {
    // The resource planner must separately prove every reached cluster and object.
    if !(1..=65).contains(&point_count) || selector != 0 || arguments != [point_count, 1, 0, 0] {
        return Err("GS A57E requires bounded standalone selector-zero point arguments".into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum ShaderPair {
    Direct,
    DirectDither,
    StandaloneDither,
    StandaloneGs9302,
    StandaloneGs7f03,
    StandaloneGs8661,
    StandaloneGsA57e,
    StandaloneGs6dce,
    StandaloneGs175d,
    AceIndexedGsA209,
    IndirectGs53efB402,
    AceCompactGs5aaf,
    AceCompactGs9546,
    AceIndexedGs93f3,
    AceIndexedGs74df,
    AceIndexedGs74dfFold3,
    DirectLegacyPalette,
    DirectPalette,
    DirectGs16d7Ps5c68,
    IndirectGs3e75Ps5c68,
    Indirect,
    IndirectBb19Fe36,
    IndirectEaf9C222,
    IndirectE959,
    IndirectE075,
    IndirectC939,
    IndirectDd03C94d,
    Indirect907eC94d,
    IndirectDecal,
    IndirectDecalWave32,
    IndirectDither,
    IndirectFfd6,
    IndirectFrontFace,
    IndirectLayered,
    IndirectLayered5A3d,
    Indirect7AaeA93a,
    IndirectSixInterpolants,
    IndirectSixTargets,
    IndirectTerrainOverlay,
}

impl ShaderPair {
    fn vgprs(self) -> [u32; 2] {
        match self {
            Self::Direct => [WORLD_MRT_GS_VGPRS, WORLD_MRT_PS_VGPRS],
            Self::DirectDither => [37, 29],
            Self::StandaloneDither => [57, 37],
            Self::StandaloneGs9302 => [77, 37],
            Self::StandaloneGs7f03 => [113, 70],
            Self::StandaloneGs8661 => [90, 70],
            Self::StandaloneGsA57e => [65, 37],
            Self::StandaloneGs6dce => [83, 37],
            Self::StandaloneGs175d => [133, 49],
            Self::AceIndexedGsA209 => [125, 49],
            Self::IndirectGs53efB402 => [81, 49],
            Self::AceCompactGs5aaf => [52, 25],
            Self::AceCompactGs9546 => [47, 23],
            Self::AceIndexedGs93f3 => [57, 39],
            Self::AceIndexedGs74df | Self::AceIndexedGs74dfFold3 => [56, 37],
            Self::DirectLegacyPalette => [64, 40],
            Self::DirectPalette => [57, 41],
            Self::DirectGs16d7Ps5c68 => [61, 41],
            Self::IndirectGs3e75Ps5c68 => [39, 41],
            Self::Indirect => [36, 44],
            Self::IndirectBb19Fe36 => [50, 68],
            Self::IndirectEaf9C222 => [33, 45],
            Self::IndirectE959 => [21, 41],
            Self::IndirectE075 => [44, 56],
            Self::IndirectC939 => [45, 66],
            Self::IndirectDd03C94d => [108, 39],
            Self::Indirect907eC94d => [80, 39],
            Self::IndirectDecal => [41, 56],
            Self::IndirectDecalWave32 => [45, 53],
            Self::IndirectDither => [33, 37],
            Self::IndirectFfd6 => [41, 45],
            Self::IndirectFrontFace => [36, 37],
            Self::IndirectLayered => [57, 72],
            Self::IndirectLayered5A3d => [73, 85],
            Self::Indirect7AaeA93a => [69, 93],
            Self::IndirectSixInterpolants => [44, 40],
            Self::IndirectSixTargets => [36, 41],
            Self::IndirectTerrainOverlay => [50, 41],
        }
    }

    pub(crate) const fn color_targets(self) -> usize {
        match self {
            Self::IndirectDd03C94d | Self::Indirect907eC94d => 3,
            Self::IndirectSixTargets
            | Self::IndirectBb19Fe36
            | Self::IndirectC939
            | Self::IndirectE075
            | Self::IndirectDecal
            | Self::IndirectDecalWave32
            | Self::IndirectLayered5A3d
            | Self::IndirectFfd6
            | Self::Indirect7AaeA93a => 6,
            _ => 5,
        }
    }

    const fn color_mask(self) -> u32 {
        match self {
            Self::IndirectDd03C94d | Self::Indirect907eC94d => 0x0000_03ff,
            Self::IndirectSixTargets
            | Self::IndirectBb19Fe36
            | Self::IndirectC939
            | Self::IndirectE075
            | Self::IndirectDecal
            | Self::IndirectDecalWave32
            | Self::IndirectLayered5A3d
            | Self::IndirectFfd6
            | Self::Indirect7AaeA93a => 0x00f3_ffff,
            _ => COLOR_MASK,
        }
    }

    const fn pixel_wave32(self) -> bool {
        matches!(self, Self::IndirectDecalWave32)
    }

    const fn is_c94d(self) -> bool {
        matches!(self, Self::IndirectDd03C94d | Self::Indirect907eC94d)
    }
}

const FORMATS: [ColorTargetFormat; 6] = [
    ColorTargetFormat::Rgba8Srgb,
    ColorTargetFormat::Rgba8Unorm,
    ColorTargetFormat::Rgba8Unorm,
    ColorTargetFormat::Rgba8Unorm,
    ColorTargetFormat::Rg16Float,
    ColorTargetFormat::Rgba8Unorm,
];
const C94D_FORMATS: [ColorTargetFormat; 3] = [
    ColorTargetFormat::Rgba8Srgb,
    ColorTargetFormat::Rgba8Unorm,
    ColorTargetFormat::Rg16Float,
];
const GS_RSRC2: u32 = 0x0009_0018;
const COLOR_MASK: u32 = 0x0003_ffff;
const EXTENT_PACKED: u32 = (DEPTH_STENCIL_EXTENT[1] << 16) | DEPTH_STENCIL_EXTENT[0];
const CB_INFO: u32 = 0x028c70;
const CB_STRIDE: u32 = 0x3c;

fn color_formats(count: usize) -> Result<&'static [ColorTargetFormat], String> {
    match count {
        3 => Ok(&C94D_FORMATS),
        5 | 6 => Ok(&FORMATS[..count]),
        _ => Err("world MRT requires its measured three, five or six color planes".into()),
    }
}

fn layout(format: ColorTargetFormat) -> Result<LinearColorTarget, String> {
    let [width, height] = DEPTH_STENCIL_EXTENT;
    let layout = LinearColorTarget::new(width, height, format)?;
    if layout.byte_size() != WORLD_MRT_COLOR_BYTES as u64 || layout.row_pitch() != width * 4 {
        return Err("world MRT requires exactly packed native color rows".into());
    }
    Ok(layout)
}

/// Full single-sample logical color planes in their observed attachment order.
pub struct NativeWorldColorTargets<'d, const N: usize = 5> {
    planes: [Buffer<'d>; N],
}

impl<'d, const N: usize> NativeWorldColorTargets<'d, N> {
    pub fn upload(device: &'d Device, packed: [&[u8]; N]) -> Result<Self, String> {
        let formats = color_formats(N)?;
        if packed
            .iter()
            .any(|plane| plane.len() != WORLD_MRT_COLOR_BYTES)
        {
            return Err("world MRT needs complete packed color planes".into());
        }
        graphics_ring(device)?;
        let mut planes = Vec::with_capacity(N);
        for (&format, packed) in formats.iter().zip(packed) {
            let layout = layout(format)?;
            planes.push(guarded_plane_initialized(
                device,
                layout.byte_size() as usize,
                256,
                packed,
            )?);
        }
        let planes = planes
            .try_into()
            .map_err(|_| "world MRT color plane count changed")?;
        Ok(Self { planes })
    }

    /// Copies completed planes. Pending submissions prevent access to the mappings.
    /// Discard the targets after a failed draw.
    pub fn readback(&mut self) -> Result<[Vec<u8>; N], String> {
        Ok(self.completed_planes()?.map(<[u8]>::to_vec))
    }

    /// Borrows every native payload only after validating all mapped attachment guards.
    pub(crate) fn completed_planes(&mut self) -> Result<[&[u8]; N], String> {
        let mut planes = [&[][..]; N];
        for (payload, plane) in planes.iter_mut().zip(&mut self.planes) {
            *payload = guarded_payload(plane.try_bytes()?, WORLD_MRT_COLOR_BYTES)?;
        }
        Ok(planes)
    }
}

pub struct NggWorldMrtDraw<'a, 'd, const N: usize = 5> {
    pub geometry: &'a Buffer<'d>,
    pub pixel: &'a Buffer<'d>,
    pub gs_user_data: [u32; 12],
    pub ps_user_data: [u32; 12],
    pub inputs: &'a [&'a Buffer<'d>],
    pub colors: &'a NativeWorldColorTargets<'d, N>,
    pub depth_stencil: &'a NativeDepthStencil<'d>,
    pub point_count: u32,
}

#[derive(Clone, Copy)]
pub struct WorldMrtRaster {
    pub stencil_reference: u8,
    pub sample_masks: [u32; 2],
}

impl WorldMrtRaster {
    pub(crate) fn validate(self) -> Result<(), String> {
        if !matches!(self.stencil_reference, 0 | 64) {
            return Err("world MRT requires a checked stencil reference".into());
        }
        Ok(())
    }

    pub(crate) fn validate_for_pair(self, pair: ShaderPair) -> Result<(), String> {
        if matches!(pair, ShaderPair::StandaloneGsA57e) && self.sample_masks != [u32::MAX; 2] {
            return Err("world GS A57E requires its checked sample masks".into());
        }
        if matches!(pair, ShaderPair::StandaloneGs9302)
            && (self.stencil_reference != 0x40 || self.sample_masks != [u32::MAX; 2])
        {
            return Err("world GS9302 requires its checked stencil and sample masks".into());
        }
        if matches!(pair, ShaderPair::IndirectGs53efB402) {
            if self.stencil_reference != 0x13
                || !matches!(
                    self.sample_masks,
                    [0, 0x0000_ffff | 0xffff_0000]
                        | [0x0000_ffff | 0xffff_0000, 0]
                        | [u32::MAX, u32::MAX]
                )
            {
                return Err("GS53EF and PSB402 require their captured stencil reference and sample masks".into());
            }
            return Ok(());
        }
        let (profile, reference) = match pair {
            ShaderPair::StandaloneGs7f03 => ("world GS7F03", 0x40),
            ShaderPair::StandaloneGs8661 => ("world GS8661", 0x40),
            ShaderPair::StandaloneGs6dce => ("world GS6DCE", 0x40),
            ShaderPair::StandaloneGs175d => ("world GS175D", 0x13),
            ShaderPair::AceIndexedGsA209 => ("world GS A209", 0x13),
            ShaderPair::AceCompactGs5aaf => ("GS5AAF/PS0D45 world draw", 2),
            ShaderPair::AceCompactGs9546 => ("GS9546/PS2120 world draw", 0),
            ShaderPair::AceIndexedGs93f3 => ("world GS93F3", 0),
            ShaderPair::AceIndexedGs74df | ShaderPair::AceIndexedGs74dfFold3 => ("world GS74DF", 0),
            ShaderPair::DirectGs16d7Ps5c68 => ("GS16D7/PS5C68 world draw", 0x40),
            ShaderPair::IndirectGs3e75Ps5c68 => ("GS3E75/PS5C68 world draw", 0x40),
            ShaderPair::IndirectTerrainOverlay => ("world terrain overlay", 0x41),
            ShaderPair::IndirectBb19Fe36 => ("GSBB19/PSFE36 world draw", 0x41),
            ShaderPair::IndirectEaf9C222 => ("GSEAF9/PSC222 world draw", 0),
            ShaderPair::IndirectE959 => ("GS5DEE/PSE959 world draw", 4),
            ShaderPair::IndirectE075 => ("GSE075/PS1E5E world draw", 0),
            ShaderPair::IndirectC939 => ("C939 world draw", 0x41),
            ShaderPair::Indirect7AaeA93a => ("GS7AAE/PSA93A world draw", 0x41),
            ShaderPair::IndirectLayered5A3d => ("world GS5A3D/PS3716", 0x41),
            ShaderPair::IndirectDd03C94d | ShaderPair::Indirect907eC94d => ("C94D world draw", 3),
            _ => return self.validate(),
        };
        if self.stencil_reference != reference || self.sample_masks != [u32::MAX; 2] {
            return Err(format!(
                "{profile} requires its checked stencil reference and sample masks"
            ));
        }
        Ok(())
    }
}

/// Draws the measured 14 direct NGG points, with native CB, Z and stencil writes.
///
/// # Safety
/// The caller must bind the audited B39E retail GS and 3A0B PS as wave64
/// programs with at most the declared VGPR allocations and no scratch. Validate
/// every direct and indirect resource addressed by the rebased user registers.
/// Supply each referenced BO in `inputs` and hold the preceding logical
/// attachment contents. Discard attachments after a failed draw.
pub unsafe fn draw_ngg_world_mrt(
    device: &Device,
    context: &Context<'_>,
    draw: &NggWorldMrtDraw<'_, '_>,
    raster: WorldMrtRaster,
) -> Result<Duration, String> {
    // This wrapper carries the public five-target direct shader contract.
    unsafe {
        draw_ordered_world(
            device,
            context,
            draw,
            [draw.point_count, 1, 0, 0],
            raster,
            ShaderPair::Direct,
        )
    }
}

/// Draws the 8541/8403 profile using a point count from retired cull arguments.
///
/// # Safety
/// The caller must bind the audited 8541 retail GS and 8403 PS as wave64
/// programs with at most 36 and 44 VGPRs, respectively, and no scratch. Supply
/// current arguments from the retired producer and prove the matching list
/// interval and every resource read by the audited programs. Retain the input
/// BOs and preceding attachment contents. Discard attachments after a failure.
pub unsafe fn draw_ngg_indirect_world_mrt(
    device: &Device,
    context: &Context<'_>,
    draw: &NggWorldMrtDraw<'_, '_>,
    ordered_args: [u32; 4],
    raster: WorldMrtRaster,
) -> Result<Duration, String> {
    unsafe {
        draw_ordered_world(
            device,
            context,
            draw,
            ordered_args,
            raster,
            ShaderPair::Indirect,
        )
    }
}

/// # Safety
/// The caller must provide the matching authenticated programs and registers,
/// verified guest resource closure and the preceding attachment contents. For
/// an indirect program, prove the ordered arguments and its selected source records.
pub(crate) unsafe fn draw_ordered_world<const N: usize>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggWorldMrtDraw<'_, '_, N>,
    ordered_args: [u32; 4],
    raster: WorldMrtRaster,
    pair: ShaderPair,
) -> Result<Duration, String> {
    if draw.inputs.is_empty() {
        return Err("world MRT needs its checked shader inputs".into());
    }
    match pair {
        ShaderPair::StandaloneGsA57e => {
            check_a57e_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
            if draw.gs_user_data != draw.ps_user_data {
                return Err("world GS A57E requires matching GS and PS inputs".into());
            }
        }
        ShaderPair::StandaloneGs6dce => {
            if !(1..=crate::guest_world_mrt::GS6DCE_MAX_POINTS).contains(&draw.point_count)
                || draw.gs_user_data[10] != 0
                || ordered_args != [draw.point_count, 1, 0, 0]
                || draw.gs_user_data != draw.ps_user_data
            {
                return Err("world GS6DCE requires matching selector-zero point inputs".into());
            }
        }
        ShaderPair::StandaloneGs175d => {
            if !(1..=crate::guest_world_mrt::GS175D_MAX_POINTS).contains(&draw.point_count)
                || ordered_args != [draw.point_count, 1, 0, 0]
                || draw.gs_user_data[10] != 0 || draw.gs_user_data != draw.ps_user_data
            {
                return Err("world GS175D requires a captured selector-zero point count".into());
            }
        }
        ShaderPair::IndirectGs53efB402 => {
            if draw.point_count != 1 || ordered_args != [1, 1, 0, 0] ||
                draw.gs_user_data[10] & 0xf800_0000 != 0x1000_0000 ||
                draw.gs_user_data != draw.ps_user_data {
                return Err("GS53EF requires one ordered cull-backed point and matching user data".into());
            }
        }
        ShaderPair::AceIndexedGsA209 => {
            check_a209_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
            if draw.gs_user_data != draw.ps_user_data {
                return Err("world GS A209 requires matching GS and PS inputs".into());
            }
        }
        ShaderPair::Direct => {
            if draw.point_count != WORLD_MRT_POINTS || ordered_args != [WORLD_MRT_POINTS, 1, 0, 0] {
                return Err("world MRT requires its measured direct point count".into());
            }
        }
        ShaderPair::DirectDither => {
            if !(1..=MAX_DIRECT_POINTS).contains(&draw.point_count)
                || ordered_args != [draw.point_count, 1, 0, 0]
                || raster.stencil_reference != 0
                || raster.sample_masks != [u32::MAX; 2]
            {
                return Err(
                    "world dither draw requires bounded direct points and the measured depth state"
                        .into(),
                );
            }
        }
        ShaderPair::StandaloneDither => {
            check_f7ca_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
            if raster.sample_masks != [u32::MAX; 2] {
                return Err("F7CA world draw requires its checked sample masks".into());
            }
        }
        ShaderPair::StandaloneGs9302 => {
            check_gs9302_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::StandaloneGs7f03 => {
            check_gs7f03_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::StandaloneGs8661 => {
            check_gs8661_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::AceIndexedGs74df | ShaderPair::AceIndexedGs74dfFold3 => {
            check_gs74df_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::AceCompactGs5aaf | ShaderPair::AceCompactGs9546 => {
            check_gs5aaf_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::AceIndexedGs93f3 => {
            check_gs93f3_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        ShaderPair::DirectLegacyPalette | ShaderPair::DirectPalette => {
            if !(1..=MAX_DIRECT_POINTS).contains(&draw.point_count)
                || ordered_args != [draw.point_count, 1, 0, 0]
                || draw.gs_user_data[10] != 0
                || raster.stencil_reference != 0x40
                || raster.sample_masks != [u32::MAX; 2]
            {
                return Err(
                    "world palette draw differs from its checked direct raster state".into(),
                );
            }
        }
        ShaderPair::DirectGs16d7Ps5c68 => check_gs16d7_arguments(
            draw.point_count,
            ordered_args,
            &draw.gs_user_data,
            &draw.ps_user_data,
        )?,
        ShaderPair::IndirectGs3e75Ps5c68 => check_gs3e75_arguments(
            draw.point_count,
            ordered_args,
            &draw.gs_user_data,
            &draw.ps_user_data,
        )?,
        ShaderPair::IndirectDd03C94d | ShaderPair::Indirect907eC94d => {
            check_c94d_arguments(pair, draw.point_count, draw.gs_user_data[10], ordered_args)?;
        }
        _ => check_indirect_arguments(draw.point_count, draw.gs_user_data[10], ordered_args)?,
    }
    submit_world(device, context, draw, pair, raster)
}

pub(crate) fn check_gs5aaf_arguments(
    count: u32,
    selector: u32,
    arguments: [u32; 4],
) -> Result<(), String> {
    if !(1..=32).contains(&count)
        || selector & 0xf800_0000 != 0x1800_0000
        || arguments != [count, 1, 0, 0]
    {
        return Err("GS5AAF requires one bounded ordered compact span".into());
    }
    Ok(())
}

pub(crate) fn check_gs16d7_arguments(
    count: u32,
    args: [u32; 4],
    gs_data: &[u32],
    ps_data: &[u32],
) -> Result<(), String> {
    if !matches!(count, 1 | 2)
        || args != [count, 1, 0, 0]
        || gs_data.get(10) != Some(&0)
        || gs_data != ps_data
    {
        return Err("GS16D7/PS5C68 requires checked direct points and matching shader user data".into());
    }
    Ok(())
}

pub(crate) fn check_gs3e75_arguments(
    count: u32,
    args: [u32; 4],
    gs_data: &[u32],
    ps_data: &[u32],
) -> Result<(), String> {
    if count != 1
        || args != [1, 1, 0, 0]
        || gs_data.len() != 12
        || gs_data[10] & 0xf800_0000 != 0x1000_0000
        || gs_data != ps_data
    {
        return Err("GS3E75/PS5C68 requires one ordered cull point and matching shader user data".into());
    }
    Ok(())
}

fn check_indirect_arguments(count: u32, list_selector: u32, args: [u32; 4]) -> Result<(), String> {
    if !(1..=MAX_INDIRECT_POINTS).contains(&count) || args != [count, 1, 0, 0] {
        return Err("indirect world MRT requires bounded ordered draw arguments".into());
    }
    if list_selector & 0xf800_0000 != 0x1000_0000 {
        return Err("indirect world MRT requires the audited list selection mode".into());
    }
    Ok(())
}

fn check_c94d_arguments(
    pair: ShaderPair,
    count: u32,
    selector: u32,
    args: [u32; 4],
) -> Result<(), String> {
    let count_matches = match pair {
        // The sealed plan has already checked the actual fold tag and its backing.
        ShaderPair::IndirectDd03C94d | ShaderPair::Indirect907eC94d => {
            (1..=ACE_GROUPED_MAX_POINTS).contains(&count)
        }
        _ => false,
    };
    if !count_matches || args != [count, 1, 0, 0] || selector & 0xf800_0000 != 0x3800_0000 {
        return Err("C94D world draw requires bounded ordered grouped point arguments".into());
    }
    Ok(())
}

fn submit_world<const N: usize>(
    device: &Device,
    context: &Context<'_>,
    draw: &NggWorldMrtDraw<'_, '_, N>,
    pair: ShaderPair,
    raster: WorldMrtRaster,
) -> Result<Duration, String> {
    if context.query_reset_flags()? != 0 {
        return Err("preexisting world MRT graphics context reset".into());
    }
    let gs = ngg::shader_base(draw.geometry)?;
    let ps = ngg::shader_base(draw.pixel)?;
    let colors = draw.colors.planes.each_ref().map(|bo| (bo.va, bo.size));
    let depth = draw.depth_stencil.buffers();
    let mut writable = vec![(gs, draw.geometry.size), (ps, draw.pixel.size)];
    writable.extend(colors);
    writable.extend(depth.map(|bo| (bo.va, bo.size)));
    ngg_mrt::validate_disjoint(&writable, draw.inputs.iter().map(|bo| (bo.va, bo.size)))?;

    let mut stream = encode_world(
        gs,
        ps,
        &draw.gs_user_data,
        &draw.ps_user_data,
        colors,
        pair,
        raster,
    )?;
    draw.depth_stencil.bind(&mut stream, true);
    finish_draw(&mut stream, draw.point_count, pair);
    let mut buffers = vec![draw.geometry, draw.pixel];
    buffers.extend(&draw.colors.planes);
    buffers.extend(depth);
    buffers.extend_from_slice(draw.inputs);
    // Add the DB metadata event before the shared CB event, L2 writeback and fence.
    ngg::submit_color(device, context, stream, &buffers)
}

fn encode_world<const N: usize>(
    gs: u64,
    ps: u64,
    gs_data: &[u32; 12],
    ps_data: &[u32; 12],
    colors: [(u64, u64); N],
    pair: ShaderPair,
    raster: WorldMrtRaster,
) -> Result<Stream, String> {
    raster.validate_for_pair(pair)?;
    if N != pair.color_targets() {
        return Err("world MRT attachments differ from the checked shader exports".into());
    }
    let mut stream = Stream::default();
    triangle_state::preamble(&mut stream, gs);
    ngg::acquire_memory(&mut stream);
    stream.set_sh(0x0c8, &[(gs >> 8) as u32, (gs >> 40) as u32]);
    let [gs_vgprs, ps_vgprs] = pair.vgprs();
    let ps_vgpr_granule = if pair.pixel_wave32() { 8 } else { 4 };
    let gs_rsrc2 = match pair {
        ShaderPair::DirectDither => 0x0009_0014,
        ShaderPair::IndirectTerrainOverlay
        | ShaderPair::IndirectBb19Fe36
        | ShaderPair::IndirectC939
        | ShaderPair::IndirectE959
        | ShaderPair::AceCompactGs5aaf
        | ShaderPair::IndirectDd03C94d
        | ShaderPair::Indirect907eC94d
        | ShaderPair::IndirectLayered5A3d
        | ShaderPair::Indirect7AaeA93a => 0x0009_0016,
        _ => GS_RSRC2,
    };
    let (gs_sgprs, ps_sgprs, ps_rsrc2) = if pair.is_c94d() || matches!(pair, ShaderPair::AceCompactGs5aaf) {
        (11, 10, 0x14)
    } else if matches!(pair, ShaderPair::AceCompactGs9546) {
        (12, 10, 0x14)
    } else if matches!(pair, ShaderPair::IndirectE959) {
        (11, 12, 0x18)
    } else {
        (12, 12, 0x18)
    };
    stream.set_sh(0x08a, &[0x022c_0000 | (gs_vgprs.div_ceil(4) - 1), gs_rsrc2]);
    stream.set_sh_indexed(0x087, 3, 0x003f_ffff);
    stream.set_sh_indexed(0x081, 3, 0x0000_ffff);
    stream.set_sh(0x08c, &gs_data[..gs_sgprs]);
    stream.set_sh(
        0x008,
        &[
            (ps >> 8) as u32,
            (ps >> 40) as u32,
            0x022c_0000 | (ps_vgprs.div_ceil(ps_vgpr_granule) - 1),
            ps_rsrc2,
        ],
    );
    stream.set_sh(0x00c, &ps_data[..ps_sgprs]);
    emit_stages(&mut stream, pair);
    emit_raster(&mut stream, raster, pair);
    for (slot, (&format, (address, size))) in color_formats(N)?.iter().zip(colors).enumerate() {
        layout(format)?.bind_at(&mut stream, slot as u32, address, size)?;
    }
    for slot in N..8 {
        stream.set_context(CB_INFO + CB_STRIDE * slot as u32, &[0]);
    }
    Ok(stream)
}

fn emit_stages(stream: &mut Stream, pair: ShaderPair) {
    let five_inputs: &[u32] = &[0, 1, 2, 3, 0x0308_0004];
    let (inputs, vs_out, ps_input_enable): (&[u32], u32, u32) = match pair {
        ShaderPair::DirectDither => (&[0, 1, 2, 3, 4, 5, 6], 0xc, 0x2302),
        ShaderPair::StandaloneDither
        | ShaderPair::StandaloneGs9302
        | ShaderPair::StandaloneGs175d
        | ShaderPair::AceIndexedGsA209
        | ShaderPair::IndirectGs53efB402 => {
            (&[0, 1, 2, 3, 4, 0x0308_0005, 0x406], 0xc, 0x2b02)
        }
        ShaderPair::StandaloneGs7f03 | ShaderPair::StandaloneGs8661 => {
            (&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0x40c], 0x18, 0x2b02)
        }
        ShaderPair::StandaloneGsA57e | ShaderPair::StandaloneGs6dce => {
            (&[0, 1, 2, 3, 4, 5, 0x0308_0006, 0x407], 0xe, 0x2b02)
        }
        ShaderPair::IndirectLayered5A3d => (
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0x40c],
            0x18,
            0xb02,
        ),
        ShaderPair::IndirectBb19Fe36 => (&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0x12, 0xb02),
        ShaderPair::IndirectEaf9C222 => (&[0, 1, 2, 3, 4, 5], 0xa, 0xb02),
        ShaderPair::IndirectE959 => (&[0, 1, 2], 4, 0x302),
        ShaderPair::IndirectE075 => (&[1, 2, 3, 4, 5, 0x0308_0006], 0xc, 0xb02),
        ShaderPair::IndirectC939 => (&[0, 2, 3, 4, 5, 6, 0x406], 0xc, 0x302),
        ShaderPair::IndirectDd03C94d | ShaderPair::Indirect907eC94d => {
            (&[0, 1, 2, 3, 4, 5, 6, 0x407, 0x408, 0x409], 0x12, 0x2302)
        }
        ShaderPair::IndirectDecal => (&[1, 2, 3, 4, 5, 0x0308_0006, 0x407], 0xe, 0xb02),
        ShaderPair::IndirectDecalWave32 => (&[1, 2, 3, 4, 5, 6, 0x0308_0007, 0x408], 0x10, 0xb02),
        ShaderPair::IndirectDither
        | ShaderPair::AceCompactGs5aaf
        | ShaderPair::AceIndexedGs93f3
        | ShaderPair::AceIndexedGs74df
        | ShaderPair::AceIndexedGs74dfFold3 => {
            (&[0, 1, 2, 3, 0x0308_0004, 0x405], 0xa, 0x2b02)
        }
        ShaderPair::AceCompactGs9546 => (&[0, 1, 2, 0x0308_0003, 0x404], 8, 0x2b02),
        ShaderPair::IndirectFrontFace => (five_inputs, 8, 0x1b02),
        ShaderPair::IndirectLayered => (&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0x14, 0xb02),
        ShaderPair::Indirect7AaeA93a => {
            (&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 0x16, 0x302)
        }
        ShaderPair::IndirectTerrainOverlay => (&[0, 1, 2, 3, 4, 5, 6, 7], 0xe, 0xb02),
        ShaderPair::DirectLegacyPalette
        | ShaderPair::DirectGs16d7Ps5c68
        | ShaderPair::IndirectGs3e75Ps5c68
        | ShaderPair::IndirectSixInterpolants
        | ShaderPair::IndirectFfd6 => (&[0, 1, 2, 3, 4, 0x0308_0005], 0xa, 0xb02),
        _ => (five_inputs, 8, 0xb02),
    };
    stream.set_context(0x028644, inputs);
    stream.set_context(0x0286c4, &[vs_out]); // SPI_VS_OUT_CONFIG
    stream.set_context(0x0286cc, &[ps_input_enable, ps_input_enable]); // SPI_PS_INPUT_ENA and ADDR
    stream.set_context(
        0x0286d8,
        &[inputs.len() as u32 | (u32::from(pair.pixel_wave32()) << 15)],
    );
    let barycentric = if pair.is_c94d() {
        0x0101_0000
    } else {
        0x0100_0000
    };
    stream.set_context(0x0286e0, &[barycentric]); // SPI_BARYC_CNTL
    let color_exports = match pair.color_targets() {
        3 => 0x444,
        6 => 0x444444,
        _ => 0x44444,
    };
    let depth_export = u32::from(pair.is_c94d());
    let (position_exports, vertex_outputs) = match pair {
        ShaderPair::IndirectEaf9C222 | ShaderPair::IndirectE959 => (0x44, 0x0040_000f),
        _ => (4, 0),
    };
    stream.set_context(
        0x028708,
        &[1, position_exports, depth_export, color_exports],
    ); // Index, position, Z and color exports
    stream.set_context(0x0287fc, &[128]); // GE_MAX_OUTPUT_PER_SUBGROUP
    stream.set_context(0x02881c, &[vertex_outputs]); // PA_CL_VS_OUT_CNTL
    stream.set_context(0x028a44, &[0x0040_0801]); // VGT_GS_ONCHIP_CNTL
    stream.set_context(0x028a6c, &[2]); // VGT_GS_OUT_PRIM_TYPE
    stream.set_context(0x028a98, &[0]); // VGT_DRAW_PAYLOAD_CNTL
    stream.set_context(0x028aac, &[4]); // VGT_ESGS_RING_ITEMSIZE
    stream.set_context(0x028b38, &[128]); // VGT_GS_MAX_VERT_OUT
    stream.set_context(0x028b4c, &[128]); // GE_NGG_SUBGRP_CNTL
    stream.set_context(0x028b54, &[0x0008_2030]); // VGT_SHADER_STAGES_EN
    stream.set_context(0x028b90, &[0]); // VGT_GS_INSTANCE_CNT
    stream.set_uconfig(0x030928, &[0, 0]); // Base index and restart disabled
    stream.set_uconfig(0x03096c, &[0x201]); // GE_CNTL
    stream.set_uconfig(0x030980, &[0x7fe]); // GE_PC_ALLOC
    stream.set_uconfig(0x030988, &[0]); // GE_USER_VGPR_EN
}

fn emit_raster(stream: &mut Stream, raster: WorldMrtRaster, pair: ShaderPair) {
    let color_mask = pair.color_mask();
    let dither = matches!(pair, ShaderPair::DirectDither);
    let gs74df = matches!(pair, ShaderPair::AceIndexedGs74df);
    stream.set_context(0x028030, &[0, EXTENT_PACKED]); // Screen scissor
    stream.set_context(0x028204, &[0x8000_0000, 0x3fff_3fff, 0xffff]); // Window scissor and clip rule
    stream.set_context(0x028234, &[0x002c_0050, color_mask, color_mask]);
    stream.set_context(0x028240, &[0x8000_0000, 0x3fff_3fff]); // Generic scissor uses the full viewport
    stream.set_context(0x028250, &[0x8000_0000, EXTENT_PACKED]); // Viewport 0 scissor
    stream.set_context(0x0282d0, &[0, 0x3f80_0000]); // Viewport 0 depth range
    let reference = u32::from(raster.stencil_reference);
    stream.set_context(
        0x02842c,
        &[
            0x0003_0030,
            if gs74df { 0x017f_8000 } else { 0x01ff_ff00 | reference },
            0x0100_0000 | reference,
        ],
    );
    stream.set_context(
        0x02843c,
        &[
            0x44a0_0000,
            0x44a0_0000,
            0xc434_0000,
            0x4434_0000,
            0x3f80_0000,
            0,
        ],
    );
    // The private representations are uncompressed. RG16_FLOAT needs no SX downconvert.
    let sx = if pair.is_c94d() {
        [0x55, 0x66, 0]
    } else {
        [0x5555, 0x6666, 0]
    };
    stream.set_context(0x028754, &sx);
    stream.set_context(0x028780, &[0x2001_0001; 8]); // Blend disabled
    let db_shader = match pair {
        ShaderPair::DirectDither => 0x50,
        ShaderPair::IndirectDd03C94d | ShaderPair::Indirect907eC94d => 0x2061,
        ShaderPair::IndirectDither
        | ShaderPair::StandaloneDither
        | ShaderPair::StandaloneGs9302
        | ShaderPair::StandaloneGs7f03
        | ShaderPair::StandaloneGs8661
        | ShaderPair::AceCompactGs5aaf
        | ShaderPair::AceCompactGs9546
        | ShaderPair::AceIndexedGs93f3
        | ShaderPair::AceIndexedGs74df
        | ShaderPair::AceIndexedGs74dfFold3
        | ShaderPair::StandaloneGs6dce
        | ShaderPair::StandaloneGs175d
        | ShaderPair::AceIndexedGsA209
        | ShaderPair::IndirectGs53efB402
        | ShaderPair::StandaloneGsA57e => 0x70,
        _ => 0x10,
    };
    let depth_control = if gs74df { 0x0020_0267 } else { 0x0070_0767 };
    stream.set_context(0x028800, &[depth_control, 0, 0x00cc_0010, db_shader]);
    let cull = if pair.is_c94d()
        || matches!(
            pair,
            ShaderPair::DirectDither | ShaderPair::IndirectFrontFace
        ) {
        0x0100_0248
    } else {
        0x0100_024a
    };
    stream.set_context(0x028810, &[0x0008_0000, cull]);
    stream.set_context(0x028818, &[0x43f]); // PA_CL_VTE_CNTL
    stream.set_context(0x028a48, &[0x22, 0x7602_01bc]); // Single sample NGG raster state
    stream.set_context(0x028b78, &[0x1e9]); // D32 polygon-offset format, offset disabled
    stream.set_context(0x028be0, &[0]); // PA_SC_AA_CONFIG
    stream.set_context(
        0x028be8,
        &[0x4231_f49e, 0x3f80_0000, 0x41c4_cccb, 0x3f80_0000],
    );
    stream.set_context(0x028c38, &raster.sample_masks); // PA_SC_AA_MASK
    stream.set_context(0x028c40, &[0]); // PA_SC_SHADER_CONTROL
    stream.set_context(0x028c4c, &[if dither { 0x6001 } else { 0x6000 }]);
}

fn finish_draw(stream: &mut Stream, points: u32, pair: ShaderPair) {
    if pair.is_c94d() {
        // The private depth and stencil binding also writes DB_RENDER_OVERRIDE.
        stream.set_context(0x02800c, &[0x40]);
    }
    stream.draw_points(points);
    stream.dw.extend([0xc000_4600, 0x2c]); // FLUSH_AND_INV_DB_META
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gs16d7_ps5c68_packets_match_the_captured_direct_raster() {
        let pair = ShaderPair::DirectGs16d7Ps5c68;
        let raster = WorldMrtRaster {
            stencil_reference: 0x40,
            sample_masks: [u32::MAX; 2],
        };
        let user_data = [
            0x0141_6cd0, 0x10, 0x05f2_7010, 0x10, 0x4b5d_fe88, 0x10,
            0x4b5d_fa28, 0x10, 0x4542_ce04, 0x000c_a080, 0, 0x02f1_67f0,
        ];
        let encode = |raster| {
            encode_world(0x1000, 0x2000, &user_data, &user_data, fixture_colors::<5>(), pair, raster)
        };
        let stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000f, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000a, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005],
            &[0xc001_6900, 0x1b1, 0xa],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 6],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x0004_4444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        for count in [1, 2] {
            assert!(check_gs16d7_arguments(count, [count, 1, 0, 0], &user_data, &user_data).is_ok());
            let mut stream = encode(raster).unwrap();
            finish_draw(&mut stream, count, pair);
            assert!(stream.dw.ends_with(&[0xc001_2d00, count, 2, 0xc000_4600, 0x2c]));
        }

        assert!(check_gs16d7_arguments(0, [0, 1, 0, 0], &user_data, &user_data).is_err());
        assert!(check_gs16d7_arguments(3, [3, 1, 0, 0], &user_data, &user_data).is_err());
        assert!(check_gs16d7_arguments(1, [2, 1, 0, 0], &user_data, &user_data).is_err());
        assert!(check_gs16d7_arguments(1, [1, 2, 0, 0], &user_data, &user_data).is_err());
        let mut indirect_data = user_data;
        indirect_data[10] = 0x1000_0000;
        assert!(check_gs16d7_arguments(1, [1, 1, 0, 0], &indirect_data, &indirect_data).is_err());
        let mut different_material = user_data;
        different_material[11] += 4;
        assert!(check_gs16d7_arguments(1, [1, 1, 0, 0], &user_data, &different_material).is_err());
        assert!(encode(WorldMrtRaster { stencil_reference: 0, ..raster }).is_err());
        assert!(encode(WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster }).is_err());
    }

    #[test]
    fn gs3e75_ps5c68_packets_match_the_ordered_five_target_raster() {
        let pair = ShaderPair::IndirectGs3e75Ps5c68;
        let raster = WorldMrtRaster {
            stencil_reference: 0x40,
            sample_masks: [u32::MAX; 2],
        };
        let mut user = [0; 12];
        for selector in [0x1000_0017, 0x1000_0417] {
            user[10] = selector;
            assert!(check_gs3e75_arguments(1, [1, 1, 0, 0], &user, &user).is_ok());
        }
        let encode = |raster| {
            encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<5>(), pair, raster)
        };
        let mut stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0009, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000a, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005],
            &[0xc001_6900, 0x1b1, 0xa],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 6],
            &[0xc001_6900, 0x1b8, 0x0100_0000],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x0004_4444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 1, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 1, 2, 0xc000_4600, 0x2c]));
        assert!(encode(WorldMrtRaster { stencil_reference: 0, ..raster }).is_err());
        assert!(encode(WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster }).is_err());
        assert!(encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<6>(), pair, raster).is_err());
        for args in [[0, 1, 0, 0], [2, 1, 0, 0], [1, 2, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]] {
            assert!(check_gs3e75_arguments(args[0], args, &user, &user).is_err());
        }
        for selector in [0, 0x3800_0000] {
            let mut wrong_mode = user;
            wrong_mode[10] = selector;
            assert!(check_gs3e75_arguments(1, [1, 1, 0, 0], &wrong_mode, &wrong_mode).is_err());
        }
        let mut different_material = user;
        different_material[11] = 1;
        assert!(check_gs3e75_arguments(1, [1, 1, 0, 0], &user, &different_material).is_err());
    }

    #[test]
    fn gs5aaf_ps0d45_packets_preserve_compact_raster_state() {
        let pair = ShaderPair::AceCompactGs5aaf;
        let raster = WorldMrtRaster {
            stencil_reference: 2,
            sample_masks: [u32::MAX; 2],
        };
        let gs = [1; 12];
        let ps = [2; 12];
        let mut stream =
            encode_world(0x1000, 0x2000, &gs, &ps, fixture_colors::<5>(), pair, raster)
                .unwrap();
        let gs_user = [&[0xc00b_7600, 0x8c], &gs[..11]].concat();
        let ps_user = [&[0xc00a_7600, 0x0c], &ps[..10]].concat();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000c, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0006, 0x14],
            &gs_user,
            &ps_user,
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 0x0308_0004, 0x405],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x44444],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff02, 0x0100_0002],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc001_6900, 0x2f8, 0],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|actual| actual == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 8, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 8, 2, 0xc000_4600, 0x2c]));
        for count in [8, 12, 18, 32] {
            assert!(check_gs5aaf_arguments(count, 0x18ab_fd84, [count, 1, 0, 0]).is_ok());
        }
        assert!(check_gs5aaf_arguments(0, 0x18ab_fd84, [0, 1, 0, 0]).is_err());
        assert!(check_gs5aaf_arguments(33, 0x18ab_fd84, [33, 1, 0, 0]).is_err());
        assert!(check_gs5aaf_arguments(8, 0x38ab_fd84, [8, 1, 0, 0]).is_err());
        assert!(WorldMrtRaster { stencil_reference: 0, ..raster }.validate_for_pair(pair).is_err());
        assert!(WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster }.validate_for_pair(pair).is_err());
    }

    #[test]
    fn e959_packets_preserve_clip_exports_and_five_target_raster() {
        let pair = ShaderPair::IndirectE959;
        let raster = WorldMrtRaster {
            stencil_reference: 4,
            sample_masks: [u32::MAX; 2],
        };
        let gs = [
            0x0141_6cd0, 0x10, 0x0e6d_d410, 0x10, 0x4c36_90b0, 0x10, 0x4c36_90a8, 0x10,
            0x468d_0bb6, 0x0009_2080, 0x1000_7817, 0x02f2_a820,
        ];
        let mut ps = gs;
        ps[11] = 0x02f2_a850;
        let mut stream =
            encode_world(0x1000, 0x2000, &gs, &ps, fixture_colors::<5>(), pair, raster)
                .unwrap();
        let gs_user = [&[0xc00b_7600, 0x8c], &gs[..11]].concat();
        let ps_user = [&[0xc00c_7600, 0x0c], &ps[..]].concat();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0005, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000a, 0x18],
            &gs_user,
            &ps_user,
            &[0xc003_6900, 0x191, 0, 1, 2],
            &[0xc001_6900, 0x1b1, 4],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc001_6900, 0x1b6, 3],
            &[0xc004_6900, 0x1c2, 1, 0x44, 0, 0x44444],
            &[0xc001_6900, 0x207, 0x0040_000f],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff04, 0x0100_0004],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 2, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 2, 2, 0xc000_4600, 0x2c]));
        assert!(WorldMrtRaster { stencil_reference: 0, ..raster }.validate_for_pair(pair).is_err());
        assert!(WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster }.validate_for_pair(pair).is_err());
        assert!(encode_world(0x1000, 0x2000, &gs, &ps, fixture_colors::<6>(), pair, raster).is_err());
    }

    #[test]
    fn eaf9_c222_packets_preserve_clip_exports_and_five_target_raster() {
        let pair = ShaderPair::IndirectEaf9C222;
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let user = [
            0x0141_6cd0, 0x10, 0x0aad_4a90, 0x10, 0x4c36_9310, 0x10, 0x4c36_9308, 0x10,
            0x5ea0_f3f4, 0x016c_1080, 0x1000_2817, 0x030e_fe10,
        ];
        let mut stream =
            encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<5>(), pair, raster)
                .unwrap();
        let gs_user = [&[0xc00c_7600, 0x8c], &user[..]].concat();
        let ps_user = [&[0xc00c_7600, 0x0c], &user[..]].concat();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0008, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000b, 0x18],
            &gs_user,
            &ps_user,
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 4, 5],
            &[0xc001_6900, 0x1b1, 0xa],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 6],
            &[0xc001_6900, 0x1b8, 0x0100_0000],
            &[0xc004_6900, 0x1c2, 1, 0x44, 0, 0x0004_4444],
            &[0xc001_6900, 0x207, 0x0040_000f],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff00, 0x0100_0000],
            &[0xc003_6900, 0x8d, 0x002c_0050, COLOR_MASK, COLOR_MASK],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
            &[0xc00b_6900, 0x354, 0x2004_0000, 0, 0, 0, 0x40714],
            &[0xc001_6900, 0x367, 0],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        finish_draw(&mut stream, 6, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 6, 2, 0xc000_4600, 0x2c]));

        assert!(
            WorldMrtRaster {
                stencil_reference: 0x40,
                ..raster
            }
            .validate_for_pair(pair)
            .is_err()
        );
        assert!(
            WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            }
            .validate_for_pair(pair)
            .is_err()
        );
        assert!(
            encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<6>(), pair, raster)
                .is_err()
        );
    }

    #[test]
    fn gs53ef_packets_preserve_captured_sample_mask_and_stage_interface() {
        let pair = ShaderPair::IndirectGs53efB402;
        let raster = WorldMrtRaster {
            stencil_reference: 0x13,
            sample_masks: [0x0000_ffff, 0],
        };
        let mut user = [0; 12];
        user[10] = 0x1000_0417;
        let mut stream = encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<5>(), pair, raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0014, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000c, 0x18],
            &[0xc007_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005, 0x406],
            &[0xc001_6900, 0x1b1, 0xc],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 7],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff13, 0x0100_0013],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc002_6900, 0x30e, 0x0000_ffff, 0],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 1, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 1, 2, 0xc000_4600, 0x2c]));
        assert!(WorldMrtRaster { sample_masks: [u32::MAX; 2], ..raster }.validate_for_pair(pair).is_ok());
        assert!(WorldMrtRaster { sample_masks: [0, 0x0000_ffff], ..raster }.validate_for_pair(pair).is_ok());
        assert!(WorldMrtRaster { sample_masks: [0, 0xffff_0000], ..raster }.validate_for_pair(pair).is_ok());
        assert!(WorldMrtRaster { sample_masks: [0xffff_0000, 0], ..raster }.validate_for_pair(pair).is_ok());
        assert!(WorldMrtRaster { sample_masks: [0, u32::MAX], ..raster }.validate_for_pair(pair).is_err());
        assert!(WorldMrtRaster { stencil_reference: 0, ..raster }.validate_for_pair(pair).is_err());
    }

    #[test]
    fn gs9302_two_points_require_a_direct_selector_and_matching_arguments() {
        assert!(check_gs9302_arguments(1, 0x3800_0120, [1, 1, 0, 0]).is_ok());
        assert!(check_gs9302_arguments(2, 0, [2, 1, 0, 0]).is_ok());
        assert!(check_gs9302_arguments(2, 0x3800_0120, [2, 1, 0, 0]).is_err());
        assert!(check_gs9302_arguments(2, 0, [2, 1, 1, 0]).is_err());
        assert!(check_gs9302_arguments(2, 0, [1, 1, 0, 0]).is_err());
        assert!(check_gs9302_arguments(3, 0, [3, 1, 0, 0]).is_err());
    }

    fn fixture_colors<const N: usize>() -> [(u64, u64); N] {
        std::array::from_fn(|i| {
            (
                0x20_0000_0000 + i as u64 * 0x0100_0000,
                WORLD_MRT_COLOR_BYTES as u64,
            )
        })
    }

    #[test]
    fn world_packets_preserve_actual_exports_tests_and_dense_attachment_formats() {
        let colors = fixture_colors::<5>();
        let raster = WorldMrtRaster {
            stencil_reference: 64,
            sample_masks: [u32::MAX; 2],
        };
        let mut stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            colors,
            ShaderPair::Direct,
            raster,
        )
        .unwrap();
        finish_draw(&mut stream, WORLD_MRT_POINTS, ShaderPair::Direct);
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x8a, 0x022c_0011, 0x0009_0018],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x18],
            &[0xc005_6900, 0x191, 0, 1, 2, 3, 0x0308_0004],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x44444],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040],
            &[0xc003_6900, 0x8d, 0x002c_0050, COLOR_MASK, COLOR_MASK],
            &[0xc002_6900, 0x90, 0x8000_0000, 0x3fff_3fff],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc00b_6900, 0x318, 0x2000_0000, 0, 0, 0, 0x28628],
            &[0xc00b_6900, 0x327, 0x2001_0000, 0, 0, 0, 0x28028],
            &[0xc00b_6900, 0x336, 0x2002_0000, 0, 0, 0, 0x28028],
            &[0xc00b_6900, 0x345, 0x2003_0000, 0, 0, 0, 0x28028],
            &[0xc00b_6900, 0x354, 0x2004_0000, 0, 0, 0, 0x40714],
            &[0xc001_6900, 0x367, 0], // Disable CB5.
        ];
        for &packet in packets {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(
            stream
                .dw
                .ends_with(&[0xc001_2d00, 14, 2, 0xc000_4600, 0x2c])
        );
        let mut short = colors;
        short[4].1 -= 1;
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                short,
                ShaderPair::Direct,
                raster,
            )
            .is_err()
        );
    }

    #[test]
    fn gs7f03_packets_match_the_captured_five_target_raster() {
        let pair = ShaderPair::StandaloneGs7f03;
        let raster = WorldMrtRaster {
            stencil_reference: 0x40,
            sample_masks: [u32::MAX; 2],
        };
        let selector = 0x39b6_94a4;
        let mut gs_data = [1; 12];
        gs_data[10] = selector;
        let ps_data = gs_data;
        let encode = |raster| {
            encode_world(
                0x1000,
                0x2000,
                &gs_data,
                &ps_data,
                fixture_colors::<5>(),
                pair,
                raster,
            )
        };

        assert!(check_gs7f03_arguments(1, 0x396f_2a3b, [1, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(2, selector, [2, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(3, 0x39b7_21e8, [3, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(0, selector, [0, 1, 0, 0]).is_err());
        assert!(check_gs7f03_arguments(1, selector, [2, 1, 0, 0]).is_err());
        assert!(check_gs7f03_arguments(4, 0x39b6_7fe2, [4, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(5, selector, [5, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(6, 0x39b4_439c, [6, 1, 0, 0]).is_ok());
        assert!(check_gs7f03_arguments(7, selector, [7, 1, 0, 0]).is_err());
        assert!(check_gs7f03_arguments(2, 0x1000_0001, [2, 1, 0, 0]).is_err());
        assert!(check_gs7f03_arguments(2, selector, [2, 1, 1, 0]).is_err());

        let mut stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_001c, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0011, 0x18],
            &[0xc00c_7600, 0x8c, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, selector, 1],
            &[0xc00c_7600, 0x0c, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, selector, 1],
            &[
                0xc00d_6900,
                0x191,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                0x40c,
            ],
            &[0xc001_6900, 0x1b1, 0x18],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 13],
            &[0xc001_6900, 0x1b8, 0x0100_0000],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x44444],
            &[0xc003_6900, 0x8d, 0x002c_0050, COLOR_MASK, COLOR_MASK],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff40, 0x0100_0040],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
            &[0xc001_6900, 0x313, 0x6000],
            &[0xc001_6900, 0x367, 0], // Disable CB5.
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        finish_draw(&mut stream, 4, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 4, 2, 0xc000_4600, 0x2c]));
        assert!(
            encode(WorldMrtRaster {
                stencil_reference: 0,
                ..raster
            })
            .is_err()
        );
        assert!(
            encode(WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            })
            .is_err()
        );
    }

    #[test]
    fn dither_world_packets_preserve_interpolants_and_kill_state() {
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::DirectDither,
            raster,
        )
        .unwrap();
        for packet in [
            &([0xc002_7600, 0x8a, 0x022c_0009, 0x0009_0014])[..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0007, 0x18],
            &[0xc007_6900, 0x191, 0, 1, 2, 3, 4, 5, 6],
            &[0xc002_6900, 0x1b3, 0x2302, 0x2302],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x50],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_0248],
            &[0xc001_6900, 0x313, 0x6001],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn c94d_programs_bind_three_planes_and_the_captured_shader_state() {
        let raster = WorldMrtRaster {
            stencil_reference: 3,
            sample_masks: [u32::MAX; 2],
        };
        let gs_data = std::array::from_fn(|i| 0x100 + i as u32);
        let ps_data = std::array::from_fn(|i| 0x200 + i as u32);
        assert_eq!(
            color_formats(3).unwrap(),
            &[
                ColorTargetFormat::Rgba8Srgb,
                ColorTargetFormat::Rgba8Unorm,
                ColorTargetFormat::Rg16Float,
            ]
        );
        assert_eq!(color_formats(5).unwrap(), &FORMATS[..5]);
        assert_eq!(color_formats(6).unwrap(), &FORMATS);
        assert!(color_formats(4).is_err());

        for (pair, gs_rsrc1, count, selector) in [
            (ShaderPair::IndirectDd03C94d, 0x022c_001a, 38, 0x38ab_a866),
            (ShaderPair::IndirectDd03C94d, 0x022c_001a, 161, 0x38ab_638e),
            (ShaderPair::IndirectDd03C94d, 0x022c_001a, 191, 0x38ab_34fc),
            (
                ShaderPair::IndirectDd03C94d,
                0x022c_001a,
                ACE_GROUPED_MAX_POINTS,
                0x38ab_34fc,
            ),
            (ShaderPair::Indirect907eC94d, 0x022c_0013, 1, 0x38ab_a866),
            (ShaderPair::Indirect907eC94d, 0x022c_0013, 243, 0x38ab_8a6c),
            (
                ShaderPair::Indirect907eC94d,
                0x022c_0013,
                ACE_GROUPED_MAX_POINTS,
                0x38ab_8a6c,
            ),
        ] {
            check_c94d_arguments(pair, count, selector, [count, 1, 0, 0]).unwrap();
            let overflow = ACE_GROUPED_MAX_POINTS + 1;
            assert!(check_c94d_arguments(pair, overflow, selector, [overflow, 1, 0, 0]).is_err());
            assert!(check_c94d_arguments(pair, count, 0x1000_0017, [count, 1, 0, 0]).is_err());
            assert!(check_c94d_arguments(pair, count, selector, [count, 1, 1, 0]).is_err());
            assert!(check_c94d_arguments(pair, count, selector, [count - 1, 1, 0, 0]).is_err());

            let encode = |raster| {
                encode_world(
                    0x1000,
                    0x2000,
                    &gs_data,
                    &ps_data,
                    fixture_colors::<3>(),
                    pair,
                    raster,
                )
            };
            let mut stream = encode(raster).unwrap();
            let gs = [&[0xc00b_7600, 0x8c], &gs_data[..11]].concat();
            let ps = [&[0xc00a_7600, 0x0c], &ps_data[..10]].concat();
            for packet in [
                &[0xc002_7600, 0x8a, gs_rsrc1, 0x0009_0016][..],
                &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x14],
                &gs,
                &ps,
                &[0xc00a_6900, 0x191, 0, 1, 2, 3, 4, 5, 6, 0x407, 0x408, 0x409],
                &[0xc001_6900, 0x1b1, 0x12],
                &[0xc002_6900, 0x1b3, 0x2302, 0x2302],
                &[0xc001_6900, 0x1b6, 10],
                &[0xc001_6900, 0x1b8, 0x0101_0000],
                &[0xc004_6900, 0x1c2, 1, 4, 1, 0x444],
                &[0xc003_6900, 0x8d, 0x002c_0050, 0x3ff, 0x3ff],
                &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff03, 0x0100_0003],
                &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x2061],
                &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_0248],
                &[0xc001_6900, 0x313, 0x6000],
                &[0xc003_6900, 0x1d5, 0x55, 0x66, 0],
                &[0xc00b_6900, 0x318, 0x2000_0000, 0, 0, 0, 0x28628],
                &[0xc00b_6900, 0x327, 0x2001_0000, 0, 0, 0, 0x28028],
                &[0xc00b_6900, 0x336, 0x2002_0000, 0, 0, 0, 0x40714],
            ] {
                assert!(
                    stream.dw.windows(packet.len()).any(|words| words == packet),
                    "{packet:x?}"
                );
            }
            for slot in 3..8 {
                let reg = (CB_INFO + CB_STRIDE * slot - 0x028000) / 4;
                assert!(
                    stream
                        .dw
                        .windows(3)
                        .any(|words| words == [0xc001_6900, reg, 0])
                );
            }
            let depth_override = stream.dw.len();
            stream.set_context(0x02800c, &[0, 0x0800_0000]); // Private depth attachment binding.
            finish_draw(&mut stream, count, pair);
            assert_eq!(
                &stream.dw[depth_override..depth_override + 7],
                &[0xc002_6900, 3, 0, 0x0800_0000, 0xc001_6900, 3, 0x40]
            );
            assert!(
                stream
                    .dw
                    .ends_with(&[0xc001_2d00, count, 2, 0xc000_4600, 0x2c])
            );
            assert!(
                encode(WorldMrtRaster {
                    stencil_reference: 0,
                    ..raster
                })
                .is_err()
            );
            assert!(
                encode(WorldMrtRaster {
                    sample_masks: [0, u32::MAX],
                    ..raster
                })
                .is_err()
            );
            assert!(
                encode_world(
                    0x1000,
                    0x2000,
                    &gs_data,
                    &ps_data,
                    fixture_colors::<5>(),
                    pair,
                    raster
                )
                .is_err()
            );
        }
    }

    #[test]
    fn ffd6_packets_preserve_six_targets_with_six_interpolators() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<6>(),
            ShaderPair::IndirectFfd6,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000a, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000b, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn decal_packets_match_the_six_targets_and_seven_interpolators() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<6>(),
            ShaderPair::IndirectDecal,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000a, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000d, 0x18],
            &[0xc007_6900, 0x191, 1, 2, 3, 4, 5, 0x0308_0006, 0x407],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn gs93f3_shift_two_emits_two_folded_command_points() {
        let selector = 0x58ab_1be5;
        let arguments = [2, 1, 0, 0];
        assert!(check_gs93f3_arguments(2, selector, arguments).is_ok());
        for selector in [0, 0x1800_0000, 0x3800_0000] {
            assert!(check_gs93f3_arguments(1, selector, [1, 1, 0, 0]).is_ok());
            assert!(check_gs93f3_arguments(2, selector, arguments).is_err());
        }
        assert!(check_gs93f3_arguments(1, selector, [1, 1, 0, 0]).is_err());
        assert!(check_gs93f3_arguments(3, selector, [3, 1, 0, 0]).is_err());
        assert!(check_gs93f3_arguments(2, selector, [2, 2, 0, 0]).is_err());

        let pair = ShaderPair::AceIndexedGs93f3;
        let user = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, selector, 0];
        let mut stream = encode_world(
            0x1000,
            0x2000,
            &user,
            &user,
            fixture_colors::<5>(),
            pair,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        finish_draw(&mut stream, arguments[0], pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 2, 2, 0xc000_4600, 0x2c]));
    }

    #[test]
    fn gs74df_packets_preserve_folded_draw_stencil_and_depth_state() {
        let pair = ShaderPair::AceIndexedGs74df;
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let mut stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<5>(),
            pair,
            raster,
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000d, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 0x0308_0004, 0x405],
            &[0xc001_6900, 0x1b1, 0xa],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 6],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x017f_8000, 0x0100_0000],
            &[0xc004_6900, 0x200, 0x0020_0267, 0, 0x00cc_0010, 0x70],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 1, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 1, 2, 0xc000_4600, 0x2c]));
        assert!(check_gs74df_arguments(1, 0x58ab_4521, [1, 1, 0, 0]).is_ok());
        assert!(check_gs74df_arguments(1, 0x38ab_4521, [1, 1, 0, 0]).is_err());
        assert!(check_gs74df_arguments(2, 0x58ab_4521, [2, 1, 0, 0]).is_err());
    }

    #[test]
    fn bb19_fe36_packets_match_the_captured_six_target_raster() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<6>(),
            ShaderPair::IndirectBb19Fe36,
            WorldMrtRaster { stencil_reference: 0x41, sample_masks: [u32::MAX; 2] },
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000c, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0010, 0x18],
            &[0xc00a_6900, 0x191, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &[0xc001_6900, 0x1b1, 0x12],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 10],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff41, 0x0100_0041],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
    }

    #[test]
    fn c939_packets_match_the_captured_six_target_raster() {
        let raster = WorldMrtRaster {
            stencil_reference: 0x41,
            sample_masks: [u32::MAX; 2],
        };
        let encode = |raster| {
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<6>(),
                ShaderPair::IndirectC939,
                raster,
            )
        };
        let mut stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000b, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0010, 0x18],
            &[0xc007_6900, 0x191, 0, 2, 3, 4, 5, 6, 0x406],
            &[0xc001_6900, 0x1b1, 0xc],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc001_6900, 0x1b6, 7],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff41, 0x0100_0041],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet));
        }
        finish_draw(&mut stream, 3, ShaderPair::IndirectC939);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 3, 2, 0xc000_4600, 0x2c]));
        assert!(
            encode(WorldMrtRaster {
                stencil_reference: 0x40,
                ..raster
            })
            .is_err()
        );
        assert!(
            encode(WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            })
            .is_err()
        );
    }

    #[test]
    fn gs_a57e_packets_match_the_captured_five_target_raster() {
        let pair = ShaderPair::StandaloneGsA57e;
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let encode = |raster| {
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[1; 12],
                fixture_colors::<5>(),
                pair,
                raster,
            )
        };
        let mut stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0010, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x18],
            &[0xc008_6900, 0x191, 0, 1, 2, 3, 4, 5, 0x0308_0006, 0x407],
            &[0xc001_6900, 0x1b1, 0xe],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 8],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x44444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff00, 0x0100_0000],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet));
        }
        assert!(check_a57e_arguments(4, 0, [4, 1, 0, 0]).is_ok());
        for (count, selector, args) in [
            (4, 1, [4, 1, 0, 0]),
            (4, 0, [4, 2, 0, 0]),
            (4, 0, [4, 1, 0, 1]),
            (0, 0, [0, 1, 0, 0]),
            (66, 0, [66, 1, 0, 0]),
        ] {
            assert!(check_a57e_arguments(count, selector, args).is_err());
        }
        finish_draw(&mut stream, 4, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 4, 2, 0xc000_4600, 0x2c]));
        assert!(
            encode(WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            })
            .is_err()
        );
        assert!(
            encode(WorldMrtRaster {
                stencil_reference: 1,
                ..raster
            })
            .is_err()
        );
    }

    #[test]
    fn gs175d_packets_match_the_captured_five_target_raster() {
        let pair = ShaderPair::StandaloneGs175d;
        let raster = WorldMrtRaster {
            stencil_reference: 0x13,
            sample_masks: [u32::MAX; 2],
        };
        let mut stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[1; 12],
            fixture_colors::<5>(),
            pair,
            raster,
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0021, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000c, 0x18],
            &[0xc007_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005, 0x406],
            &[0xc001_6900, 0x1b1, 0xc],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 7],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff13, 0x0100_0013],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        finish_draw(&mut stream, 106, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 106, 2, 0xc000_4600, 0x2c]));
        for bad in [
            WorldMrtRaster { stencil_reference: 0x40, ..raster },
            WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster },
        ] {
            assert!(bad.validate_for_pair(pair).is_err());
        }
    }

    #[test]
    fn gs_a209_encodes_observed_compact_and_folded_draws() {
        let pair = ShaderPair::AceIndexedGsA209;
        let raster = WorldMrtRaster {
            stencil_reference: 0x13,
            sample_masks: [u32::MAX; 2],
        };
        let mut user = [0; 12];
        user[10] = 0x18aa_4739;
        let mut stream = encode_world(0x1000, 0x2000, &user, &user, fixture_colors::<5>(), pair, raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_001f, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_000c, 0x18],
            &[0xc007_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005, 0x406],
            &[0xc001_6900, 0x1b1, 0xc],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc001_6900, 0x1b6, 7],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff13, 0x0100_0013],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
            &[0xc002_6900, 0x30e, u32::MAX, u32::MAX],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet), "{packet:x?}");
        }
        finish_draw(&mut stream, 23, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 23, 2, 0xc000_4600, 0x2c]));
        assert!(check_a209_arguments(23, user[10], [23, 1, 0, 0]).is_ok());
        assert!(check_a209_arguments(14, 0x18ab_bcfd, [14, 1, 0, 0]).is_ok());
        assert!(check_a209_arguments(3, 0x18ab_75ae, [3, 1, 0, 0]).is_ok());
        assert!(check_a209_arguments(1, 0x38ab_6407, [1, 1, 0, 0]).is_ok());
        assert!(check_a209_arguments(1, 0x18ab_6407, [1, 1, 0, 0]).is_err());
        assert_eq!(check_a209_arguments(1, 0x78aa_3023, [1, 1, 0, 0]).unwrap(), 3);
        assert!(check_a209_arguments(3, 0x78aa_3023, [3, 1, 0, 0]).is_err());
        let mut folded_user = user;
        folded_user[10] = 0x78aa_3023;
        let mut folded = encode_world(
            0x1000, 0x2000, &folded_user, &folded_user, fixture_colors::<5>(), pair, raster,
        ).unwrap();
        finish_draw(&mut folded, 1, pair);
        assert!(folded.dw.ends_with(&[0xc001_2d00, 1, 2, 0xc000_4600, 0x2c]));
        assert!(check_a209_arguments(23, 0, [23, 1, 0, 0]).is_err());
        assert!(check_a209_arguments(23, 0x38aa_4739, [23, 1, 0, 0]).is_err());
        assert!(check_a209_arguments(22, user[10], [22, 1, 0, 0]).is_err());
        assert!(check_a209_arguments(23, user[10], [23, 1, 1, 0]).is_err());
        assert!(check_a209_arguments(23, user[10], [23, 2, 0, 0]).is_err());
        assert!(WorldMrtRaster { stencil_reference: 0x40, ..raster }.validate_for_pair(pair).is_err());
        assert!(WorldMrtRaster { sample_masks: [u32::MAX, 0], ..raster }.validate_for_pair(pair).is_err());
    }

    #[test]
    fn gs5a3d_packets_match_the_captured_six_target_raster() {
        let pair = ShaderPair::IndirectLayered5A3d;
        let raster = WorldMrtRaster {
            stencil_reference: 0x41,
            sample_masks: [u32::MAX; 2],
        };
        let encode = |raster| {
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<6>(),
                pair,
                raster,
            )
        };
        let mut stream = encode(raster).unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0012, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0015, 0x18],
            &[0xc00e_6900, 0x191, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0x40c],
            &[0xc001_6900, 0x1b1, 0x18],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 14],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff41, 0x0100_0041],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
            &[0xc001_6900, 0x313, 0x6000],
        ] {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet));
        }
        assert!(check_indirect_arguments(12, 0x1000_2417, [12, 1, 0, 0]).is_ok());
        finish_draw(&mut stream, 12, pair);
        assert!(stream.dw.ends_with(&[0xc001_2d00, 12, 2, 0xc000_4600, 0x2c]));
        assert!(
            encode(WorldMrtRaster {
                stencil_reference: 0x40,
                ..raster
            })
            .is_err()
        );
        assert!(
            encode(WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            })
            .is_err()
        );
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<5>(),
                pair,
                raster,
            )
            .is_err()
        );
    }

    #[test]
    fn wave32_decal_packets_match_eight_interpolants_and_vgpr_granularity() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<6>(),
            ShaderPair::IndirectDecalWave32,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000b, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0006, 0x18],
            &[0xc008_6900, 0x191, 1, 2, 3, 4, 5, 6, 0x0308_0007, 0x408],
            &[0xc001_6900, 0x1b6, 0x8008],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn indirect_dither_packets_match_the_captured_kill_and_input_state() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::IndirectDither,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0008, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 0x0308_0004, 0x405],
            &[0xc002_6900, 0x1b3, 0x2b02, 0x2b02],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x70],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
    }

    #[test]
    fn layered_world_packets_program_eleven_inputs_and_five_targets() {
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::IndirectLayered,
            raster,
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_000e, 0x0009_0018][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0011, 0x18],
            &[0xc00b_6900, 0x191, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            &[0xc001_6900, 0x1b1, 0x14],
            &[0xc002_6900, 0x1b3, 0xb02, 0xb02],
            &[0xc001_6900, 0x1b6, 11],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x44444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x0003_ffff, 0x0003_ffff],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<6>(),
                ShaderPair::IndirectLayered,
                raster,
            )
            .is_err()
        );
    }

    #[test]
    fn layered_six_target_world_packets_match_7aae_a93a() {
        let pair = ShaderPair::Indirect7AaeA93a;
        let raster = WorldMrtRaster {
            stencil_reference: 0x41,
            sample_masks: [u32::MAX; 2],
        };
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<6>(),
            pair,
            raster,
        )
        .unwrap();
        for packet in [
            &[0xc002_7600, 0x8a, 0x022c_0011, 0x0009_0016][..],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0017, 0x18],
            &[0xc00c_6900, 0x191, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &[0xc001_6900, 0x1b1, 0x16],
            &[0xc002_6900, 0x1b3, 0x302, 0x302],
            &[0xc001_6900, 0x1b6, 12],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x444444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
            &[0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff41, 0x0100_0041],
            &[0xc004_6900, 0x200, 0x0070_0767, 0, 0x00cc_0010, 0x10],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_024a],
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(
            WorldMrtRaster {
                stencil_reference: 0x40,
                ..raster
            }
            .validate_for_pair(pair)
            .is_err()
        );
        assert!(
            WorldMrtRaster {
                sample_masks: [u32::MAX, 0],
                ..raster
            }
            .validate_for_pair(pair)
            .is_err()
        );
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<5>(),
                pair,
                raster,
            )
            .is_err()
        );
    }

    #[test]
    fn front_face_world_packets_add_v5_and_allow_both_faces() {
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [u32::MAX; 2],
        };
        let encode = |pair| {
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<5>(),
                pair,
                raster,
            )
            .unwrap()
            .dw
        };
        let ordinary = encode(ShaderPair::Indirect);
        let front_face = encode(ShaderPair::IndirectFrontFace);
        for packet in [
            &[0xc005_6900, 0x191, 0, 1, 2, 3, 0x0308_0004][..],
            &[0xc002_6900, 0x1b3, 0x1b02, 0x1b02],
            &[0xc002_6900, 0x204, 0x0008_0000, 0x0100_0248],
        ] {
            assert!(
                front_face
                    .windows(packet.len())
                    .any(|words| words == packet)
            );
        }
        assert_eq!(ordinary.len(), front_face.len());
        assert_eq!(
            ordinary
                .into_iter()
                .zip(front_face)
                .filter(|(a, b)| a != b)
                .collect::<Vec<_>>(),
            [
                (0x022c_000a, 0x022c_0009),
                (0xb02, 0x1b02),
                (0xb02, 0x1b02),
                (0x0100_024a, 0x0100_0248),
            ],
        );
    }

    #[test]
    fn six_target_world_packets_preserve_cb5_and_reject_wrong_plane_count() {
        let raster = WorldMrtRaster {
            stencil_reference: 0,
            sample_masks: [0x5a5a_5a5a, 0xa5a5_a5a5],
        };
        let colors = fixture_colors::<6>();
        let pair = ShaderPair::IndirectSixTargets;
        let stream =
            encode_world(0x1000, 0x2000, &[1; 12], &[2; 12], colors, pair, raster).unwrap();
        for packet in [
            &([0xc004_7600, 8, 0x20, 0, 0x022c_000a, 0x18])[..],
            &[0xc004_6900, 0x1c2, 1, 4, 0, 0x0044_4444],
            &[0xc003_6900, 0x8d, 0x002c_0050, 0x00f3_ffff, 0x00f3_ffff],
            &[0xc00b_6900, 0x363, 0x2005_0000, 0, 0, 0, 0x28028],
            &[0xc001_6900, 0x376, 0], // Disable CB6.
            &[0xc001_6900, 0x385, 0], // Disable CB7.
        ] {
            assert!(
                stream.dw.windows(packet.len()).any(|words| words == packet),
                "{packet:x?}"
            );
        }
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                fixture_colors::<5>(),
                pair,
                raster
            )
            .is_err()
        );
        assert!(
            encode_world(
                0x1000,
                0x2000,
                &[1; 12],
                &[2; 12],
                colors,
                ShaderPair::Indirect,
                raster
            )
            .is_err()
        );
    }

    #[test]
    fn six_interpolant_draw_preserves_packed_parameter_and_allocations() {
        let stream = encode_world(
            0x1000,
            0x2000,
            &[1; 12],
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::IndirectSixInterpolants,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX; 2],
            },
        )
        .unwrap();
        let packets: &[&[u32]] = &[
            &[0xc002_7600, 0x8a, 0x022c_000a, 0x0009_0018],
            &[0xc004_7600, 8, 0x20, 0, 0x022c_0009, 0x18],
            &[0xc006_6900, 0x191, 0, 1, 2, 3, 4, 0x0308_0005],
            &[0xc001_6900, 0x1b1, 0xa],
            &[0xc001_6900, 0x1b6, 6],
        ];
        for &packet in packets {
            assert!(stream.dw.windows(packet.len()).any(|words| words == packet));
        }
    }

    #[test]
    fn indirect_world_uses_ordered_count_and_verified_register_allocations() {
        let mut gs_data = [1; 12];
        gs_data[10] = 0x1000_0017;
        let args = [6, 1, 0, 0];
        check_indirect_arguments(args[0], gs_data[10], args).unwrap();
        let mut stream = encode_world(
            0x1000,
            0x2000,
            &gs_data,
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::Indirect,
            WorldMrtRaster {
                stencil_reference: 0,
                sample_masks: [u32::MAX, 0xffff],
            },
        )
        .unwrap();
        finish_draw(&mut stream, args[0], ShaderPair::Indirect);
        assert!(
            stream
                .dw
                .windows(4)
                .any(|words| words == [0xc002_7600, 0x8a, 0x022c_0008, 0x0009_0018])
        );
        assert!(
            stream
                .dw
                .windows(6)
                .any(|words| words == [0xc004_7600, 8, 0x20, 0, 0x022c_000a, 0x18])
        );
        assert!(
            stream.dw.windows(5).any(|words| {
                words == [0xc003_6900, 0x10b, 0x0003_0030, 0x01ff_ff00, 0x0100_0000]
            })
        );
        assert!(
            stream
                .dw
                .windows(4)
                .any(|words| { words == [0xc002_6900, 0x30e, u32::MAX, 0xffff] })
        );
        let complement = encode_world(
            0x1000,
            0x2000,
            &gs_data,
            &[2; 12],
            fixture_colors::<5>(),
            ShaderPair::Indirect,
            WorldMrtRaster {
                stencil_reference: 64,
                sample_masks: [0, 0xffff_0000],
            },
        )
        .unwrap();
        assert!(
            complement
                .dw
                .windows(4)
                .any(|words| words == [0xc002_6900, 0x30e, 0, 0xffff_0000])
        );
        assert!(
            stream
                .dw
                .ends_with(&[0xc000_2f00, 1, 0xc001_2d00, 6, 2, 0xc000_4600, 0x2c])
        );

        for bad in [
            [0, 1, 0, 0],
            [MAX_INDIRECT_POINTS + 1, 1, 0, 0],
            [6, 2, 0, 0],
            [6, 1, 1, 0],
            [6, 1, 0, 1],
        ] {
            assert!(check_indirect_arguments(bad[0], gs_data[10], bad).is_err());
        }
        assert!(check_indirect_arguments(7, gs_data[10], args).is_err());
        assert!(check_indirect_arguments(6, 0x17, args).is_err());
    }
}
