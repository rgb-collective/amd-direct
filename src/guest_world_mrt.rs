//! Checked shader inputs for an ordered NGG world color and depth draw.

mod geometry;
mod geometry_direct;
mod geometry_dither;
pub mod indexed;
mod pixel;

use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device},
    gfx::{
        self, NativeDepthStencil, NativeWorldColorTargets, NggWorldMrtDraw, WorldMrtRaster,
        WorldShaderPair,
    },
    guest_resources::{self, Access, GuestResources, GuestSpan},
    guest_texture::{NativeTexture, TSharp},
};
use std::ops::Range;

pub use geometry::gs907e::{Gs907eMeshCheck, Gs907eMeshSelection, gs907e_mesh_window};
pub use geometry::gs6dce::{GS6DCE_MAX_POINTS, Gs6dceMeshCheck, Gs6dceRemapCount};
pub use geometry::{GS8541_MAX_ORDERED_POINTS, GS8541_MAX_PACKED_BYTES};
pub use geometry::a57e::{A57E_MAX_POINTS, GsA57eMeshCheck, GsA57eRemapCount};
pub use geometry::ace_grouped::{
    ACE_GROUPED_MAX_POINTS, AceGroupedMeshCheck, AceGroupedMeshInput, AceGroupedProfile,
    AceGroupedRow, AceGroupedRowSelector, AceGroupedSelection, ace_grouped_profile,
};
pub use geometry::gs5aaf::{Gs5aafChecks, Gs5aafMeshInput};
pub use geometry::a209::{GsA209Checks, GsA209MeshInput};
pub use geometry::gs175d::{
    GS175D_MAX_POINTS, Gs175dChecks, ImageTables as Gs175dImageTables, MeshInput as Gs175dMeshInput,
};
pub use geometry::gs53ef::{Gs53efChecks, Gs53efDecalInput, Gs53efMeshInput};
pub use pixel::ps1e5e::{
    Ps1e5eArraySelection, Ps1e5eGpuSelection, Ps1e5eLookup, Ps1e5eTextureControls,
    Ps1e5eTextureSelection,
};
pub use pixel::ps3da5::{Ps3da5GpuSelection, Ps3da5Lookup, Ps3da5TextureSelection};

pub fn is_gs53ef_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == geometry::gs53ef::GS_WORDS && ps_dwords == pixel::ps3da5::SOURCE_DWORDS
}

pub fn is_gs175d_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == geometry::gs175d::SHADER_WORDS && ps_dwords == pixel::ps3da5::SOURCE_DWORDS
}

pub fn is_gsa209_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == 6464 && ps_dwords == pixel::ps3da5::SOURCE_DWORDS
}


pub use geometry::gs5dee::Gs5deeMeshCheck;
pub use pixel::e959::TextureSelector as E959TextureSelector;

pub fn is_e959_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == geometry::gs5dee::SOURCE_DWORDS && ps_dwords == pixel::e959::SOURCE_DWORDS
}

pub fn is_eaf9_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == geometry::eaf9::SOURCE_DWORDS && ps_dwords == pixel::c222::SOURCE_DWORDS
}

pub use geometry::eaf9::Eaf9MeshCheck;

pub fn is_gs907e_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == geometry::gs907e::ORIGINAL_DWORDS && ps_dwords == pixel::ace_grouped::SOURCE_DWORDS
}

pub(crate) fn check_a209_arguments(
    count: u32,
    selector: u32,
    arguments: [u32; 4],
) -> Result<u32, String> {
    if arguments != [count, 1, 0, 0] {
        return Err("GS A209 requires checked raw or folded point arguments".into());
    }
    match (selector & 0xf800_0000, count) {
        (0x1800_0000, 3 | 14 | 23) | (0x3800_0000, 1) => Ok(count),
        (0x7800_0000, 1) => Ok(3),
        _ => Err("GS A209 requires checked raw or folded point arguments".into()),
    }
}
pub use geometry::gs5a3d::{
    Gs5a3dMeshCheck, Gs5a3dMeshInput, Gs5a3dMeshProof, Gs5a3dRow, Gs5a3dRowSelector,
};
pub use pixel::ace_grouped::MaterialSelector as AceGroupedMaterialSelector;
pub use pixel::c939::{Controls as C939Controls, GpuSelection as C939GpuSelection};
pub use pixel::fe36::Fe36GpuSelection;
pub use pixel::ps3716::{GpuSelection as Ps3716GpuSelection, Lookup as Ps3716Lookup};

const GUEST_LIMIT: u64 = 1 << 48;
const MAX_ARRAY_CAPTURE_BYTES: usize = 16 * 1024 * 1024;
// Normal scene/material views and the five BC7 views reached by the checked frame record.
const MAX_A93A_SAMPLED_BYTES: usize = 9 * 1024 * 1024;
const MAX_GROUPED_SAMPLED_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const F7CA_COMPACT_BLOCK_WORDS: u32 = 16;

pub fn is_layered_5a3d_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == 1528
        && matches!(
            ps_dwords,
            pixel::ps3716::SOURCE_DWORDS | pixel::ps3716::PS112B_SOURCE_DWORDS
        )
}

pub(crate) fn check_f7ca_arguments(
    point_count: u32,
    selector: u32,
    arguments: [u32; 4],
) -> Result<(), String> {
    let valid_count = match selector {
        0 => (1..=128).contains(&point_count),
        _ if selector & 0xf800_0000 == 0x1800_0000 => {
            (1..=F7CA_COMPACT_BLOCK_WORDS).contains(&point_count)
        }
        _ => point_count == 1 && selector & 0x1800_0000 == 0x1800_0000,
    };
    if arguments != [point_count, 1, 0, 0] || !valid_count {
        return Err("F7CA requires bounded standalone point arguments".into());
    }
    Ok(())
}

pub struct Request {
    pub arguments: [u32; 4],
    pub published_list: Option<Range<u64>>,
    pub gs_user_data: [u32; 32],
    pub ps_user_data: [u32; 32],
    pub raster: WorldMrtRaster,
}

/// Captured inputs and deterministic native programs. Execution takes attachment preimages
/// separately so a queue can retain contents from preceding draws.
pub struct Plan {
    request: Request,
    profile: WorldShaderPair,
    gs_code: Vec<u32>,
    ps_code: Vec<u32>,
    gs_texture: Option<geometry::GeometryTexture>,
    gs_sampled_textures: Vec<pixel::PixelTexture>,
    sampled_textures: Vec<pixel::PixelTexture>,
    inputs: Vec<Input>,
}

impl Plan {
    pub fn color_targets(&self) -> usize {
        self.profile.color_targets()
    }
}

struct Input {
    address: u64,
    bytes: Vec<u8>,
}

pub struct Output<const N: usize = 5> {
    pub colors: [Vec<u8>; N],
    pub z32: Vec<u8>,
    pub s8: Vec<u8>,
}

/// Fenced private attachments retained for direct copy of validated native color mappings.
pub struct CompletedWorld<'d, const N: usize> {
    colors: NativeWorldColorTargets<'d, N>,
    depth: gfx::DepthStencilOutput,
}

pub struct CompletedWorldPlanes<'a, const N: usize> {
    pub colors: [&'a [u8]; N],
    pub z32: &'a [u8],
    pub s8: &'a [u8],
}

impl<const N: usize> CompletedWorld<'_, N> {
    pub fn planes(&mut self) -> Result<CompletedWorldPlanes<'_, N>, String> {
        Ok(CompletedWorldPlanes {
            colors: self.colors.completed_planes()?,
            z32: &self.depth.z32,
            s8: &self.depth.s8,
        })
    }

    fn into_output(mut self) -> Result<Output<N>, String> {
        Ok(Output {
            colors: self.colors.readback()?,
            z32: self.depth.z32,
            s8: self.depth.s8,
        })
    }
}

pub type WorldMaterialSelector<'a> =
    dyn FnMut(&[u8; 24], &[u8; 64], usize) -> Result<[u32; 6], String> + 'a;
pub type DitherMaterialSelector<'a> = dyn FnMut(&[u8; 8]) -> Result<[u32; 2], String> + 'a;
pub type DitherMeshCheck<'a> =
    dyn FnMut(&[u8], u32, u64, &[(u64, u64, u64); 5]) -> Result<(), String> + 'a;
pub type DitherRowSelector<'a> = dyn FnMut([u8; 4], u32) -> Result<u32, String> + 'a;
pub type OrderedMeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], &[u8], u32, f32, bool) -> Result<(), String> + 'a;
pub type IndexedOrderedMeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], &[u8], u32, f32, u32, u8) -> Result<Vec<u32>, String> + 'a;
pub type DualAtlasMeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], &[u8], u32, f32) -> Result<(), String> + 'a;
/// Verifies original selector-zero mesh, packed vertices, and atlas texel reach.
pub type F7caMeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], u32, u32, &[u32], bool) -> Result<(), String> + 'a;
pub type F7caGroupSelector<'a> = dyn FnMut(u32, Option<u32>) -> Result<u32, String> + 'a;
pub type F7caTokenSelector<'a> = dyn FnMut(u32, u32, u32) -> Result<[u32; 2], String> + 'a;
pub type F7caIndexedMeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], u32, u32, u32) -> Result<(), String> + 'a;
pub type Gs9302GroupSelector<'a> = dyn FnMut(u32, Option<u32>) -> Result<u32, String> + 'a;
/// Current and previous pose rows for each possible packed UINT8 joint index.
pub const GS9302_MAX_POSE_ROWS_PER_POINT: usize = 2 * (1 << 8);
pub const GS9302_MAX_INLINE_OBJECTS: u32 = 3;
pub const GS9302_MAX_POSE_ROWS: usize =
    GS9302_MAX_INLINE_OBJECTS as usize * GS9302_MAX_POSE_ROWS_PER_POINT;
#[derive(Clone, Copy, Default)]
pub struct Gs9302Object {
    pub atlas_attributes: u32,
    pub pose_bases: [u32; 2],
}
pub type Gs9302MeshCheck<'a> = dyn FnMut(&[u8], &[u8], u32, u32, &[Gs9302Object], [u32; 2], u32, bool) -> Result<Vec<u32>, String>
    + 'a;
/// Maximum inline objects covered by the bounded GS7F03 resource proof.
pub const GS7F03_MAX_INLINE_ITEMS: u32 = 12;
pub type Gs7f03MeshCheck<'a> =
    dyn FnMut(&[u8], &[u8], u32, &[Gs9302Object], [u32; 2], u32) -> Result<Vec<u32>, String> + 'a;
pub type Gs8661MeshCheck<'a> = dyn FnMut(&[u8], &[u8], u32, u32) -> Result<(), String> + 'a;
pub type Gs342bExternalSelector<'a> = dyn FnMut([u8; 4]) -> Result<(u32, u32), String> + 'a;
pub type Gs342bMeshCheck<'a> = dyn FnMut(
        [(u64, &[u8]); 3],
        [u8; 4],
        u32,
        [u32; 4],
        (u64, &[u8]),
    ) -> Result<Vec<[Range<u32>; 2]>, String>
    + 'a;
pub type A93aFrameRecordSelector<'a> = dyn FnMut(&[u8; 128]) -> Result<[u32; 5], String> + 'a;
pub type A93aDynamicSelector<'a> =
    dyn FnMut(&[u8], &[u8; 0x30], &[u8; 0x30]) -> Result<[u32; 25], String> + 'a;

/// Checks the additional length pair supported by the six-attachment draw ABI.
/// The resource planners still authenticate both original programs.
pub fn is_a93a_shader_pair_size(gs_dwords: usize, ps_dwords: usize) -> bool {
    gs_dwords == 1464 && ps_dwords == pixel::a93a::SOURCE_DWORDS
}

pub type TerrainMaterialSelector<'a> =
    dyn FnMut(&[u8; 24], &[u8; 48]) -> Result<[u32; 6], String> + 'a;

#[derive(Clone, Copy)]
pub enum WorldPaletteProfile {
    Af1a,
    D65a,
    Gs16d7,
}

#[derive(Clone, Copy)]
pub enum WorldPaletteRow {
    List,
    Entity,
    Fallback,
    DecalFallback,
    Uv { mode_bits: u32 },
    Material,
    Atlas { fallback_bits: u32 },
    SecondaryTextureRow,
    SecondaryTextureEnabled,
    ColorCoefficientRow,
    DisabledOverlay,
    F7caMesh { points: u32 },
    Gs9302Mesh,
}

pub type PaletteRowSelector<'a> = dyn FnMut(u32, WorldPaletteRow, u32) -> Result<u32, String> + 'a;
pub type PaletteMeshCheck<'a> = dyn FnMut(
        WorldPaletteProfile,
        &[u8],
        &[u8],
        u32,
        [u8; 8],
        [u8; 4],
        u32,
        u32,
        f32,
    ) -> Result<Vec<u32>, String>
    + 'a;

pub struct NativeResourceChecks<'a> {
    pub check_gs5aaf: &'a mut (dyn Gs5aafChecks + 'a),
    pub check_5dee_mesh: &'a mut Gs5deeMeshCheck<'a>,
    pub select_e959_textures: &'a mut E959TextureSelector<'a>,
    pub check_eaf9_mesh: &'a mut Eaf9MeshCheck<'a>,
    pub check_e075_mesh: &'a mut OrderedMeshCheck<'a>,
    pub select_1e5e: &'a mut (dyn Ps1e5eGpuSelection + 'a),
    pub check_gsa209: &'a mut (dyn GsA209Checks + 'a),
    pub check_gs53ef: Option<&'a mut (dyn Gs53efChecks + 'a)>,
    pub check_gs175d: &'a mut (dyn Gs175dChecks + 'a),
    pub select_ps3da5: &'a mut (dyn Ps3da5GpuSelection + 'a),
    pub check_f7ca_mesh: &'a mut F7caMeshCheck<'a>,
    pub select_f7ca_group: &'a mut F7caGroupSelector<'a>,
    pub select_f7ca_indexed_group: &'a mut F7caGroupSelector<'a>,
    pub select_f7ca_indexed_token: &'a mut F7caTokenSelector<'a>,
    pub check_f7ca_indexed_mesh: &'a mut F7caIndexedMeshCheck<'a>,
    pub check_9302_mesh: &'a mut Gs9302MeshCheck<'a>,
    pub select_9302_group: &'a mut Gs9302GroupSelector<'a>,
    pub check_7f03_mesh: &'a mut Gs7f03MeshCheck<'a>,
    pub select_7f03_group: &'a mut Gs9302GroupSelector<'a>,
    pub check_6dce_mesh: &'a mut Gs6dceMeshCheck<'a>,
    pub select_6dce_remap_count: &'a mut Gs6dceRemapCount<'a>,
    pub check_a57e_mesh: &'a mut GsA57eMeshCheck<'a>,
    pub select_a57e_remap_count: &'a mut GsA57eRemapCount<'a>,
    pub check_8661_mesh: &'a mut Gs8661MeshCheck<'a>,
    pub select_8661_group: &'a mut Gs9302GroupSelector<'a>,
    pub select_world_materials: &'a mut WorldMaterialSelector<'a>,
    pub select_dither_materials: &'a mut DitherMaterialSelector<'a>,
    pub check_dither_mesh: &'a mut DitherMeshCheck<'a>,
    pub select_dither_row: &'a mut DitherRowSelector<'a>,
    pub check_ordered_mesh: &'a mut OrderedMeshCheck<'a>,
    pub check_indexed_ordered_mesh: &'a mut IndexedOrderedMeshCheck<'a>,
    pub check_dual_atlas_mesh: &'a mut DualAtlasMeshCheck<'a>,
    pub select_342b_external: &'a mut Gs342bExternalSelector<'a>,
    pub check_3ff2_mesh: &'a mut Gs342bMeshCheck<'a>,
    pub select_c939: &'a mut (dyn C939GpuSelection + 'a),
    pub check_bb19_mesh: &'a mut Gs342bMeshCheck<'a>,
    pub select_fe36: &'a mut (dyn Fe36GpuSelection + 'a),
    pub check_7aae_mesh: &'a mut Gs342bMeshCheck<'a>,
    pub select_a93a_dynamic: &'a mut A93aDynamicSelector<'a>,
    pub select_a93a_frame_record: &'a mut A93aFrameRecordSelector<'a>,
    pub check_342b_mesh: &'a mut Gs342bMeshCheck<'a>,
    pub check_5a3d_mesh: &'a mut Gs5a3dMeshCheck<'a>,
    pub select_5a3d_row: &'a mut Gs5a3dRowSelector<'a>,
    pub select_3716: &'a mut (dyn Ps3716GpuSelection + 'a),
    pub select_terrain_materials: &'a mut TerrainMaterialSelector<'a>,
    pub check_palette_mesh: &'a mut PaletteMeshCheck<'a>,
    pub select_palette_row: &'a mut PaletteRowSelector<'a>,
}

pub fn prepare(
    request: Request,
    geometry: &[u32],
    pixel: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    prepare_impl(request, geometry, pixel, read, None)
}

/// Prepares a world draw using runtime material and mesh validation on AMD.
///
/// # Safety
/// The material selectors must return in-range indices from the corresponding
/// immutable shader snapshots in field order. The ordinary world selector also
/// verifies the four sampler rows and includes the array index only when active. The
/// mesh check must prove each reached triangle, index and packed vertex load.
/// The row selector must return a checked entity index for step 0, a checked
/// material index for step 1, and the finite material enable for step 2.
/// The ordered mesh proof must check all reached indices and packed fetches
/// from the same immutable list and geometry retained for execution.
/// The indexed version also returns the checked transform rows from the list.
/// The F7CA group selector returns the bounded DWORD offset in the original
/// scene table and validates the same offset and inline mesh tag on the second call.
/// The F7CA mesh selector returns the number of reached object rows for the
/// checked point count. The mesh proof checks each point's cluster and
/// atlas row. The grouped proof also bounds active vertices and triangles to one wave.
/// The GS9302 selectors prove the inline group and return the reached palette
/// rows after checking packed joint indices and the atlas texel range on Radeon.
/// The GS7F03 selectors bound the active inline items, both atlas taps, and every
/// palette row reached through the captured current and previous poses.
/// The A57E selectors must bound the remap prefix and prove every reached packed
/// stream and atlas coordinate using the same immutable mesh and transforms.
/// GS6DCE must also prove every reached current and previous pose row.
/// The dual atlas proof must also bound both atlas samples and the additional
/// packed streams read by GS5789.
/// The GS342B proof must select the external descriptor and header from the
/// original control, then bound the reached packed and external stream reads.
/// The GS3FF2 draw needs the same external proof using its own packed streams.
/// Its C939 pixel selectors must prove the captured controls and each selected
/// row and texture slot before returning a resource index.
/// GS5A3D needs the ordered mesh proof for packed, external and morph reads.
/// PS3716 needs its scalar and material selectors to check the original
/// table indices and the disabled shader branches before reporting resources.
/// The palette proof must bound mesh and packed fetches, then return every
/// reached current and previous palette row. The palette row selector must
/// resolve the requested fields from their immutable guest snapshots.
pub unsafe fn prepare_with_native_resource_checks(
    request: Request,
    geometry: &[u32],
    pixel: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: NativeResourceChecks<'_>,
) -> Result<Plan, String> {
    prepare_impl(request, geometry, pixel, read, Some(checks))
}

pub struct AceGroupedChecks<'a> {
    pub check_mesh: &'a mut AceGroupedMeshCheck<'a>,
    pub check_mesh_907e: Option<&'a mut Gs907eMeshCheck<'a>>,
    pub select_row: &'a mut AceGroupedRowSelector<'a>,
    pub select_materials: &'a mut AceGroupedMaterialSelector<'a>,
}

pub const MAX_ACE_REMAP_RANGES: usize = 4096;

/// # Safety
/// Supply the released ACE arena, the remap ranges retired in that generation,
/// and a coherent reader for the checked inputs. Each GPU callback must check the
/// same immutable bytes retained by the plan and return only verified selections.
pub unsafe fn prepare_ace_grouped(
    request: Request,
    geometry: &[u32],
    pixel: &[u32],
    arena: Range<u64>,
    retired_remaps: &[Range<u64>],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: AceGroupedChecks<'_>,
) -> Result<Plan, String> {
    let gs907e = is_gs907e_shader_pair_size(geometry.len(), pixel.len());
    let profile = if gs907e {
        WorldShaderPair::Indirect907eC94d
    } else {
        WorldShaderPair::IndirectDd03C94d
    };
    request.raster.validate_for_pair(profile)?;
    if request.published_list.is_some()
        || arena.start == 0
        || arena.start >= arena.end
        || arena.end > GUEST_LIMIT
    {
        return Err("ACE world draw needs its released grouped arguments and arena".into());
    }
    if !(1..=MAX_ACE_REMAP_RANGES).contains(&retired_remaps.len())
        || retired_remaps
            .iter()
            .any(|span| span.start < arena.start || span.start >= span.end || span.end > arena.end)
    {
        return Err(
            "ACE world draw remap ranges must be nonempty and inside its released arena".into(),
        );
    }
    let mut read = bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES);
    let read_geometry = |address, bytes: &mut [u8]| read(pixel::ReadKind::Ordinary, address, bytes);
    let (gs, mut object_ids) = if gs907e {
        let check_mesh = checks
            .check_mesh_907e
            .ok_or("GS907E requires its Radeon mesh and export checks")?;
        geometry::gs907e::validate_geometry_907e(
            geometry,
            &request.gs_user_data,
            request.arguments,
            arena,
            retired_remaps,
            read_geometry,
            check_mesh,
            checks.select_row,
        )
    } else {
        geometry::ace_grouped::validate_geometry_dd03(
            geometry,
            &request.gs_user_data,
            request.arguments,
            arena,
            retired_remaps,
            read_geometry,
            checks.check_mesh,
            checks.select_row,
        )
    }?;
    // The original geometry stage can export flat PARAM8 zero on its fallback path.
    if object_ids.first() != Some(&0) {
        object_ids.insert(0, 0);
    }
    let ps = pixel::ace_grouped::validate_pixel(
        pixel,
        &request.ps_user_data,
        &object_ids,
        read,
        checks.select_materials,
    )?;
    seal_plan(request, profile, gs, ps, Vec::new())
}

fn bounded_world_reader(
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    mut sampled_remaining: usize,
) -> impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String> {
    let mut ordinary_remaining = guest_resources::MAX_CAPTURE_BYTES;
    let mut array_remaining = MAX_ARRAY_CAPTURE_BYTES;
    move |kind, address, bytes| {
        let remaining = match kind {
            pixel::ReadKind::Ordinary => &mut ordinary_remaining,
            pixel::ReadKind::Array => &mut array_remaining,
            pixel::ReadKind::SampledImage => &mut sampled_remaining,
        };
        if address < 4096
            || bytes.is_empty()
            || bytes.len() > *remaining
            || address
                .checked_add(bytes.len() as u64)
                .is_none_or(|end| end > GUEST_LIMIT)
        {
            return Err(format!(
                "world draw guest capture exceeds its range or byte budget at {address:#x}"
            ));
        }
        *remaining -= bytes.len();
        read(address, bytes)
    }
}

fn prepare_impl(
    request: Request,
    geometry: &[u32],
    pixel: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    checks: Option<NativeResourceChecks<'_>>,
) -> Result<Plan, String> {
    let compact_profile = match (geometry.len(), pixel.len()) {
        (geometry::gs5aaf::SOURCE_DWORDS, pixel::ps0d45::SOURCE_DWORDS) => {
            Some(WorldShaderPair::AceCompactGs5aaf)
        }
        (geometry::gs9546::SOURCE_DWORDS, pixel::ps0d45::PS2120_DWORDS) => {
            Some(WorldShaderPair::AceCompactGs9546)
        }
        _ => None,
    };
    if let Some(profile) = compact_profile {
        let checks = checks.ok_or("world compact draw requires Radeon resource checks")?;
        return prepare_compact_world(
            request,
            geometry,
            pixel,
            profile,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_gs5aaf,
        );
    }
    if is_e959_shader_pair_size(geometry.len(), pixel.len()) {
        let checks = checks.ok_or("GS5DEE and PSE959 require Radeon resource checks")?;
        return prepare_e959(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_5dee_mesh,
            checks.select_e959_textures,
            checks.select_palette_row,
        );
    }
    if is_eaf9_shader_pair_size(geometry.len(), pixel.len()) {
        let checks = checks.ok_or("GS EAF9 and PS C222 require Radeon resource checks")?;
        return prepare_eaf9(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_eaf9_mesh,
            checks.select_palette_row,
        );
    }
    if geometry.len() == 776 && pixel.len() == pixel::ps1e5e::SOURCE_DWORDS {
        let checks = checks.ok_or("GS E075 and PS 1E5E require Radeon resource checks")?;
        return prepare_e075(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_e075_mesh,
            checks.select_1e5e,
            checks.select_palette_row,
        );
    }
    if geometry.len() == 744 && pixel.len() == pixel::ps5c68::SOURCE_DWORDS {
        let profile = WorldShaderPair::IndirectGs3e75Ps5c68;
        let list = request
            .published_list
            .clone()
            .ok_or("GS3E75 requires the retired graphics cull list")?;
        request.raster.validate_for_pair(profile)?;
        gfx::check_gs3e75_arguments(
            request.arguments[0],
            request.arguments,
            &request.gs_user_data[..12],
            &request.ps_user_data[..12],
        )?;
        let checks = checks.ok_or("GS3E75/PS5C68 requires native GPU table checks")?;
        let mut read = bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES);
        let geometry = geometry::validate_geometry_3e75(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list,
            |address, bytes| read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_ordered_mesh,
            checks.select_palette_row,
        )?;
        let pixel = pixel::ps5c68::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut read,
            checks.select_world_materials,
        )?;
        return seal_plan(request, profile, geometry, pixel, Vec::new());
    }
    if is_gsa209_shader_pair_size(geometry.len(), pixel.len()) {
        let checks = checks.ok_or("GS A209 and PS99F7 require Radeon resource checks")?;
        return prepare_a209(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_gsa209,
            checks.select_ps3da5,
            checks.select_palette_row,
        );
    }
    if is_gs53ef_shader_pair_size(geometry.len(), pixel.len()) {
        let checks = checks.ok_or("GS53EF and PSB402 require Radeon resource checks")?;
        let gs_checks = checks.check_gs53ef.ok_or("GS53EF requires its native mesh and decal proofs")?;
        return prepare_53ef(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            gs_checks,
            checks.select_ps3da5,
            checks.select_palette_row,
        );
    }
    if request.published_list.is_none() && is_gs175d_shader_pair_size(geometry.len(), pixel.len()) {
        let checks = checks.ok_or("GS175D and PS3DA5 require Radeon resource checks")?;
        return prepare_175d(
            request,
            geometry,
            pixel,
            bounded_world_reader(read, MAX_GROUPED_SAMPLED_BYTES),
            checks.check_gs175d,
            checks.select_ps3da5,
            checks.select_palette_row,
        );
    }
    let terrain_overlay =
        request.published_list.is_some() && geometry.len() == 1116 && pixel.len() == 2216;
    let c939 = request.published_list.is_some() && geometry.len() == 948 && pixel.len() == 1420;
    let bb19 = request.published_list.is_some()
        && geometry.len() == 1148
        && pixel.len() == pixel::fe36::SOURCE_DWORDS;
    let layered_5a3d = is_layered_5a3d_shader_pair_size(geometry.len(), pixel.len());
    let a93a = request.published_list.is_some() && is_a93a_shader_pair_size(geometry.len(), pixel.len());
    if a93a {
        request.raster.validate_for_pair(WorldShaderPair::Indirect7AaeA93a)?;
    } else if layered_5a3d {
        request
            .raster
            .validate_for_pair(WorldShaderPair::IndirectLayered5A3d)?;
    } else if c939 {
        request
            .raster
            .validate_for_pair(WorldShaderPair::IndirectC939)?;
    } else if bb19 {
        request
            .raster
            .validate_for_pair(WorldShaderPair::IndirectBb19Fe36)?;
    } else if terrain_overlay {
        request
            .raster
            .validate_for_pair(WorldShaderPair::IndirectTerrainOverlay)?;
    } else {
        request.raster.validate()?;
    }
    let mut checked_read = bounded_world_reader(
        read,
        if a93a { MAX_A93A_SAMPLED_BYTES } else { MAX_GROUPED_SAMPLED_BYTES },
    );
    let (profile, geometry, pixel) = if request.published_list.is_none()
        && geometry.len() == 1300
        && pixel.len() == pixel::ps92ae::SOURCE_DWORDS
    {
        request
            .raster
            .validate_for_pair(WorldShaderPair::StandaloneGs6dce)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GS6DCE and PSC957 need their shared shader user data".into());
        }
        let checks = checks.ok_or("GS6DCE requires Radeon resource checks")?;
        let gs = geometry::gs6dce::prepare_6dce(
            geometry,
            &request.gs_user_data,
            request.arguments,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_6dce_remap_count,
            checks.check_6dce_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::ps92ae::validate_pixel_c957(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
            &mut *checks.select_palette_row,
        )?;
        (WorldShaderPair::StandaloneGs6dce, gs, ps)
    } else if request.published_list.is_none()
        && geometry.len() == 1028
        && pixel.len() == pixel::ps92ae::SOURCE_DWORDS
    {
        request
            .raster
            .validate_for_pair(WorldShaderPair::StandaloneGsA57e)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GSA57E and PS92AE need their shared shader user data".into());
        }
        let checks = checks.ok_or("GSA57E requires Radeon resource checks")?;
        let gs = geometry::a57e::prepare_a57e(
            geometry,
            &request.gs_user_data,
            request.arguments,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_a57e_remap_count,
            checks.check_a57e_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::ps92ae::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
            &mut *checks.select_palette_row,
        )?;
        (WorldShaderPair::StandaloneGsA57e, gs, ps)
    } else if request.published_list.is_none() && geometry.len() == 1076 && pixel.len() == 1648 {
        gfx::check_gs8661_arguments(
            request.arguments[0],
            request.gs_user_data[10],
            request.arguments,
        )?;
        request
            .raster
            .validate_for_pair(WorldShaderPair::StandaloneGs8661)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GS8661 and PSCB5A need their shared shader user data".into());
        }
        let checks = checks.ok_or("GS8661 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_8661(
            geometry,
            &request.gs_user_data,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_8661_mesh,
            checks.select_8661_group,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::ps8faf::validate_pixel_cb5a(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
            &mut *checks.select_palette_row,
        )?;
        (WorldShaderPair::StandaloneGs8661, gs, ps)
    } else if request.published_list.is_none() && geometry.len() == 1332 && pixel.len() == 1648 {
        gfx::check_gs7f03_arguments(
            request.arguments[0],
            request.gs_user_data[10],
            request.arguments,
        )?;
        request
            .raster
            .validate_for_pair(WorldShaderPair::StandaloneGs7f03)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GS7F03 and PS8FAF need their shared shader user data".into());
        }
        let checks = checks.ok_or("GS7F03 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_7f03(
            geometry,
            &request.gs_user_data,
            request.arguments[0],
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_7f03_mesh,
            checks.select_7f03_group,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::ps8faf::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
            &mut *checks.select_palette_row,
        )?;
        (WorldShaderPair::StandaloneGs7f03, gs, ps)
    } else if request.published_list.is_none()
        && geometry.len() == 1260
        && pixel.len() == pixel::abc5::SOURCE_DWORDS
    {
        gfx::check_gs9302_arguments(
            request.arguments[0],
            request.gs_user_data[10],
            request.arguments,
        )?;
        request
            .raster
            .validate_for_pair(WorldShaderPair::StandaloneGs9302)?;
        let checks = checks.ok_or("GS9302 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_9302(
            geometry,
            &request.gs_user_data,
            request.arguments[0],
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_9302_mesh,
            checks.select_9302_group,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::abc5::validate_0f54(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
        )?;
        (WorldShaderPair::StandaloneGs9302, gs, ps)
    } else if geometry.len() == 996 && pixel.len() == 1104 {
        let points = request.arguments[0];
        check_f7ca_arguments(points, request.gs_user_data[10], request.arguments)?;
        request.raster.validate()?;
        if request.raster.sample_masks != [u32::MAX; 2] {
            return Err("standalone world draw differs from the checked raster state".into());
        }
        let checks = checks.ok_or("standalone world draw requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_f7ca(
            geometry,
            &request.gs_user_data,
            points,
            request.published_list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            geometry::F7caChecks {
                check_mesh: checks.check_f7ca_mesh,
                select_group: checks.select_f7ca_group,
                select_indexed_group: checks.select_f7ca_indexed_group,
                select_indexed_token: checks.select_f7ca_indexed_token,
                check_indexed_mesh: checks.check_f7ca_indexed_mesh,
                select_row: &mut *checks.select_palette_row,
            },
        )?;
        let ps = pixel::abc5::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
        )?;
        (WorldShaderPair::StandaloneDither, gs, ps)
    } else if geometry.len() == 956 && pixel.len() == pixel::d450::SOURCE_DWORDS {
        gfx::check_gs74df_arguments(
            request.arguments[0],
            request.gs_user_data[10],
            request.arguments,
        )?;
        let profile = if request
            .published_list
            .as_ref()
            .is_some_and(|range| range.end.checked_sub(range.start) == Some(12))
        {
            WorldShaderPair::AceIndexedGs74dfFold3
        } else {
            WorldShaderPair::AceIndexedGs74df
        };
        request.raster.validate_for_pair(profile)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GS74DF/PSD450 requires shared shader user data".into());
        }
        let checks = checks.ok_or("GS74DF/PSD450 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_74df(
            geometry,
            &request.gs_user_data,
            request.arguments,
            request.published_list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            geometry::F7caChecks {
                check_mesh: checks.check_f7ca_mesh,
                select_group: checks.select_f7ca_group,
                select_indexed_group: checks.select_f7ca_indexed_group,
                select_indexed_token: checks.select_f7ca_indexed_token,
                check_indexed_mesh: checks.check_f7ca_indexed_mesh,
                select_row: &mut *checks.select_palette_row,
            },
        )?;
        let ps = pixel::d450::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
        )?;
        (profile, gs, ps)
    } else if geometry.len() == 964 && pixel.len() == pixel::fdc8::SOURCE_DWORDS {
        gfx::check_gs93f3_arguments(
            request.arguments[0],
            request.gs_user_data[10],
            request.arguments,
        )?;
        request
            .raster
            .validate_for_pair(WorldShaderPair::AceIndexedGs93f3)?;
        if request.gs_user_data[..12] != request.ps_user_data[..12] {
            return Err("GS93F3/FDC8 requires shared shader user data".into());
        }
        let checks = checks.ok_or("GS93F3/FDC8 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_93f3(
            geometry,
            &request.gs_user_data,
            request.arguments,
            request.published_list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            geometry::F7caChecks {
                check_mesh: checks.check_f7ca_mesh,
                select_group: checks.select_f7ca_group,
                select_indexed_group: checks.select_f7ca_indexed_group,
                select_indexed_token: checks.select_f7ca_indexed_token,
                check_indexed_mesh: checks.check_f7ca_indexed_mesh,
                select_row: &mut *checks.select_palette_row,
            },
        )?;
        let ps = pixel::fdc8::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
        )?;
        (WorldShaderPair::AceIndexedGs93f3, gs, ps)
    } else if let Some(list) = &request.published_list
        && a93a
    {
        let checks = checks.ok_or("GS7AAE/PSA93A requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_7aae(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_342b_external,
            checks.check_7aae_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::a93a::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_terrain_materials,
            checks.select_palette_row,
            checks.select_a93a_dynamic,
            checks.select_a93a_frame_record,
        )?;
        (WorldShaderPair::Indirect7AaeA93a, gs, ps)
    } else if let Some(list) = &request.published_list
        && terrain_overlay
    {
        let checks = checks.ok_or("terrain overlay world draw requires native GPU table checks")?;
        let gs = geometry::validate_geometry_342b(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_342b_external,
            checks.check_342b_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::terrain_overlay::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_terrain_materials),
            Some(checks.select_palette_row),
        )?;
        (WorldShaderPair::IndirectTerrainOverlay, gs, ps)
    } else if let Some(list) = &request.published_list
        && bb19
    {
        let checks = checks.ok_or("GSBB19/PSFE36 requires Radeon resource checks")?;
        let gs = geometry::validate_geometry_bb19(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_342b_external,
            checks.check_bb19_mesh,
            checks.select_palette_row,
        )?;
        let ps = pixel::fe36::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_fe36,
        )?;
        (WorldShaderPair::IndirectBb19Fe36, gs, ps)
    } else if let Some(list) = &request.published_list
        && c939
    {
        let checks = checks.ok_or("C939 world draw requires native GPU table checks")?;
        let gs = geometry::validate_geometry_3ff2(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.select_342b_external,
            checks.check_3ff2_mesh,
            checks.select_palette_row,
        )?;
        let ps = pixel::c939::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_c939,
        )?;
        (WorldShaderPair::IndirectC939, gs, ps)
    } else if layered_5a3d {
        let list = request
            .published_list
            .clone()
            .ok_or("GS5A3D requires its retired ordered point list")?;
        let checks = checks.ok_or("GS5A3D requires native GPU table checks")?;
        let (gs, _) = geometry::prepare_5a3d(
            geometry,
            &request.gs_user_data,
            (request.arguments, list),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_5a3d_mesh,
            checks.select_5a3d_row,
            checks.select_palette_row,
        )?;
        let ps = if pixel.len() == pixel::ps3716::PS112B_SOURCE_DWORDS {
            pixel::ps3716::validate_pixel_112b(
                pixel,
                &request.ps_user_data,
                &mut checked_read,
                checks.select_3716,
            )?
        } else {
            pixel::ps3716::validate_pixel(
                pixel,
                &request.ps_user_data,
                &mut checked_read,
                checks.select_3716,
            )?
        };
        (WorldShaderPair::IndirectLayered5A3d, gs, ps)
    } else if let Some(list) = &request.published_list
        && geometry.len() == 828
        && pixel.len() == 1608
    {
        if request.raster.stencil_reference != 0 || request.raster.sample_masks != [u32::MAX; 2] {
            return Err("layered world draw differs from its checked raster state".into());
        }
        let checks = checks.ok_or("layered world draw requires native GPU table checks")?;
        let gs = geometry::dual_atlas::validate_geometry(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_dual_atlas_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::layered::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
            checks.select_palette_row,
        )?;
        (WorldShaderPair::IndirectLayered, gs, ps)
    } else if let Some(list) = &request.published_list
        && geometry.len() == 800
        && pixel.len() == 1168
    {
        let checks = checks.ok_or("six-target terrain draw requires native GPU table checks")?;
        let (gs, secondary) = geometry::validate_geometry_6bf1_with_native_checks(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_ordered_mesh,
            checks.select_palette_row,
        )?;
        let mut ps = pixel::six_targets::validate_pixel_ffd6(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
        )?;
        ps.textures.extend(secondary);
        (WorldShaderPair::IndirectFfd6, gs, ps)
    } else if let Some(list) = &request.published_list
        && geometry.len() == 920
        && pixel.len() == 1716
    {
        if request.raster.stencil_reference != 0 || request.raster.sample_masks != [u32::MAX; 2] {
            return Err("wave32 world decal differs from its checked raster state".into());
        }
        let checks = checks.ok_or("wave32 world decals require native GPU table checks")?;
        let (gs, transform_flags) = geometry::decal::validate_geometry_e27d(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_indexed_ordered_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::decal::validate_pixel_d851(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
            &transform_flags,
            checks.select_palette_row,
        )?;
        (WorldShaderPair::IndirectDecalWave32, gs, ps)
    } else if let Some(list) = &request.published_list
        && geometry.len() == 896
        && pixel.len() == 1652
    {
        let checks = checks.ok_or("indirect world decals require native GPU table checks")?;
        let (gs, transform_flags) = geometry::decal::validate_geometry(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_indexed_ordered_mesh,
            &mut *checks.select_palette_row,
        )?;
        let ps = pixel::decal::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
            &transform_flags,
            checks.select_palette_row,
        )?;
        (WorldShaderPair::IndirectDecal, gs, ps)
    } else if let Some(list) = &request.published_list
        && geometry.len() == 852
        && pixel.len() == 1088
    {
        let checks = checks.ok_or("indirect world dither requires native GPU table checks")?;
        let gs = geometry::indirect_dither::validate_geometry(
            geometry,
            &request.gs_user_data,
            request.arguments,
            list.clone(),
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_indexed_ordered_mesh,
            checks.select_palette_row,
        )?;
        let ps = pixel::indirect_dither::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            Some(checks.select_world_materials),
        )?;
        (WorldShaderPair::IndirectDither, gs, ps)
    } else if let Some(list) = &request.published_list {
        let (select_materials, ordered_checks) = match checks {
            Some(checks) => (
                Some(checks.select_world_materials),
                Some((checks.check_ordered_mesh, checks.select_palette_row)),
            ),
            None => (None, None),
        };
        if geometry.len() == 776 && pixel.len() == 1304 {
            let gs = geometry::legacy::validate_geometry(
                geometry,
                &request.gs_user_data,
                request.arguments,
                list.clone(),
                |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            )?;
            let ps = pixel::legacy::validate_pixel(
                pixel,
                &request.ps_user_data,
                &mut checked_read,
                select_materials,
            )?;
            (WorldShaderPair::IndirectSixInterpolants, gs, ps)
        } else {
            let read_geometry =
                |address, bytes: &mut [u8]| checked_read(pixel::ReadKind::Ordinary, address, bytes);
            let gs = match ordered_checks {
                Some((mesh, row)) => geometry::validate_geometry_with_native_checks(
                    geometry,
                    &request.gs_user_data,
                    request.arguments,
                    list.clone(),
                    read_geometry,
                    mesh,
                    row,
                )?,
                None => geometry::validate_geometry(
                    geometry,
                    &request.gs_user_data,
                    request.arguments,
                    list.clone(),
                    read_geometry,
                )?,
            };
            let (profile, ps) = if pixel.len() == 1048 {
                (
                    WorldShaderPair::IndirectFrontFace,
                    pixel::validate_pixel_front_face(
                        pixel,
                        &request.ps_user_data,
                        &mut checked_read,
                        select_materials,
                    )?,
                )
            } else if pixel.len() == 1152 {
                (
                    WorldShaderPair::IndirectSixTargets,
                    pixel::six_targets::validate_pixel(
                        pixel,
                        &request.ps_user_data,
                        &mut checked_read,
                        select_materials,
                    )?,
                )
            } else {
                (
                    WorldShaderPair::Indirect,
                    pixel::validate_pixel(
                        pixel,
                        &request.ps_user_data,
                        &mut checked_read,
                        select_materials,
                    )?,
                )
            };
            (profile, gs, ps)
        }
    } else if geometry.len() == 676 && pixel.len() == 428 {
        let [points, instances, start_vertex, start_instance] = request.arguments;
        if !(1..=128).contains(&points)
            || [instances, start_vertex, start_instance] != [1, 0, 0]
            || request.raster.stencil_reference != 0
            || request.raster.sample_masks != [u32::MAX; 2]
        {
            return Err(
                "direct world dither draw differs from the measured point and depth state".into(),
            );
        }
        let (check_mesh, select_materials, select_row) = match checks {
            Some(checks) => (
                Some(checks.check_dither_mesh),
                Some(checks.select_dither_materials),
                Some(checks.select_dither_row),
            ),
            None => (None, None, None),
        };
        let gs = geometry_dither::validate_geometry(
            geometry,
            &request.gs_user_data,
            points,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            check_mesh,
            select_row,
        )?;
        let ps = pixel::dither::validate_pixel(
            pixel,
            &request.ps_user_data,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            select_materials,
        )?;
        (WorldShaderPair::DirectDither, gs, ps)
    } else if geometry.len() == 1020 && pixel.len() == pixel::ps5c68::SOURCE_DWORDS {
        let profile = WorldShaderPair::DirectGs16d7Ps5c68;
        let points = request.arguments[0];
        request.raster.validate_for_pair(profile)?;
        gfx::check_gs16d7_arguments(
            points,
            request.arguments,
            &request.gs_user_data[..12],
            &request.ps_user_data[..12],
        )?;
        let checks = checks.ok_or("GS16D7/PS5C68 requires native GPU table checks")?;
        let gs = geometry_direct::validate_palette_geometry(
            geometry,
            &request.gs_user_data,
            points,
            WorldPaletteProfile::Gs16d7,
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_palette_mesh,
            checks.select_palette_row,
        )?;
        let ps = pixel::ps5c68::validate_pixel(
            pixel,
            &request.ps_user_data,
            &mut checked_read,
            checks.select_world_materials,
        )?;
        (profile, gs, ps)
    } else if matches!((geometry.len(), pixel.len()), (1056, 1304) | (1020, 1084)) {
        let [points @ 1..=128, 1, 0, 0] = request.arguments else {
            return Err("world palette draw requires bounded direct points".into());
        };
        if request.raster.stencil_reference != 0x40 || request.raster.sample_masks != [u32::MAX; 2]
        {
            return Err("world palette draw differs from its checked direct raster state".into());
        }
        let checks = checks.ok_or("world palette draw requires native GPU table checks")?;
        let legacy = geometry.len() == 1056;
        let gs = geometry_direct::validate_palette_geometry(
            geometry,
            &request.gs_user_data,
            points,
            if legacy {
                WorldPaletteProfile::Af1a
            } else {
                WorldPaletteProfile::D65a
            },
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
            checks.check_palette_mesh,
            checks.select_palette_row,
        )?;
        if legacy {
            let ps = pixel::legacy::validate_pixel(
                pixel,
                &request.ps_user_data,
                &mut checked_read,
                Some(checks.select_world_materials),
            )?;
            (WorldShaderPair::DirectLegacyPalette, gs, ps)
        } else {
            let ps = pixel::validate_pixel(
                pixel,
                &request.ps_user_data,
                &mut checked_read,
                Some(checks.select_world_materials),
            )?;
            (WorldShaderPair::DirectPalette, gs, ps)
        }
    } else {
        if request.arguments != [gfx::WORLD_MRT_POINTS, 1, 0, 0] {
            return Err("direct world MRT requires its checked direct draw arguments".into());
        }
        let gs = geometry_direct::validate_geometry(
            geometry,
            &request.gs_user_data,
            request.arguments[0],
            |address, bytes| checked_read(pixel::ReadKind::Ordinary, address, bytes),
        )?;
        let ps = pixel::direct::validate_pixel(pixel, &request.ps_user_data, |address, bytes| {
            checked_read(pixel::ReadKind::Ordinary, address, bytes)
        })?;
        (WorldShaderPair::Direct, gs, ps)
    };
    seal_plan(request, profile, geometry, pixel, Vec::new())
}

fn prepare_compact_world(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    profile: WorldShaderPair,
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    gs_checks: &mut dyn Gs5aafChecks,
) -> Result<Plan, String> {
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..10] != request.ps_user_data[..10] {
        return Err("world compact draw requires matching shared user data".into());
    }
    let published_entries = request
        .published_list
        .clone()
        .ok_or("world compact draw requires the retired ACE list")?;
    let (geometry, pixel) = if matches!(profile, WorldShaderPair::AceCompactGs9546) {
        let geometry = geometry::gs9546::prepare_geometry(
            gs_text, &request.gs_user_data, request.arguments, published_entries, &mut read, gs_checks,
        )?;
        let pixel = pixel::ps0d45::validate_2120(ps_text, &request.ps_user_data, 1, read)?;
        (geometry, pixel)
    } else {
        let geometry = geometry::gs5aaf::prepare_geometry(
            gs_text, &request.gs_user_data, request.arguments, published_entries, &mut read, gs_checks,
        )?;
        let pixel = pixel::ps0d45::validate_pixel(ps_text, &request.ps_user_data, 1, read)?;
        (geometry, pixel)
    };
    seal_plan(request, profile, geometry, pixel, Vec::new())
}

fn prepare_e959(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Gs5deeMeshCheck<'_>,
    select_textures: &mut E959TextureSelector<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::IndirectE959;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..11] != request.ps_user_data[..11] {
        return Err("GS5DEE and PSE959 require matching shared user data".into());
    }
    let published = request
        .published_list
        .clone()
        .ok_or("GS5DEE requires the retired graphics cull list")?;
    let geometry = geometry::gs5dee::validate_geometry(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        published,
        |address, bytes| read(pixel::ReadKind::Ordinary, address, bytes),
        check_mesh,
        select_row,
    )?;
    let pixel = pixel::e959::validate_pixel(ps_text, &request.ps_user_data, read, select_textures)?;
    seal_plan(request, profile, geometry, pixel, Vec::new())
}

fn prepare_eaf9(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &mut Eaf9MeshCheck<'_>,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::IndirectEaf9C222;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..12] != request.ps_user_data[..12] {
        return Err("GS EAF9 and PS C222 require matching user data".into());
    }
    let published = request
        .published_list
        .clone()
        .ok_or("GS EAF9 requires the retired graphics cull list")?;
    let geometry = geometry::eaf9::validate_geometry_eaf9(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        published,
        |address, bytes| read(pixel::ReadKind::Ordinary, address, bytes),
        check_mesh,
        select_row,
    )?;
    let pixel = pixel::c222::validate_pixel(ps_text, &request.ps_user_data, read, select_row)?;
    seal_plan(request, profile, geometry, pixel, Vec::new())
}

fn prepare_e075<'a>(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    check_mesh: &'a mut OrderedMeshCheck<'a>,
    select_textures: &mut dyn Ps1e5eGpuSelection,
    select_row: &'a mut PaletteRowSelector<'a>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::IndirectE075;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..12] != request.ps_user_data[..12] {
        return Err("GS E075 and PS 1E5E require matching user data".into());
    }
    let published = request
        .published_list
        .clone()
        .ok_or("GS E075 requires the retired graphics cull list")?;
    let geometry = geometry::validate_geometry_e075(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        published,
        |address, bytes| read(pixel::ReadKind::Ordinary, address, bytes),
        check_mesh,
        select_row,
    )?;
    let pixel = pixel::ps1e5e::validate_pixel(ps_text, &request.ps_user_data, read, select_textures)?;
    seal_plan(request, profile, geometry, pixel, Vec::new())
}

fn prepare_53ef(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    gs_checks: &mut dyn Gs53efChecks,
    ps_checks: &mut dyn Ps3da5GpuSelection,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::IndirectGs53efB402;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..12] != request.ps_user_data[..12] {
        return Err("GS53EF and PSB402 require matching user data".into());
    }
    let published = request.published_list.clone().ok_or("GS53EF requires the retired graphics cull list")?;
    let (geometry, textures) = geometry::gs53ef::prepare_geometry(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        published,
        &mut read,
        gs_checks,
        select_row,
    )?;
    let pixel = pixel::ps3da5::validate_pixel_b402(ps_text, &request.ps_user_data, read, ps_checks)?;
    seal_plan(request, profile, geometry, pixel, textures)
}

fn prepare_175d(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    gs_checks: &mut dyn Gs175dChecks,
    ps_checks: &mut dyn Ps3da5GpuSelection,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::StandaloneGs175d;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..12] != request.ps_user_data[..12] {
        return Err("GS175D and PS3DA5 require matching user data".into());
    }
    let (geometry, textures) = geometry::gs175d::prepare_geometry(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        &mut read,
        gs_checks,
        select_row,
    )?;
    let pixel = pixel::ps3da5::validate_pixel(ps_text, &request.ps_user_data, read, ps_checks)?;
    seal_plan(request, profile, geometry, pixel, textures)
}

fn a209_published_list(request: &Request) -> Result<Range<u64>, String> {
    let members = check_a209_arguments(request.arguments[0], request.gs_user_data[10], request.arguments)?;
    let count_bytes = u64::from(members) * 4;
    request.published_list.clone().filter(|list| {
        list.start >= 4096 && list.start.is_multiple_of(4) && list.end <= GUEST_LIMIT
            && list.end.checked_sub(list.start) == Some(count_bytes)
    }).ok_or_else(|| "GS A209 requires the exact released compact list span".into())
}

fn prepare_a209(
    request: Request,
    gs_text: &[u32],
    ps_text: &[u32],
    mut read: impl FnMut(pixel::ReadKind, u64, &mut [u8]) -> Result<(), String>,
    gs_checks: &mut dyn GsA209Checks,
    ps_checks: &mut dyn Ps3da5GpuSelection,
    select_row: &mut PaletteRowSelector<'_>,
) -> Result<Plan, String> {
    let profile = WorldShaderPair::AceIndexedGsA209;
    request.raster.validate_for_pair(profile)?;
    if request.gs_user_data[..12] != request.ps_user_data[..12] {
        return Err("GS A209 and PS99F7 require matching user data".into());
    }
    let published = a209_published_list(&request)?;
    let (geometry, textures) = geometry::a209::prepare_geometry(
        gs_text,
        &request.gs_user_data,
        request.arguments,
        published,
        &mut read,
        gs_checks,
        select_row,
    )?;
    let pixel = pixel::ps3da5::validate_pixel_99f7(ps_text, &request.ps_user_data, read, ps_checks)?;
    seal_plan(request, profile, geometry, pixel, textures)
}

fn seal_plan(
    request: Request,
    profile: WorldShaderPair,
    geometry: geometry::GeometryPlan,
    pixel: pixel::PixelPlan,
    gs_sampled_textures: Vec<pixel::PixelTexture>,
) -> Result<Plan, String> {
    let geometry::GeometryPlan {
        code: gs_code,
        inputs: gs_inputs,
        texture: gs_texture,
    } = geometry;
    let pixel::PixelPlan {
        code: ps_code,
        inputs: ps_inputs,
        textures: ps_textures,
    } = pixel;
    let inputs = merge_inputs(
        gs_inputs
            .into_iter()
            .map(|input| Input {
                address: input.guest_va,
                bytes: input.bytes,
            })
            .chain(
                ps_inputs
                    .into_iter()
                    .map(|(address, bytes)| Input { address, bytes }),
            )
            .collect(),
    )?;
    let mut descriptors: Vec<_> = gs_texture
        .iter()
        .map(|texture| (texture.descriptor_guest_va, texture.descriptor))
        .chain(
            gs_sampled_textures
                .iter()
                .chain(&ps_textures)
                .map(|texture| (texture.descriptor_va, texture.descriptor)),
        )
        .collect();
    descriptors.sort_unstable_by_key(|(address, _)| *address);
    if descriptors
        .windows(2)
        .any(|pair| pair[0].0 + 32 > pair[1].0)
    {
        return Err("world draw reached overlapping texture descriptors".into());
    }
    for (address, original) in descriptors {
        let (_, capture) = descriptor_location(&inputs, address)?;
        if capture != original {
            return Err(format!(
                "world draw texture descriptor changed at {address:#x}"
            ));
        }
    }
    Ok(Plan {
        request,
        profile,
        gs_code,
        ps_code,
        gs_texture,
        gs_sampled_textures,
        sampled_textures: ps_textures,
        inputs,
    })
}

pub fn execute<const N: usize>(
    device: &Device,
    context: &Context<'_>,
    plan: Plan,
    colors: [&[u8]; N],
    z32: &[u8],
    s8: &[u8],
) -> Result<Output<N>, String> {
    execute_batch(device, context, [plan], colors, z32, s8)
}

/// Replays an ordered group into one set of private native attachments. The
/// caller publishes only the final planes and discards them after a failed draw.
pub fn execute_batch<const N: usize, const D: usize>(
    device: &Device,
    context: &Context<'_>,
    plans: [Plan; D],
    colors: [&[u8]; N],
    z32: &[u8],
    s8: &[u8],
) -> Result<Output<N>, String> {
    execute_batch_for_readback(device, context, plans, colors, z32, s8, None)?.into_output()
}

pub const WORLD_DEPTH_HISTORY_BYTES: usize = NativeDepthStencil::DEPTH_HISTORY_BYTES;

/// Returns the completed planes and a row-major bitmap for intermediate 8x8 depth changes.
pub fn execute_batch_with_depth_history<const N: usize, const D: usize>(
    device: &Device,
    context: &Context<'_>,
    plans: [Plan; D],
    colors: [&[u8]; N],
    z32: &[u8],
    s8: &[u8],
) -> Result<(Output<N>, [u8; WORLD_DEPTH_HISTORY_BYTES]), String> {
    let mut history = [0; WORLD_DEPTH_HISTORY_BYTES];
    let output = execute_batch_for_readback(device, context, plans, colors, z32, s8, Some(&mut history))?
        .into_output()?;
    Ok((output, history))
}

/// Replays the checked private attachments and optionally accumulates intermediate depth history
/// in caller-owned scratch. Borrow the final color mappings with `CompletedWorld::planes`.
pub fn execute_batch_for_readback<'d, const N: usize, const D: usize>(
    device: &'d Device,
    context: &Context<'_>,
    plans: [Plan; D],
    colors: [&[u8]; N],
    z32: &[u8],
    s8: &[u8],
    mut history: Option<&mut [u8; WORLD_DEPTH_HISTORY_BYTES]>,
) -> Result<CompletedWorld<'d, N>, String> {
    let Some(first) = plans.first() else {
        return Err("world MRT batch requires an ordered draw".into());
    };
    let stencil_reference = first.request.raster.stencil_reference;
    if plans.iter().any(|plan| {
        plan.profile.color_targets() != N
            || plan.request.raster.stencil_reference != stencil_reference
    }) {
        return Err("world MRT batch requires matching color count and stencil reference".into());
    }

    let colors = NativeWorldColorTargets::upload(device, colors)?;
    let mut depth = NativeDepthStencil::upload(device, z32, s8)?;
    for (index, plan) in plans.into_iter().enumerate() {
        draw_prepared(device, context, plan, &colors, &depth)?;
        if index + 1 < D
            && let Some(history) = history.as_deref_mut()
        {
            depth.record_intermediate_depth_tiles(z32, history)?;
        }
    }
    let output = depth.readback()?;
    if output
        .s8
        .iter()
        .zip(s8)
        .any(|(after, before)| *after != stencil_reference && after != before)
    {
        return Err("world draw wrote a stencil value outside its admitted operations".into());
    }
    Ok(CompletedWorld { colors, depth: output })
}

fn draw_prepared<const N: usize>(
    device: &Device,
    context: &Context<'_>,
    plan: Plan,
    colors: &NativeWorldColorTargets<'_, N>,
    depth: &NativeDepthStencil<'_>,
) -> Result<(), String> {
    let Plan {
        request,
        profile,
        gs_code,
        ps_code,
        gs_texture,
        gs_sampled_textures,
        sampled_textures,
        mut inputs,
    } = plan;
    let mut textures = Vec::with_capacity(1 + gs_sampled_textures.len() + sampled_textures.len());
    if let Some(texture) = &gs_texture {
        let native = match profile {
            WorldShaderPair::IndirectDd03C94d => {
                geometry::ace_grouped::bind_inline_texture(device, texture)
            }
            _ => bind_geometry_texture(device, texture),
        }?;
        set_descriptor(&mut inputs, texture.descriptor_guest_va, native.descriptor)?;
        textures.push(native.buffer);
    }
    for texture in &gs_sampled_textures {
        let native = geometry::gs175d::bind_texture(device, texture)?;
        set_descriptor(&mut inputs, texture.descriptor_va, native.descriptor)?;
        textures.push(native.buffer);
    }
    for texture in &sampled_textures {
        if matches!(
            profile,
            WorldShaderPair::IndirectDd03C94d
                | WorldShaderPair::Indirect907eC94d
                | WorldShaderPair::IndirectLayered5A3d
        )
            && texture.descriptor == [0; 8]
            && texture.guest_base == 0
            && texture.bytes.is_empty()
        {
            continue;
        }
        let native = texture.upload()?.bind(device)?;
        set_descriptor(&mut inputs, texture.descriptor_va, native.descriptor)?;
        textures.push(native.buffer);
    }
    let spans: Vec<_> = inputs
        .iter()
        .map(|input| GuestSpan {
            guest_va: input.address,
            bytes: &input.bytes,
            access: Access::ReadOnly,
        })
        .collect();
    let resources = GuestResources::bind_canonical(device, &spans)?;
    let mut read_buffers: Vec<_> = resources.buffers().collect();
    read_buffers.extend(&textures);
    let gs = device.alloc_shader(&gs_code)?;
    let ps = device.alloc_shader(&ps_code)?;
    let draw = NggWorldMrtDraw {
        geometry: &gs,
        pixel: &ps,
        gs_user_data: request.gs_user_data[..12].try_into().unwrap(),
        ps_user_data: request.ps_user_data[..12].try_into().unwrap(),
        inputs: &read_buffers,
        colors,
        depth_stencil: depth,
        point_count: request.arguments[0],
    };
    // The sealed plan checks program bytes, each reachable resource, and the producer's list.
    unsafe {
        gfx::draw_ordered_world(
            device,
            context,
            &draw,
            request.arguments,
            request.raster,
            profile,
        )
    }?;
    Ok(())
}

fn bind_geometry_texture<'d>(
    device: &'d Device,
    texture: &geometry::GeometryTexture,
) -> Result<NativeTexture<'d>, String> {
    let view = TSharp(texture.descriptor);
    if view.base_field() != texture.guest_va {
        return Err("geometry texture source differs from its checked descriptor".into());
    }
    let buffer = device.alloc_initialized(&texture.bytes, DOMAIN_GTT)?;
    if !buffer.va.is_multiple_of(256)
        || buffer
            .va
            .checked_add(texture.bytes.len() as u64)
            .is_none_or(|end| end > GUEST_LIMIT)
    {
        return Err("invalid native linear 1D texture address".into());
    }
    let mut descriptor = view.retargeted(buffer.va, 0).0;
    // GFX10.3 RESOURCE_LEVEL and PERF_MOD for the captured linear 1D layout.
    descriptor[2] |= 1 << 31;
    descriptor[5] = 4 << 20;
    Ok(NativeTexture { buffer, descriptor })
}

fn merge_inputs(mut inputs: Vec<Input>) -> Result<Vec<Input>, String> {
    inputs.sort_unstable_by_key(|input| input.address);
    let mut merged: Vec<Input> = Vec::new();
    for input in inputs {
        let Some(last) = merged
            .last_mut()
            .filter(|last| input.address <= last.address + last.bytes.len() as u64)
        else {
            merged.push(input);
            continue;
        };
        let offset = (input.address - last.address) as usize;
        let overlap = input.bytes.len().min(last.bytes.len() - offset);
        if last.bytes[offset..offset + overlap] != input.bytes[..overlap] {
            return Err(format!(
                "world draw inputs disagree at {:#x}",
                input.address
            ));
        }
        last.bytes.extend_from_slice(&input.bytes[overlap..]);
    }
    Ok(merged)
}

fn descriptor_location(
    inputs: &[Input],
    address: u64,
) -> Result<((usize, usize), [u32; 8]), String> {
    for (index, input) in inputs.iter().enumerate() {
        if let Some(offset) = address
            .checked_sub(input.address)
            .and_then(|offset| usize::try_from(offset).ok())
            && let Some(bytes) = input.bytes.get(offset..offset.saturating_add(32))
        {
            let descriptor = std::array::from_fn(|word| {
                u32::from_le_bytes(bytes[word * 4..(word + 1) * 4].try_into().unwrap())
            });
            return Ok(((index, offset), descriptor));
        }
    }
    Err(format!(
        "world draw texture descriptor at {address:#x} was not captured"
    ))
}

fn set_descriptor(inputs: &mut [Input], address: u64, descriptor: [u32; 8]) -> Result<(), String> {
    let ((index, offset), _) = descriptor_location(inputs, address)?;
    for (target, word) in inputs[index].bytes[offset..offset + 32]
        .chunks_exact_mut(4)
        .zip(descriptor)
    {
        target.copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod a209_publication_tests {
    use super::*;

    #[test]
    fn gs_a209_requires_the_complete_released_compact_span() {
        let mut request = Request {
            arguments: [23, 1, 0, 0],
            published_list: Some(0x10cfd1d400..0x10cfd1d45c),
            gs_user_data: [0; 32],
            ps_user_data: [0; 32],
            raster: WorldMrtRaster { stencil_reference: 0x13, sample_masks: [u32::MAX; 2] },
        };
        request.gs_user_data[10] = 0x18aa_4739;
        assert_eq!(a209_published_list(&request).unwrap(), 0x10cfd1d400..0x10cfd1d45c);
        request.arguments[0] = 3;
        request.gs_user_data[10] = 0x18ab_75ae;
        request.published_list = Some(0x10cfd1cd00..0x10cfd1cd0c);
        assert_eq!(a209_published_list(&request).unwrap(), 0x10cfd1cd00..0x10cfd1cd0c);
        request.arguments[0] = 1;
        request.gs_user_data[10] = 0x38ab_6407;
        request.published_list = Some(0x10cfd1ce40..0x10cfd1ce44);
        assert_eq!(a209_published_list(&request).unwrap(), 0x10cfd1ce40..0x10cfd1ce44);
        request.published_list = Some(0x10cfd1ce40..0x10cfd1ce4c);
        assert!(a209_published_list(&request).is_err());
        request.gs_user_data[10] = 0x78aa_3023;
        request.published_list = Some(0x10cfd1d180..0x10cfd1d18c);
        assert_eq!(a209_published_list(&request).unwrap(), 0x10cfd1d180..0x10cfd1d18c);
        for end in [0x10cfd1d184, 0x10cfd1d188, 0x10cfd1d190] {
            request.published_list = Some(0x10cfd1d180..end);
            assert!(a209_published_list(&request).is_err());
        }
        request.arguments[0] = 23;
        request.gs_user_data[10] = 0x18aa_4739;
        for range in [None, Some(0x10cfd1d400..0x10cfd1d440), Some(0x10cfd1d401..0x10cfd1d45d),
                      Some(0x10cfd1d400..0x10cfd1d460), Some((GUEST_LIMIT-4)..(GUEST_LIMIT+88))] {
            request.published_list = range;
            assert!(a209_published_list(&request).is_err());
        }
    }
}
