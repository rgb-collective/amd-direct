//! Ordered replay of authenticated indexed world draws.

use super::{Input, Output, descriptor_location, merge_inputs, set_descriptor};
use crate::{
    amdgpu::{Context, DOMAIN_GTT, Device},
    gfx::{
        IndexedWorldProfile, NativeDepthStencil, NativeWorldColorTargets, NggIndexedWorldDraw,
        draw_ngg_indexed_world,
    },
    guest_indexed_world_geometry::{
        self as geometry, GeometryPlan, ReadKind, Selection, SelectionInput,
    },
    guest_indexed_world_pixel::{Ps390ePlan, Ps390eReadKind, prepare_ps390e, prepare_psb591},
    guest_indexed_world_shader::lower_indexed_world_single_sample,
    guest_resources::{Access, GuestResources, GuestSpan},
};

pub fn profile_for_draw(arguments: [u32; 5]) -> Option<IndexedWorldProfile> {
    match arguments {
        [6, 3, 0, 0, 0] => Some(IndexedWorldProfile::Gs7756Ps390e),
        [48, 3, 0, 0, 0] => Some(IndexedWorldProfile::Gs2897PsB591),
        _ => None,
    }
}

pub struct Request {
    pub arguments: [u32; 5],
    pub gs_user: [u32; 8],
    pub ps_user: [u32; 8],
}

pub struct Plan {
    request: Request,
    profile: IndexedWorldProfile,
    indices: Vec<u8>,
    gs_code: Vec<u32>,
    ps_code: Vec<u32>,
    geometry: GeometryPlan,
    pixel: Ps390ePlan,
}

/// The caller supplies the checked single-sample raster and reloads the current
/// ACE-authored remap through ReadKind::RetiredRemap.
pub fn prepare(
    request: Request,
    gs: &[u32],
    ps: &[u32],
    indices: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: impl FnOnce(SelectionInput<'_>) -> Result<Selection, String>,
) -> Result<Plan, String> {
    if request.gs_user[..6] != request.ps_user[..6] {
        return Err("indexed world shader resource roots differ".into());
    }
    let profile = profile_for_draw(request.arguments).ok_or("unsupported indexed world launch")?;
    let (gs_lower, ps_lower) = lower_indexed_world_single_sample(profile, gs, ps)?;
    let raw_gs: Vec<_> = gs.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut material_input = None;
    let select_geometry = |inputs: SelectionInput<'_>| {
        material_input = Some((inputs.draw_constants.to_vec(), inputs.texture_records));
        select(inputs)
    };
    let geometry = match profile {
        IndexedWorldProfile::Gs7756Ps390e => geometry::prepare_7756(
            &raw_gs,
            request.gs_user,
            request.arguments,
            indices,
            &mut read,
            select_geometry,
        ),
        IndexedWorldProfile::Gs2897PsB591 => geometry::prepare_2897(
            &raw_gs,
            request.gs_user,
            request.arguments,
            indices,
            &mut read,
            select_geometry,
        ),
    }?;
    let (original_constants, original_table_count) =
        material_input.ok_or("indexed world geometry skipped material table selection")?;
    let read_pixel = |kind, address, destination: &mut [u8]| {
        let kind = match kind {
            Ps390eReadKind::Ordinary => ReadKind::Immutable,
            Ps390eReadKind::SampledImage => ReadKind::Image,
        };
        read(kind, address, destination)
    };
    let select_pixel = |constants: &[u8; 0x44], table_count| {
        if constants.as_slice() != original_constants || table_count != original_table_count {
            return Err("indexed world material table changed during staging".into());
        }
        Ok(geometry.pixel_slots)
    };
    let pixel = match profile {
        IndexedWorldProfile::Gs7756Ps390e => {
            prepare_ps390e(ps, &request.ps_user, read_pixel, select_pixel)
        }
        IndexedWorldProfile::Gs2897PsB591 => {
            prepare_psb591(ps, &request.ps_user, read_pixel, select_pixel)
        }
    }?;
    Ok(Plan {
        request,
        profile,
        indices: indices.to_vec(),
        gs_code: gs_lower.code,
        ps_code: ps_lower.code,
        geometry,
        pixel,
    })
}

pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: Plan,
    initial_colors: [&[u8]; 3],
    z32: &[u8],
    s8: &[u8],
) -> Result<Output<3>, String> {
    let Plan {
        request,
        profile,
        indices,
        gs_code,
        ps_code,
        geometry,
        pixel,
    } = plan;
    let mut inputs = merge_inputs(
        geometry
            .inputs()
            .map(|(address, bytes)| Input {
                address,
                bytes: bytes.to_vec(),
            })
            .chain(pixel.inputs().iter().map(|(address, bytes)| Input {
                address: *address,
                bytes: bytes.clone(),
            }))
            .collect(),
    )?;
    for image in &geometry.images {
        let (_, original) = descriptor_location(&inputs, image.descriptor_va)?;
        if original != image.descriptor.0 {
            return Err("indexed world geometry descriptor changed in the merged snapshot".into());
        }
        set_descriptor(
            &mut inputs,
            image.descriptor_va,
            image.native_descriptor().0,
        )?;
    }
    let mut textures = Vec::with_capacity(pixel.textures().len());
    for image in pixel.textures() {
        let (_, original) = descriptor_location(&inputs, image.descriptor_va())?;
        if original != image.descriptor().0 {
            return Err("indexed world pixel descriptor changed in the merged snapshot".into());
        }
        let native = image.upload()?.bind(device)?;
        set_descriptor(&mut inputs, image.descriptor_va(), native.descriptor)?;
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
    // These original S4KB volume images stay in the guest-address mapping.
    let resources = GuestResources::bind_canonical_with_budget(device, &spans, 16 << 20, 17 << 20)?;
    let read_buffers: Vec<_> = resources.buffers().chain(&textures).collect();
    let gs = device.alloc_shader(&gs_code)?;
    let ps = device.alloc_shader(&ps_code)?;
    let index = device.alloc_initialized(&indices, DOMAIN_GTT)?;
    let mut colors = NativeWorldColorTargets::upload(device, initial_colors)?;
    let mut depth = NativeDepthStencil::upload(device, z32, s8)?;
    let draw = NggIndexedWorldDraw {
        geometry: &gs,
        pixel: &ps,
        gs_sgprs: request.gs_user,
        ps_sgprs: request.ps_user,
        inputs: &read_buffers,
        index: &index,
        arguments: request.arguments,
        colors: &colors,
        depth_stencil: &depth,
    };
    // Preparation authenticated the code and captured every reached input;
    // the draw consumes only these immutable bindings and private targets.
    unsafe { draw_ngg_indexed_world(device, context, &draw, profile)? };
    let depth = depth.readback()?;
    if depth
        .s8
        .iter()
        .zip(s8)
        .any(|(after, before)| *after != 3 && after != before)
    {
        return Err("indexed world draw produced a stencil reference outside its raster".into());
    }
    Ok(Output {
        colors: colors.readback()?,
        z32: depth.z32,
        s8: depth.s8,
    })
}
