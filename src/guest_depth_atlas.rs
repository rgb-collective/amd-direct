//! Authenticated direct point-to-triangle shader bindings for the captured depth atlas.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::guest_indirect_point::{
    BufferView, Capture, RAW_FLAGS, Snapshots, pointer, range, root_window, word, words,
};
use crate::guest_mrt_shader::matches_shader;
use crate::guest_resources::GuestSpan;
use crate::isa::{self, Format, rdna2};
use std::ops::Range;

mod table;
pub use table::{TableBindings, TableMeshInput, TablePlan, TableRequest, prepare_table};

pub const GS_DWORDS: usize = 300;
pub const PS_DWORDS: usize = 12;
pub const SRT_BYTES: usize = 0x38;
pub const MAX_POINTS: u32 = 244;
pub const EXTENDED_GS_DWORDS: usize = 300;
pub const MAX_EXTENDED_POINTS: u32 = 172;
pub const TABLE_GS_DWORDS: usize = 644;
pub const MAX_TABLE_POINTS: u32 = 128;
pub const WEIGHTED_TABLE_GS_DWORDS: usize = 812;
pub const MAX_WEIGHTED_TABLE_POINTS: u32 = 143;
const DEBUG_BRANCH: usize = 0x1f8 / 4;
const MODEL_BYTES: u64 = 64;
const FRAME_OFFSET: u64 = 0x160;
const PACKED_HEADER: usize = 0x7c;
const GS_DIGEST: [u8; 32] = [
    0x4e, 0x19, 0x73, 0x28, 0x92, 0x89, 0x62, 0x03, 0x70, 0x2e, 0x41, 0x9c, 0xbe, 0x4e, 0x14, 0x8c,
    0x50, 0x62, 0xcf, 0xb0, 0x53, 0xbd, 0x83, 0x96, 0x17, 0xfe, 0x0d, 0x16, 0x54, 0x9e, 0xba, 0x89,
];
const EXTENDED_GS_DIGEST: [u8; 32] = [
    0x0a, 0xcc, 0x38, 0x08, 0x56, 0xf5, 0x5f, 0xba, 0x5b, 0x18, 0xe4, 0x34, 0x1a, 0x50, 0xae, 0x32,
    0x01, 0x41, 0xf2, 0x22, 0x21, 0xab, 0xa1, 0xe9, 0xe9, 0xde, 0x9f, 0x81, 0x56, 0x72, 0x6d, 0x2a,
];
const EXTENDED_NATIVE_GS_DIGEST: [u8; 32] = [
    0xb4, 0xeb, 0x8e, 0x17, 0x88, 0x48, 0x7a, 0xc8, 0x80, 0x5d, 0xca, 0x63, 0x8a, 0xe2, 0x7f, 0x58,
    0xd6, 0xaa, 0x68, 0xc7, 0xcf, 0xe9, 0xcf, 0x18, 0x9d, 0x69, 0xe7, 0x32, 0x0b, 0xe0, 0x78, 0xe9,
];
const PS_DIGEST: [u8; 32] = [
    0x33, 0xfa, 0xc6, 0x4f, 0xb2, 0x2f, 0xc5, 0x8f, 0xc2, 0x00, 0x93, 0x4a, 0xa7, 0xd4, 0x82, 0x3f,
    0xfc, 0x94, 0x10, 0x6b, 0x8b, 0x0a, 0x21, 0x02, 0x2d, 0xcb, 0x4d, 0x27, 0xf6, 0x9c, 0xb2, 0x1b,
];
const TABLE_GS_DIGEST: [u8; 32] = [
    0x50, 0x7e, 0x4e, 0xa5, 0xaa, 0xca, 0xa3, 0x62, 0x27, 0x09, 0x5e, 0x84, 0x2e, 0xc8, 0x2b, 0xde,
    0xa9, 0xa1, 0xc0, 0xfd, 0xb4, 0xcd, 0x62, 0x85, 0x56, 0xfa, 0x69, 0x8e, 0x5e, 0xb1, 0xf6, 0xf1,
];
const TABLE_NATIVE_GS_DIGEST: [u8; 32] = [
    0x69, 0x51, 0xd8, 0x67, 0x59, 0x98, 0x0a, 0xb6, 0xb1, 0x40, 0xae, 0x59, 0x70, 0xaa, 0xf8, 0xf4,
    0x96, 0x2f, 0xcc, 0x92, 0xd2, 0xe1, 0x12, 0x43, 0x67, 0x84, 0x56, 0x13, 0x5c, 0x8a, 0x6c, 0xbf,
];
const WEIGHTED_TABLE_GS_DIGEST: [u8; 32] = [
    0x52, 0xb9, 0x68, 0xbe, 0xab, 0xef, 0xdf, 0x34, 0x6f, 0xbc, 0x46, 0xe0, 0x62, 0xa7, 0x62, 0x5f,
    0x8a, 0xe1, 0x37, 0x6a, 0x38, 0x46, 0x8d, 0xca, 0xb5, 0x80, 0x91, 0x32, 0xb1, 0xb3, 0x4c, 0x8c,
];
const WEIGHTED_TABLE_NATIVE_GS_DIGEST: [u8; 32] = [
    0x49, 0x07, 0xe4, 0x6e, 0x1c, 0xcc, 0xd6, 0x39, 0xb9, 0x73, 0x0c, 0x5d, 0x6c, 0x3e, 0x37, 0xa2,
    0x1d, 0x7c, 0x41, 0x3c, 0xe0, 0x9c, 0x34, 0x63, 0xae, 0x66, 0xca, 0x33, 0xda, 0x38, 0xf1, 0x49,
];

struct GeometryProfile {
    dwords: usize,
    digest: [u8; 32],
    retail_dwords: usize,
    debugger_branch: u32,
    native_shape: (usize, u32, usize, usize),
}

const ATLAS_GEOMETRY: GeometryProfile = GeometryProfile {
    dwords: GS_DWORDS,
    digest: GS_DIGEST,
    retail_dwords: 0x430 / 4,
    debugger_branch: 0xbf97_008d,
    native_shape: (348, 9, 24, 8),
};

// GS703E moves the packed pointer and list selector inputs two SGPRs later.
const EXTENDED_ATLAS_GEOMETRY: GeometryProfile = GeometryProfile {
    dwords: EXTENDED_GS_DWORDS,
    digest: EXTENDED_GS_DIGEST,
    ..ATLAS_GEOMETRY
};

const TABLE_GEOMETRY: GeometryProfile = GeometryProfile {
    dwords: TABLE_GS_DWORDS,
    digest: TABLE_GS_DIGEST,
    retail_dwords: 0x990 / 4,
    debugger_branch: 0xbf97_01e5,
    native_shape: (820, 43, 70, 19),
};

const WEIGHTED_TABLE_GEOMETRY: GeometryProfile = GeometryProfile {
    dwords: WEIGHTED_TABLE_GS_DWORDS,
    digest: WEIGHTED_TABLE_GS_DIGEST,
    retail_dwords: 0xc30 / 4,
    debugger_branch: 0xbf97_028d,
    native_shape: (1116, 43, 106, 23),
};

#[derive(Clone, Copy)]
pub struct Request {
    /// The caller verifies point list, one instance, and zero starting vertex and instance.
    pub vertex_count: u32,
    pub gs_user_data: [u32; 9],
}

struct Shaders {
    geometry: rdna2::Lowered,
    pixel: rdna2::Lowered,
}

fn lower(gs: &[u32], ps: &[u32]) -> Result<Shaders, String> {
    lower_with_geometry(gs, ps, &ATLAS_GEOMETRY)
}

fn lower_extended(gs: &[u32], ps: &[u32]) -> Result<Shaders, String> {
    let shaders = lower_with_geometry(gs, ps, &EXTENDED_ATLAS_GEOMETRY)?;
    if !matches_shader(
        &shaders.geometry.code,
        EXTENDED_ATLAS_GEOMETRY.native_shape.0,
        EXTENDED_NATIVE_GS_DIGEST,
    ) || !shaders.geometry.islands.is_empty()
    {
        return Err("GS703E differs from its authenticated native program".into());
    }
    Ok(shaders)
}

/// Authenticates a table-backed depth-atlas pair and lowers its retail path.
/// Shader authentication alone does not establish the draw's read closure.
pub fn lower_table_shaders(gs: &[u32], ps: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let (profile, native_digest) = match gs.len() {
        TABLE_GS_DWORDS => (&TABLE_GEOMETRY, TABLE_NATIVE_GS_DIGEST),
        WEIGHTED_TABLE_GS_DWORDS => (&WEIGHTED_TABLE_GEOMETRY, WEIGHTED_TABLE_NATIVE_GS_DIGEST),
        _ => return Err("depth atlas programs differ from the authenticated GS/PS pair".into()),
    };
    let shaders = lower_with_geometry(gs, ps, profile)?;
    if !matches_shader(
        &shaders.geometry.code,
        profile.native_shape.0,
        native_digest,
    ) || !shaders.geometry.islands.is_empty()
    {
        return Err(
            "table-backed depth atlas differs from its authenticated native program".into(),
        );
    }
    Ok((shaders.geometry.code, shaders.pixel.code))
}

fn lower_with_geometry(
    gs: &[u32],
    ps: &[u32],
    profile: &GeometryProfile,
) -> Result<Shaders, String> {
    if !matches_shader(gs, profile.dwords, profile.digest)
        || !matches_shader(ps, PS_DWORDS, PS_DIGEST)
    {
        return Err("depth atlas programs differ from the authenticated GS/PS pair".into());
    }
    let prefix = &gs[..profile.retail_dwords];
    let (instructions, error) = isa::decode(prefix);
    if error.is_some()
        || prefix.last() != Some(&0xbf81_0000)
        || !instructions
            .iter()
            .any(|(offset, _)| *offset == DEBUG_BRANCH)
        || prefix[DEBUG_BRANCH] != profile.debugger_branch
        || DEBUG_BRANCH + 1 + (profile.debugger_branch & 0xffff) as usize != profile.retail_dwords
    {
        return Err("depth atlas debugger branch no longer targets the separate tail".into());
    }
    for (offset, instruction) in instructions {
        if offset == DEBUG_BRANCH {
            continue;
        }
        match (instruction.format, instruction.op) {
            (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x08) => {
                let target = offset as isize + 1 + prefix[offset] as i16 as isize;
                if target <= offset as isize || target >= profile.retail_dwords as isize {
                    return Err("depth atlas GS branch escapes the retail prefix".into());
                }
            }
            (Format::Sopp, 0x01) if offset + 1 == profile.retail_dwords => {}
            (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
            (Format::Sopp, _)
            | (Format::Sop1, 0x1f..=0x22)
            | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                return Err("depth atlas GS has unexpected retail control flow".into());
            }
            _ => {}
        }
    }
    // Only CDBG_SYS enters the original shader's external-debugger code.
    let mut retail = prefix.to_vec();
    retail[DEBUG_BRANCH] = 0xbf80_0000;
    let geometry = rdna2::lower(&retail)?;
    rdna2::verify(&retail, &geometry)?;
    let pixel = rdna2::lower(ps)?;
    rdna2::verify(ps, &pixel)?;
    if (
        geometry.code.len(),
        geometry.vgprs,
        geometry.mads,
        geometry.branches,
    ) != profile.native_shape
        || (pixel.code.len(), pixel.vgprs) != (28, 4)
        || [&geometry, &pixel]
            .iter()
            .any(|program| program.pc_relocs != 0 || program.image_sample_adjustments != 0)
    {
        return Err("depth atlas shader lowering differs from its checked native program".into());
    }
    Ok(Shaders { geometry, pixel })
}

struct Storage {
    mesh: Range<u64>,
    object: Range<u64>,
    frame: Range<u64>,
    packed: Range<u64>,
}

pub struct Plan {
    points: u32,
    shaders: Shaders,
    storage: Storage,
    captures: Vec<Capture>,
}

pub struct Bindings<'d> {
    pub geometry: Buffer<'d>,
    pub pixel: Buffer<'d>,
    pub gs_user_data: [u32; 9],
    pub ps_user_data: [u32; 2],
    root: Buffer<'d>,
    mesh: Buffer<'d>,
    object: Buffer<'d>,
    frame: Buffer<'d>,
    packed: Buffer<'d>,
}

impl<'d> Bindings<'d> {
    pub fn inputs(&self) -> [&Buffer<'d>; 5] {
        [
            &self.root,
            &self.mesh,
            &self.object,
            &self.frame,
            &self.packed,
        ]
    }
}

fn finite_bound(value: f64) -> Result<f64, String> {
    if value.is_finite() && value <= f64::from(f32::MAX) / 32.0 {
        Ok(value)
    } else {
        Err("depth atlas position or transform can overflow".into())
    }
}

fn magnitude(bytes: &[u8], offset: usize) -> f64 {
    f64::from(f32::from_bits(word(bytes, offset))).abs()
}

fn matrix_bound(matrix: &[u8], input: f64) -> Result<f64, String> {
    let mut maximum: f64 = 0.0;
    for row in 0..4 {
        let xyz = (0..3).try_fold(0.0, |sum, column| {
            Ok::<_, String>(sum + finite_bound(magnitude(matrix, (row + 4 * column) * 4))?)
        })?;
        let translation = finite_bound(magnitude(matrix, (row + 12) * 4))?;
        maximum = maximum.max(finite_bound(xyz * input + translation)?);
    }
    Ok(maximum)
}

fn packed_shape(packed: &[u8], object: &[u8], frame: &[u8]) -> Result<(u64, u64), String> {
    if packed.len() < PACKED_HEADER || word(packed, 0x6c) > 2 {
        return Err(
            "depth atlas packed vertex header or axis mode differs from the profile".into(),
        );
    }
    let control = word(packed, 0);
    let start = u64::from((control >> 7) & !3);
    let stride = u64::from((control >> 3) & 60);
    if start < PACKED_HEADER as u64 || stride < 8 || start + 8 > packed.len() as u64 {
        return Err("depth atlas packed vertex stride or base is out of range".into());
    }
    let mut position: f64 = 0.0;
    for (min, scale, maximum) in [
        (0x60, 0x70, 0xff_ffff),
        (0x64, 0x74, 0xff_ffff),
        (0x68, 0x78, 0xffff),
    ] {
        let limit = magnitude(packed, min) + magnitude(packed, scale) * f64::from(maximum);
        position = position.max(finite_bound(limit)?);
    }
    matrix_bound(frame, matrix_bound(object, position)?)?;
    Ok((start, stride))
}

fn check_mesh(
    mesh: &[u8],
    points: u32,
    packed_bytes: u64,
    start: u64,
    stride: u64,
) -> Result<(), String> {
    if mesh.len() < 12 {
        return Err("depth atlas mesh header is incomplete".into());
    }
    let clusters = word(mesh, 0) & 0x1_ffff;
    let primitives = u64::from(word(mesh, 4));
    let first_primitive = 12 + u64::from(clusters) * 16;
    let first_index = first_primitive + primitives * 4;
    if clusters == 0 || first_index > (mesh.len() as u64).min(0x7fff_fffc) {
        return Err("depth atlas mesh section table exceeds the backing".into());
    }
    // The GS clamps any direct v5 beyond cluster_count back to cluster 0.
    for id in 0..points.min(clusters) as usize {
        let h0 = word(mesh, 12 + id * 16);
        let h1 = word(mesh, 16 + id * 16);
        let triangle_count = u64::from(((h0 >> 7) & 127) + 1);
        let vertex_count = (h0 & 127) + 1;
        let triangle = u64::from((h1 >> 16) | ((h0 << 1) & 0x1_0000));
        if triangle + triangle_count > primitives {
            return Err("depth atlas mesh cluster exceeds its primitive table".into());
        }
        for index in triangle..triangle + triangle_count {
            let encoded = word(mesh, (first_primitive + index * 4) as usize);
            if [0, 7, 14]
                .into_iter()
                .any(|shift| ((encoded >> shift) & 127) >= vertex_count)
            {
                return Err("depth atlas triangle addresses a vertex outside its cluster".into());
            }
        }
        let index = u64::from((h1 & 0xffff) | ((h0 << 2) & 0x1_0000));
        let begin = first_index + index * 2;
        let end = begin + u64::from(vertex_count) * 2;
        if end.next_multiple_of(4) > (mesh.len() as u64).min(0x8000_0000) {
            return Err("depth atlas aligned U16 vertex index load exceeds the mesh".into());
        }
        for bytes in mesh[begin as usize..end as usize].chunks_exact(2) {
            let vertex = u64::from(u16::from_le_bytes(bytes.try_into().unwrap()));
            if start + stride * vertex + 8 > packed_bytes {
                return Err("depth atlas XYZ fetch exceeds its packed stream".into());
            }
        }
    }
    Ok(())
}

/// Resolves the complete shader read closure from a single immutable ordered state.
pub fn plan(
    request: &Request,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    plan_with_mesh_check(request, || lower(gs, ps), read, check_mesh)
}

/// Resolves ordered storage and delegates the mesh table proof to the Radeon kernel.
///
/// # Safety
/// `check` must validate every triangle, aligned index load and packed vertex
/// access reached by the authenticated shader using the given immutable mesh.
pub unsafe fn plan_with_gpu_mesh_check(
    request: &Request,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check: impl FnOnce(&[u8], u32, u64, u64, u64) -> Result<(), String>,
) -> Result<Plan, String> {
    plan_with_mesh_check(request, || lower(gs, ps), read, check)
}

/// Resolves ordered storage for the direct eleven-user-word GS703E/FEB8 pair.
/// The resulting plan binds the root and packed data in the same compact slots as the
/// D1FD plan. The draw caller places the packed data in the native GS words 8 and 9.
///
/// # Safety
/// `check` must validate every triangle, aligned index load and packed vertex
/// access reached by the authenticated shader using the given immutable mesh.
pub unsafe fn plan_extended_with_gpu_mesh_check(
    request: &TableRequest,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check: impl FnOnce(&[u8], u32, u64, u64, u64) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.vertex_count > MAX_EXTENDED_POINTS {
        return Err("GS703E depth atlas point count exceeds the checked profile".into());
    }
    let [_, _, _, _, l0, l1, _, _, v0, v1, selector] = request.gs_user_data;
    let direct = Request {
        vertex_count: request.vertex_count,
        gs_user_data: [0, 0, 0, 0, l0, l1, v0, v1, selector],
    };
    plan_with_mesh_check(&direct, || lower_extended(gs, ps), read, check)
}

fn plan_with_mesh_check(
    request: &Request,
    lower_shaders: impl FnOnce() -> Result<Shaders, String>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check: impl FnOnce(&[u8], u32, u64, u64, u64) -> Result<(), String>,
) -> Result<Plan, String> {
    if !(1..=MAX_POINTS).contains(&request.vertex_count) || request.gs_user_data[8] != 0 {
        return Err("depth atlas GS requires a bounded direct point launch with no list".into());
    }
    let shaders = lower_shaders()?;
    let [_, _, _, _, l0, l1, v0, v1, _] = request.gs_user_data;
    let mut snapshots = Snapshots::new(read);
    let root = snapshots.read(
        range(pointer([l0, l1])?, SRT_BYTES as u64, 8)?,
        "depth atlas SRT",
    )?;
    let root = snapshots.bytes(root);
    let mesh = BufferView::check(
        words(&root[0x10..]),
        1,
        RAW_FLAGS,
        None,
        4,
        "depth atlas mesh",
    )?;
    let object = BufferView::check(
        words(&root[0x20..]),
        1,
        RAW_FLAGS,
        None,
        16,
        "depth atlas object matrix",
    )?;
    let frame_base = pointer(words(&root[0x30..]))?;
    let packed_address = (u64::from(v0) << 4) | (u64::from(v1 & 0xfff) << 36);
    let packed_bytes = u64::from(v1 >> 12) * 16;
    let storage = Storage {
        mesh: mesh.window(0, mesh.bytes, 4)?,
        object: object.window(0, MODEL_BYTES, 16)?,
        frame: root_window(frame_base, FRAME_OFFSET, MODEL_BYTES, 16)?,
        packed: range(packed_address, packed_bytes, 16)?,
    };
    let mesh = snapshots.read(storage.mesh.clone(), "depth atlas mesh")?;
    let object = snapshots.read(storage.object.clone(), "depth atlas object matrix")?;
    let frame = snapshots.read(storage.frame.clone(), "depth atlas scene matrix")?;
    let packed = snapshots.read(storage.packed.clone(), "depth atlas packed vertices")?;
    let (start, stride) = packed_shape(
        snapshots.bytes(packed),
        snapshots.bytes(object),
        snapshots.bytes(frame),
    )?;
    check(
        snapshots.bytes(mesh),
        request.vertex_count,
        packed_bytes,
        start,
        stride,
    )?;
    Ok(Plan {
        points: request.vertex_count,
        shaders,
        storage,
        captures: snapshots.into_coalesced(),
    })
}

impl Plan {
    pub fn vertex_count(&self) -> u32 {
        self.points
    }

    pub fn inputs(&self) -> impl Iterator<Item = GuestSpan<'_>> {
        self.captures.iter().map(Capture::span)
    }

    fn bytes(&self, range: &Range<u64>) -> &[u8] {
        let data = self
            .captures
            .iter()
            .find(|span| span.range.start <= range.start && range.end <= span.range.end)
            .expect("validated depth atlas capture contains its binding");
        &data.bytes
            [(range.start - data.range.start) as usize..(range.end - data.range.start) as usize]
    }

    /// Stages only private memory and rewrites every shader-visible address. The caller
    /// retains the shader BOs, all `inputs()`, and its depth attachment through the fence.
    pub fn bind<'d>(&self, device: &'d Device) -> Result<Bindings<'d>, String> {
        let mesh = buffer(device, self.bytes(&self.storage.mesh))?;
        let object = buffer(device, self.bytes(&self.storage.object))?;
        let mut frame_data = [0; FRAME_OFFSET as usize + MODEL_BYTES as usize];
        frame_data[FRAME_OFFSET as usize..].copy_from_slice(self.bytes(&self.storage.frame));
        let frame = buffer(device, &frame_data)?;
        let packed_slice = self.bytes(&self.storage.packed);
        let packed = buffer(device, packed_slice)?;
        let root_data = root_bytes(
            mesh.va,
            (self.storage.mesh.end - self.storage.mesh.start) as u32,
            object.va,
            frame.va,
        );
        let root = buffer(device, &root_data)?;
        let gs_user_data = stage_users(root.va, packed.va, packed_slice.len())?;
        let geometry = device.alloc_shader(&self.shaders.geometry.code)?;
        let pixel = device.alloc_shader(&self.shaders.pixel.code)?;
        Ok(Bindings {
            geometry,
            pixel,
            gs_user_data,
            ps_user_data: [0; 2],
            root,
            mesh,
            object,
            frame,
            packed,
        })
    }
}

fn buffer<'d>(device: &'d Device, bytes: &[u8]) -> Result<Buffer<'d>, String> {
    let buffer = device.alloc_initialized(bytes, DOMAIN_GTT)?;
    range(buffer.va, buffer.size, 16)?;
    Ok(buffer)
}

fn put_words(bytes: &mut [u8], values: &[u32]) {
    for (slot, word) in bytes.chunks_exact_mut(4).zip(values) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

fn root_bytes(mesh: u64, mesh_bytes: u32, object: u64, frame: u64) -> [u8; SRT_BYTES] {
    let mut root = [0; SRT_BYTES];
    let descriptor = |va: u64, size| [va as u32, (va >> 32) as u32 | (1 << 16), size, RAW_FLAGS];
    put_words(&mut root[0x10..], &descriptor(mesh, mesh_bytes));
    put_words(&mut root[0x20..], &descriptor(object, MODEL_BYTES as u32));
    put_words(&mut root[0x30..], &[frame as u32, (frame >> 32) as u32]);
    root
}

fn stage_users(root: u64, packed: u64, packed_bytes: usize) -> Result<[u32; 9], String> {
    if !packed_bytes.is_multiple_of(16) || packed_bytes > 0xfffff0 {
        return Err(
            "depth atlas packed vertex length cannot be encoded in the GS SGPR pair".into(),
        );
    }
    Ok([
        0,
        0,
        0,
        0,
        root as u32,
        (root >> 32) as u32,
        (packed >> 4) as u32,
        ((packed >> 36) as u32) | ((packed_bytes as u32) << 8),
        0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_clusters_check_primitives_and_aligned_global_indices() {
        // One three-vertex cluster, one triangle, and its three u16 global indices.
        let mut mesh = [0; 40];
        put_words(&mut mesh, &[1, 1, 0, 2, 0, 0, 0, 0x8080, 0x0001_0000, 2]);
        assert!(check_mesh(&mesh, MAX_POINTS, 152, 128, 8).is_ok());
        assert!(check_mesh(&mesh[..38], 1, 152, 128, 8).is_err());
        assert!(check_mesh(&mesh, 1, 151, 128, 8).is_err());
        put_words(&mut mesh[28..], &[3 << 14 | 1 << 7]);
        assert!(check_mesh(&mesh, 1, 152, 128, 8).is_err());
    }

    #[test]
    fn rebase_reconstructs_native_pointers_and_checks_finite_position() {
        let address = 0x0800_5cb5_e780;
        let users = stage_users(0x0010_4ba4_0bb0, address, 0x1260).unwrap();
        assert_eq!(
            users,
            [0, 0, 0, 0, 0x4ba40bb0, 0x10, 0x05cb5e78, 0x00126080, 0]
        );
        assert!(stage_users(address, address, 0x1261).is_err());
        assert!(stage_users(address, address, 0x0100_0000).is_err());
        let root = root_bytes(address, 784, address + 0x2000, address + 0x3000);
        for (offset, size, base) in [(0x10, 784, address), (0x20, 64, address + 0x2000)] {
            let view = BufferView::check(
                words(&root[offset..]),
                1,
                RAW_FLAGS,
                Some(size),
                16,
                "test binding",
            )
            .unwrap();
            assert_eq!(view.address, base);
        }
        assert_eq!(pointer(words(&root[0x30..])).unwrap(), address + 0x3000);
        let mut packed = [0; 136];
        put_words(&mut packed, &[(128 << 7) | (8 << 3)]);
        let mut matrix = [0; 64];
        assert_eq!(packed_shape(&packed, &matrix, &matrix).unwrap(), (128, 8));
        put_words(&mut matrix[60..], &[f32::NAN.to_bits()]);
        assert!(packed_shape(&packed, &matrix, &matrix).is_err());
    }
}
