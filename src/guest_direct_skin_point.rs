//! Ordered resource proof for the captured A0f7 skinned depth draws.

use crate::{
    amdgpu::{Context, Device},
    gfx::{self, NativeDepthStencil, NggDirectSkinDepthMesh},
    guest_indirect_point::{
        BufferView, Capture, RAW_FLAGS, Snapshots, pointer, range, root_window, word, words,
    },
    guest_indirect_point_shader::{self, LoweredDirectSkinPoint, PixelProfile},
    guest_resources::{GuestResources, GuestSpan, MAX_SPANS},
};
use std::collections::{BTreeMap, BTreeSet};

const BONE_BYTES: u32 = 48;
const BONE_FLAGS: u32 = 0x5204;
const F32_BOUND: f64 = (f32::MAX as f64) / 32.0;

#[derive(Clone, Copy)]
pub struct Request {
    pub vertex_count: u32,
    pub gs_user_data: [u32; 10],
    pub ps_user_data: [u32; 2],
}

pub struct Plan {
    request: Request,
    shaders: LoweredDirectSkinPoint,
    inputs: Vec<Capture>,
}

impl Plan {
    pub fn inputs(&self) -> impl Iterator<Item = GuestSpan<'_>> {
        self.inputs.iter().map(Capture::span)
    }
}

fn mesh_vertices<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    snapshots: &mut Snapshots<F>,
    mesh: &BufferView,
    point_count: u32,
) -> Result<BTreeSet<u16>, String> {
    let header = snapshots.read(mesh.window(0, 8, 4)?, "direct skin mesh header")?;
    let header = snapshots.bytes(header);
    let cluster_count = word(header, 0) & 0x1_ffff;
    let primitive_count = u64::from(word(header, 4));
    let primitives_base = 12 + u64::from(cluster_count) * 16;
    let indices_base = primitives_base + primitive_count * 4;
    if cluster_count == 0 || indices_base > mesh.bytes || indices_base > 0x7fff_fffc {
        return Err("invalid direct skin mesh section table".into());
    }
    // The GS selects v5 and sends points past cluster_count back to cluster zero.
    // Snapshot the selected descriptor prefix together, including the gaps between records.
    let clusters = point_count.min(cluster_count);
    let descriptors = snapshots.read(
        mesh.window(12, 16 * (u64::from(clusters) - 1) + 8, 4)?,
        "direct skin cluster descriptors",
    )?;
    let mut vertices = BTreeSet::new();
    for cluster in 0..clusters {
        let offset = cluster as usize * 16;
        let [h0, h1] = words(&snapshots.bytes(descriptors)[offset..offset + 8]);
        let num_vertices = (h0 & 127) + 1;
        let num_primitives = u64::from(((h0 >> 7) & 127) + 1);
        let first_primitive = u64::from((h1 >> 16) | ((h0 << 1) & 0x1_0000));
        if first_primitive + num_primitives > primitive_count {
            return Err("direct skin cluster primitives exceed its mesh section".into());
        }
        let primitives = snapshots.read(
            mesh.window(primitives_base + first_primitive * 4, num_primitives * 4, 4)?,
            "direct skin cluster primitives",
        )?;
        if snapshots.bytes(primitives).chunks_exact(4).any(|bytes| {
            let indices = word(bytes, 0);
            [0, 7, 14]
                .into_iter()
                .any(|shift| ((indices >> shift) & 127) >= num_vertices)
        }) {
            return Err("direct skin cluster primitive references an invalid local vertex".into());
        }

        let first_index = u64::from((h1 & 0xffff) | ((h0 << 2) & 0x1_0000));
        let first = indices_base + first_index * 2;
        let end = first + u64::from(num_vertices) * 2;
        let aligned_start = first & !3;
        let aligned_end = end.next_multiple_of(4);
        // The shader masks offsets for aligned DWORD reads, then picks the proper U16.
        if aligned_end > 0x8000_0000 {
            return Err("direct skin cluster index exceeds the shader address mask".into());
        }
        let packed = snapshots.read(
            mesh.window(aligned_start, aligned_end - aligned_start, 4)?,
            "direct skin cluster indices",
        )?;
        vertices.extend(
            snapshots.bytes(packed)
                [(first - aligned_start) as usize..(end - aligned_start) as usize]
                .chunks_exact(2)
                .map(|raw| u16::from_le_bytes(raw.try_into().unwrap())),
        );
    }
    Ok(vertices)
}

struct PackedStream {
    start: usize,
    stride: usize,
    bytes: usize,
}

impl PackedStream {
    fn new(control: u32, bytes: usize) -> Result<Self, String> {
        let start = ((control >> 7) & !3) as usize;
        let stride = ((control >> 3) & 60) as usize;
        if start < 0x7c || stride < bytes {
            return Err("direct skin packed stream start or stride differs from the format".into());
        }
        Ok(Self {
            start,
            stride,
            bytes,
        })
    }

    fn vertex<'a>(&self, packed: &'a [u8], index: u16) -> Result<&'a [u8], String> {
        let start = self.start + self.stride * index as usize;
        packed.get(start..start + self.bytes).ok_or_else(|| {
            format!("packed vertex {index} reads outside the direct skin allocation")
        })
    }
}

fn finite_bound(value: f64) -> Result<f64, String> {
    if !value.is_finite() || value > F32_BOUND {
        return Err("direct skin position or transform intermediate can overflow".into());
    }
    Ok(value)
}

fn magnitude(bits: u32) -> f64 {
    f64::from(f32::from_bits(bits)).abs()
}

// The sums below bound individual split MADs even with cancellation. The
// margin leaves room for all floating-point roundings in the shader.
fn max_coefficient(bytes: &[u8]) -> Result<f64, String> {
    bytes.chunks_exact(4).try_fold(0.0_f64, |largest, raw| {
        Ok(largest.max(finite_bound(magnitude(word(raw, 0)))?))
    })
}

fn position_bound(packed: &[u8]) -> Result<f64, String> {
    if word(packed, 0x6c) > 2 {
        return Err("direct skin packed position axis mode differs from capture".into());
    }
    [
        (0x60, 0x70, 0xff_ffff),
        (0x64, 0x74, 0xff_ffff),
        (0x68, 0x78, 0xffff),
    ]
    .into_iter()
    .try_fold(0.0_f64, |largest, (min, scale, quantized)| {
        let limit =
            magnitude(word(packed, min)) + magnitude(word(packed, scale)) * f64::from(quantized);
        Ok(largest.max(finite_bound(limit)?))
    })
}

/// Reads the exact direct-skin footprint from one immutable, ordered guest memory state.
/// The returned plan owns its inputs and can only be constructed after the shader and
/// all nested table reads have been validated.
pub fn plan(
    request: &Request,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let shaders = guest_indirect_point_shader::lower_direct_skin(gs, ps)?;
    gfx::check_direct_skin_point_count(request.vertex_count, shaders.pixel_profile)?;
    if shaders.pixel_profile == PixelProfile::Procedural && request.ps_user_data != [0; 2] {
        return Err("direct skin procedural PS has no user data".into());
    }
    let mut snapshots = Snapshots::new(read);
    let [_, _, gs2, gs3, gs4, gs5, _, _, gs8, gs9] = request.gs_user_data;
    let srt = snapshots.read(range(pointer([gs4, gs5])?, 0x58, 4)?, "direct skin SRT")?;
    let srt: [u8; 0x58] = snapshots.bytes(srt).try_into().unwrap();
    let bias = BufferView::check(words(&srt), 1, RAW_FLAGS, Some(128), 4, "bone index bias")?;
    let bias = snapshots.read(bias.window(0x30, 4, 4)?, "direct skin joint bias DWORD")?;
    let bias = word(snapshots.bytes(bias), 0);
    let mesh = BufferView::check(words(&srt[0x20..]), 1, RAW_FLAGS, None, 4, "mesh")?;
    let object = BufferView::check(
        words(&srt[0x40..]),
        1,
        RAW_FLAGS,
        Some(128),
        16,
        "object matrix",
    )?;
    let object = snapshots.read(object.window(0, 64, 16)?, "direct skin object matrix")?;
    let object = max_coefficient(snapshots.bytes(object))?;
    let scene = snapshots.read(
        root_window(pointer(words(&srt[0x50..]))?, 0x160, 64, 16)?,
        "direct skin frame matrix",
    )?;
    let scene = max_coefficient(snapshots.bytes(scene))?;
    let bone_vsharp = snapshots.read(
        root_window(pointer([gs2, gs3])?, 0x50, 16, 4)?,
        "direct skin bone V#",
    )?;
    let bones = BufferView::check(
        words(snapshots.bytes(bone_vsharp)),
        BONE_BYTES,
        BONE_FLAGS,
        None,
        16,
        "bone table",
    )?;
    let vertices = mesh_vertices(&mut snapshots, &mesh, request.vertex_count)?;
    let packed_address = (u64::from(gs8) << 4) | (u64::from(gs9 & 0xfff) << 36);
    let packed_bytes = u64::from(gs9 >> 12) * 16;
    if packed_bytes < 0x7c {
        return Err("direct skin packed vertex controls are incomplete".into());
    }
    let packed = snapshots.read(
        range(packed_address, packed_bytes, 16)?,
        "direct skin packed vertices",
    )?;
    let packed = snapshots.bytes(packed);
    let position = PackedStream::new(word(packed, 0), 8)?;
    let weight = PackedStream::new(word(packed, 0x18), 4)?;
    let joint_control = word(packed, 0x20);
    // This is the measured MTBUF 8_8_8_8_UINT branch. The alternate raw
    // DWORDx4 encoding remains outside the admitted snapshot profile.
    if joint_control & 15 != 5 {
        return Err("direct skin requires the measured packed U8 joint indices".into());
    }
    let indices = PackedStream::new(joint_control, 4)?;
    let position_limit = position_bound(packed)?;
    let mut vertex_bones = Vec::with_capacity(vertices.len());
    for vertex in vertices {
        position.vertex(packed, vertex)?;
        let weights = weight.vertex(packed, vertex)?;
        let joints = indices.vertex(packed, vertex)?;
        // The first joint fetch is unconditional. The following EXEC masks are
        // nested, so the first zero Y/Z/W weight prevents all later fetches.
        let active = 1 + weights[1..]
            .iter()
            .take_while(|&&weight| weight != 0)
            .count();
        let joints = joints[..active]
            .iter()
            .map(|&joint| {
                bias.checked_add(u32::from(joint))
                    .ok_or("direct skin joint index overflows")
            })
            .collect::<Result<Vec<_>, _>>()?;
        vertex_bones.push(joints);
    }
    let mut coefficients = BTreeMap::new();
    for joints in vertex_bones {
        let mut skin = 0.0;
        for joint in joints {
            if let std::collections::btree_map::Entry::Vacant(entry) = coefficients.entry(joint) {
                let bytes = u64::from(BONE_BYTES);
                let window = bones.window(u64::from(joint) * bytes, bytes, 16)?;
                let matrix = snapshots.read(window, "direct skin selected 48-byte bone matrix")?;
                entry.insert(max_coefficient(snapshots.bytes(matrix))?);
            }
            // Each 8-bit UNORM weight is in [0,1], including the always-fetched X.
            skin = finite_bound(skin + coefficients[&joint])?;
        }
        let skinned = finite_bound(skin * (3.0 * position_limit + 1.0))?;
        let world = finite_bound(object * (3.0 * skinned + 1.0))?;
        finite_bound(scene * 4.0 * world)?;
    }

    if shaders.pixel_profile == PixelProfile::ConstantColor {
        let pixel_root = snapshots.read(
            range(pointer(request.ps_user_data)?, 8, 4)?,
            "direct skin PS root",
        )?;
        let pixel = pointer(words(snapshots.bytes(pixel_root)))?;
        let pixel = snapshots.read(
            root_window(pixel, 0x20, 16, 16)?,
            "direct skin PS constants",
        )?;
        max_coefficient(snapshots.bytes(pixel))?;
    }
    let inputs = snapshots.into_coalesced();
    if inputs.len() > MAX_SPANS {
        return Err("direct skin input windows exceed the fixed-VA capture span budget".into());
    }
    Ok(Plan {
        request: *request,
        shaders,
        inputs,
    })
}

/// Submit the sealed plan against 2560×1440 resident depth and stencil. The caller
/// discards the attachments after a failure and writes back only finished planes.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
    attachments: &NativeDepthStencil<'_>,
) -> Result<(), String> {
    let spans: Vec<_> = plan.inputs().collect();
    let guest = GuestResources::bind(device, &spans)?;
    let inputs: Vec<_> = guest.buffers().collect();
    let geometry = device.alloc_shader(&plan.shaders.geometry.code)?;
    let pixel = device.alloc_shader(&plan.shaders.pixel.code)?;
    // Plan owns every reachable input snapshot, authentic lowered shader, and draw count.
    unsafe {
        gfx::draw_ngg_direct_skin_depth_mesh(
            device,
            context,
            &NggDirectSkinDepthMesh {
                geometry: &geometry,
                pixel: &pixel,
                point_count: plan.request.vertex_count,
                gs_user_data: plan.request.gs_user_data,
                ps_user_data: plan.request.ps_user_data,
                pixel_profile: plan.shaders.pixel_profile,
                inputs: &inputs,
                depth_stencil: attachments,
            },
        )?;
    }
    Ok(())
}
