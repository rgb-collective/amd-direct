//! Ordered resource validation and native execution for captured indirect NGG point draws.

use crate::{
    amdgpu::{Context, Device},
    gfx::{self, NativeDepthStencil, NggIndirectDepthMesh},
    guest_cull_plan,
    guest_indirect_point_shader::{self, LoweredIndirectPoint, PixelProfile, Profile},
    guest_resources::{Access, GuestResources, GuestSpan, MAX_CAPTURE_BYTES},
};
use std::{collections::BTreeSet, ops::Range};

const VA_LIMIT: u64 = 1 << 48;
const MAX_POINTS: u32 = guest_cull_plan::MAX_GROUPS * guest_cull_plan::THREADS[0];
const MAX_CLUSTER_LANES: u32 = 128;
pub(super) const RAW_FLAGS: u32 = 0x3000_5004;

#[derive(Clone, Debug)]
pub struct Request {
    pub arguments_guest_va: u64,
    /// The original base and published bytes of the completed ordered cull list.
    pub published_list: Range<u64>,
    pub gs_user_data: [u32; 11],
    pub ps_user_data: [u32; 2],
}

pub(super) struct Capture {
    pub(super) range: Range<u64>,
    pub(super) bytes: Vec<u8>,
}

impl Capture {
    pub(super) fn span(&self) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: self.range.start,
            bytes: &self.bytes,
            access: Access::ReadOnly,
        }
    }
}
pub struct Plan {
    shaders: LoweredIndirectPoint,
    arguments: [u32; 4],
    stencil_reference: u8,
    request: Request,
    inputs: Vec<Capture>,
}

impl Plan {
    pub fn profile(&self) -> Profile {
        self.shaders.profile
    }

    pub fn arguments(&self) -> [u32; 4] {
        self.arguments
    }

    pub fn request(&self) -> &Request {
        &self.request
    }

    pub fn inputs(&self) -> impl Iterator<Item = GuestSpan<'_>> {
        self.inputs.iter().map(Capture::span)
    }
}

pub(super) struct Snapshots<F> {
    read: F,
    remaining: usize,
    data: Vec<Capture>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Snapshots<F> {
    pub(super) fn new(read: F) -> Self {
        Self {
            read,
            remaining: MAX_CAPTURE_BYTES,
            data: Vec::new(),
        }
    }

    pub(super) fn read(&mut self, range: Range<u64>, name: &str) -> Result<usize, String> {
        if let Some(existing) = self.data.iter().position(|old| old.range == range) {
            return Ok(existing);
        }
        let len = (range.end - range.start) as usize;
        if len > self.remaining {
            return Err(format!("NGG point {name} exceeds the capture byte budget"));
        }
        let mut bytes = vec![0; len];
        (self.read)(range.start, &mut bytes)
            .map_err(|error| format!("NGG point {name} {range:#x?}: {error}"))?;
        for old in &self.data {
            let start = old.range.start.max(range.start);
            let end = old.range.end.min(range.end);
            if start < end
                && old.bytes[(start - old.range.start) as usize..(end - old.range.start) as usize]
                    != bytes[(start - range.start) as usize..(end - range.start) as usize]
            {
                return Err(format!("NGG point {name} aliases different ordered bytes"));
            }
        }
        self.remaining -= len;
        self.data.push(Capture { range, bytes });
        Ok(self.data.len() - 1)
    }

    pub(super) fn bytes(&self, index: usize) -> &[u8] {
        &self.data[index].bytes
    }

    pub(super) fn into_coalesced(mut self) -> Vec<Capture> {
        self.data.sort_by_key(|entry| entry.range.start);
        let mut captures: Vec<Capture> = Vec::new();
        for entry in self.data {
            if let Some(last) = captures.last_mut() {
                // A gap in captured bytes stays a gap, even inside the same GPU page.
                // Keep the two libdrm fixed-VA regions separate.
                if entry.range.start <= last.range.end
                    && (entry.range.start < 1 << 32) == (last.range.start < 1 << 32)
                {
                    if entry.range.end > last.range.end {
                        let overlap = (last.range.end - entry.range.start) as usize;
                        last.bytes.extend_from_slice(&entry.bytes[overlap..]);
                        last.range.end = entry.range.end;
                    }
                    continue;
                }
            }
            captures.push(entry);
        }
        captures
    }
}

pub(super) fn range(address: u64, size: u64, align: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(size)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("NGG point address overflow")?;
    if address < 4096 || size == 0 || !address.is_multiple_of(align) {
        return Err(format!("invalid NGG point range {address:#x}+{size:#x}"));
    }
    Ok(address..end)
}

pub(super) fn pointer([lo, hi]: [u32; 2]) -> Result<u64, String> {
    if hi > 0xffff {
        return Err("NGG point pointer exceeds 48 bits".into());
    }
    Ok(u64::from(lo) | (u64::from(hi) << 32))
}

pub(super) fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| word(bytes, i * 4))
}

pub(super) fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

pub(super) struct BufferView {
    pub(super) address: u64,
    pub(super) bytes: u64,
}

impl BufferView {
    pub(super) fn check(
        words: [u32; 4],
        stride: u32,
        flags: u32,
        records: Option<u32>,
        alignment: u64,
        name: &str,
    ) -> Result<Self, String> {
        if words[1] >> 16 != stride
            || words[3] != flags
            || records.is_some_and(|count| count != words[2])
        {
            return Err(format!("NGG point {name} V# shape differs from capture"));
        }
        let address = pointer([words[0], words[1] & 0xffff])?;
        let bytes = u64::from(stride) * u64::from(words[2]);
        range(address, bytes, alignment)?;
        Ok(Self { address, bytes })
    }

    pub(super) fn window(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<Range<u64>, String> {
        if offset > self.bytes || size > self.bytes - offset {
            return Err(format!(
                "NGG point window {offset:#x}+{size:#x} exceeds {:#x}+{:#x}",
                self.address, self.bytes
            ));
        }
        range(self.address + offset, size, alignment)
    }
}

pub(super) fn root_window(
    root: u64,
    offset: u64,
    size: u64,
    alignment: u64,
) -> Result<Range<u64>, String> {
    range(root + offset, size, alignment)
}

fn matrix_bounds(words: [u32; 16], source_bound: f64, has_unit_w: bool) -> Result<f64, String> {
    let mut largest: f64 = 0.0;
    for row in 0..4 {
        let value = |col| f64::from(f32::from_bits(words[row + col * 4])).abs();
        let sum = if has_unit_w {
            (value(0usize) + value(1) + value(2)) * source_bound + value(3)
        } else {
            (value(0usize) + value(1) + value(2) + value(3)) * source_bound
        };
        if !sum.is_finite() || sum > f64::from(f32::MAX) / 2.0 {
            return Err("indirect point matrix cannot preserve a finite position".into());
        }
        largest = largest.max(sum);
    }
    Ok(largest)
}

fn packed_vertex(bytes: &[u8], object: [u32; 16], scene: [u32; 16]) -> Result<(u64, u64), String> {
    if bytes.len() < 0x7c {
        return Err("indirect point packed vertex controls are incomplete".into());
    }
    let control = word(bytes, 0);
    let stride = u64::from((control >> 3) & 60);
    let start = u64::from((control >> 7) & !3);
    if stride < 8 || start < 0x7c || word(bytes, 0x6c) > 2 {
        return Err(
            "indirect point packed vertex stride, offset or axis mode is unsupported".into(),
        );
    }
    let mut largest: f64 = 0.0;
    for (minimum, scale, quantum) in [
        (0x60, 0x70, 0xff_ffff),
        (0x64, 0x74, 0xff_ffff),
        (0x68, 0x78, 0xffff),
    ] {
        let min = f64::from(f32::from_bits(word(bytes, minimum))).abs();
        let scale = f64::from(f32::from_bits(word(bytes, scale))).abs();
        let maximum = min + scale * f64::from(quantum);
        if !maximum.is_finite() || maximum > f64::from(f32::MAX) / 2.0 {
            return Err("indirect point packed position is nonfinite or overflows".into());
        }
        largest = largest.max(maximum);
    }
    matrix_bounds(scene, matrix_bounds(object, largest, true)?, false)?;
    Ok((start, stride))
}

fn cluster_windows(
    mesh: &[u8],
    list: &[u8],
    packed: &[u8],
    vertex_start: u64,
    vertex_stride: u64,
) -> Result<(), String> {
    if mesh.len() < 12 {
        return Err("indirect point mesh header is incomplete".into());
    }
    let clusters = (word(mesh, 0) & 0x1_ffff) as usize;
    let primitive_records = word(mesh, 4) as usize;
    let primitives_start = 12 + clusters * 16;
    let vertex_indices_start = primitives_start + primitive_records * 4;
    if clusters == 0 || vertex_indices_start > mesh.len() {
        return Err("indirect point mesh section table exceeds its descriptor".into());
    }
    let mut checked = BTreeSet::new();
    for entry in list.chunks_exact(4) {
        let index = (word(entry, 0) & 0xffff) as usize;
        if !checked.insert(index) {
            continue;
        }
        if index >= clusters {
            return Err(format!(
                "indirect point cluster {index} exceeds mesh header"
            ));
        }
        let h0 = word(mesh, 12 + index * 16);
        let h1 = word(mesh, 16 + index * 16);
        let vertices = (h0 & 0x7f) + 1;
        let primitives = ((h0 >> 7) & 0x7f) + 1;
        debug_assert!(vertices <= MAX_CLUSTER_LANES && primitives <= MAX_CLUSTER_LANES);
        let primitive_index = ((h1 >> 16) | ((h0 << 1) & 0x1_0000)) as usize;
        if primitives as usize + primitive_index > primitive_records {
            return Err("indirect point cluster primitive range exceeds its mesh section".into());
        }
        for lane in 0..primitives as usize {
            let indices = word(mesh, primitives_start + (primitive_index + lane) * 4);
            if [indices & 0x7f, indices >> 7 & 0x7f, indices >> 14 & 0x7f]
                .into_iter()
                .any(|vertex| vertex >= vertices)
            {
                return Err("indirect point triangle indexes outside its cluster".into());
            }
        }
        let vertex_index = ((h1 & 0xffff) | ((h0 << 2) & 0x1_0000)) as usize;
        let first = vertex_indices_start + vertex_index * 2;
        let end = first + vertices as usize * 2;
        if (end + 3) & !3 > mesh.len() || (end - 1) > 0x7fff_ffff {
            return Err("indirect point aligned vertex index load exceeds its mesh".into());
        }
        for index in mesh[first..end].chunks_exact(2) {
            let physical = u64::from(u16::from_le_bytes(index.try_into().unwrap()));
            let offset = vertex_start + vertex_stride * physical;
            if offset + 8 > packed.len() as u64 {
                return Err("indirect point packed vertex load exceeds its descriptor".into());
            }
        }
    }
    Ok(())
}

/// The reader supplies immutable bytes from one ordered guest memory state, after all
/// producers of the draw arguments and list. Every submitted address is from these bytes.
/// Zero work is handled in the queue, without constructing a graphics resource plan.
pub fn plan(
    request: &Request,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    plan_with_stencil_reference(request, gs, ps, 0, read)
}

/// Prepare an ordered depth draw using its checked stencil reference.
pub fn plan_with_stencil_reference(
    request: &Request,
    gs: &[u32],
    ps: &[u32],
    stencil_reference: u8,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let shaders = guest_indirect_point_shader::lower(gs, ps)?;
    let profile = shaders.profile;
    if stencil_reference != 0
        && !(matches!(stencil_reference, 8 | 0x40)
            && profile == Profile::Dfe6
            && shaders.pixel_profile == PixelProfile::Procedural)
    {
        return Err(
            "indirect point stencil reference differs from the verified shader profile".into(),
        );
    }
    let [gs0, gs1, _, _, gs4, gs5, _, _, gs8, gs9, gs10] = request.gs_user_data;
    if gs10 & 0xf800_0000 != 0x1000_0000 {
        return Err("indirect point draw does not select audited list mode".into());
    }
    let args = range(request.arguments_guest_va, 16, 4)?;
    let mut raw_args = [0; 16];
    read(args.start, &mut raw_args)
        .map_err(|error| format!("indirect point arguments {args:#x?}: {error}"))?;
    let arguments = words(&raw_args);
    let [count @ 1..=MAX_POINTS, 1, 0, 0] = arguments else {
        return Err("indirect point draw arguments do not match ordered point profile".into());
    };
    let mut snapshots = Snapshots::new(read);

    let global_root = pointer([gs0, gs1])?;
    let global = snapshots.read(root_window(global_root, 0x20, 16, 4)?, "global root")?;
    let table = BufferView::check(
        words(snapshots.bytes(global)),
        16,
        0x5204,
        Some(196_608),
        16,
        "global table",
    )?;
    let slot = u64::from(gs10 & 0x3ff);
    let list_desc = snapshots.read(table.window(slot * 16, 16, 4)?, "selected list descriptor")?;
    let list = BufferView::check(
        words(snapshots.bytes(list_desc)),
        4,
        0x14204,
        Some(524_288),
        4,
        "list",
    )?;
    let first_element = u64::from((gs10 >> 10) & 0x1_ffff) * 16;
    let work_items = snapshots.read(
        published_list_window(&list, &request.published_list, first_element, count)?,
        "selected list entries",
    )?;

    let mesh_root = pointer([gs4, gs5])?;
    let mesh_desc = snapshots.read(
        root_window(mesh_root, profile.mesh_vsharp_offset() as u64, 16, 4)?,
        "mesh descriptor",
    )?;
    let mesh = BufferView::check(
        words(snapshots.bytes(mesh_desc)),
        1,
        RAW_FLAGS,
        None,
        4,
        "mesh",
    )?;
    let mesh = snapshots.read(mesh.window(0, mesh.bytes, 4)?, "mesh")?;
    let matrix_desc = snapshots.read(
        root_window(mesh_root, profile.matrix_vsharp_offset() as u64, 16, 4)?,
        "matrix descriptor",
    )?;
    let matrix = BufferView::check(
        words(snapshots.bytes(matrix_desc)),
        1,
        RAW_FLAGS,
        Some(128),
        16,
        "object matrix",
    )?;
    let object = snapshots.read(matrix.window(0, 64, 16)?, "object matrix")?;
    let scene_ptr = snapshots.read(
        root_window(mesh_root, profile.matrix_pointer_offset() as u64, 8, 4)?,
        "scene matrix pointer",
    )?;
    let scene_base = pointer(words(snapshots.bytes(scene_ptr)))?;
    let scene = snapshots.read(root_window(scene_base, 0x160, 64, 16)?, "scene matrix")?;

    let packed_address = (u64::from(gs8) << 4) | (u64::from(gs9 & 0xfff) << 36);
    let packed = snapshots.read(
        range(packed_address, u64::from(gs9 >> 12) * 16, 16)?,
        "packed vertices",
    )?;
    let vertices = snapshots.bytes(packed);
    let (vertex_start, vertex_stride) = packed_vertex(
        vertices,
        words(snapshots.bytes(object)),
        words(snapshots.bytes(scene)),
    )?;
    cluster_windows(
        snapshots.bytes(mesh),
        snapshots.bytes(work_items),
        vertices,
        vertex_start,
        vertex_stride,
    )?;

    if shaders.pixel_profile == PixelProfile::ConstantColor {
        let pixel_address = pointer(request.ps_user_data)?;
        let pixel_root = snapshots.read(range(pixel_address, 8, 4)?, "pixel root")?;
        let pixel_base = pointer(words(snapshots.bytes(pixel_root)))?;
        let pixel = snapshots.read(root_window(pixel_base, 0x20, 16, 16)?, "pixel constants")?;
        if !words::<4>(snapshots.bytes(pixel))
            .into_iter()
            .all(|value| f32::from_bits(value).is_finite())
        {
            return Err("indirect point pixel constants are nonfinite".into());
        }
    }
    // The hardware draw emits the proven count directly. Reject aliases so the
    // host-only counters can never be part of a shader-readable snapshot.
    if snapshots
        .data
        .iter()
        .any(|binding| args.start < binding.range.end && binding.range.start < args.end)
    {
        return Err("indirect point arguments overlap shader inputs".into());
    }
    Ok(Plan {
        shaders,
        arguments,
        stencil_reference,
        request: request.clone(),
        inputs: snapshots.data,
    })
}

fn published_list_window(
    list: &BufferView,
    publication: &Range<u64>,
    first_element: u64,
    count: u32,
) -> Result<Range<u64>, String> {
    let capacity = list.address + list.bytes;
    if publication.start != list.address
        || publication.end <= publication.start
        || publication.end > capacity
        || !publication.end.is_multiple_of(4)
    {
        return Err("indirect point V# does not identify the ordered cull publication".into());
    }
    let window = list.window(first_element * 4, u64::from(count) * 4, 4)?;
    if window.end > publication.end {
        return Err("indirect point list entries exceed the ordered cull publication".into());
    }
    Ok(window)
}

/// Execute an immutable ordered plan on resident logical depth and stencil planes.
/// The caller must discard the planes after a failed draw and read them back only
/// after all ordered draws in the batch have completed.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &Plan,
    depth_stencil: &NativeDepthStencil<'_>,
) -> Result<(), String> {
    let spans: Vec<_> = plan.inputs().collect();
    let guest = GuestResources::bind(device, &spans)?;
    let inputs: Vec<_> = guest.buffers().collect();
    let geometry = device.alloc_shader(&plan.shaders.geometry.code)?;
    let pixel = device.alloc_shader(&plan.shaders.pixel.code)?;
    // Plan is private, with digest-checked shaders, one instance, zero base vertex/instance,
    // and snapshots of every reachable address. The native submit retains all BOs by fence.
    unsafe {
        gfx::draw_ngg_indirect_depth_mesh_with_stencil_reference(
            device,
            context,
            &NggIndirectDepthMesh {
                geometry: &geometry,
                pixel: &pixel,
                point_count: plan.arguments[0],
                gs_user_data: plan.request.gs_user_data,
                ps_user_data: plan.request.ps_user_data,
                pixel_profile: plan.shaders.pixel_profile,
                inputs: &inputs,
                depth_stencil,
            },
            plan.stencil_reference,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_descriptor_must_match_the_ordered_publication() {
        let descriptor = BufferView::check(
            [0x746e_8880, 0x0004_0010, 0x0008_0000, 0x0001_4204],
            4,
            0x14204,
            Some(524_288),
            4,
            "list",
        )
        .unwrap();
        let base = 0x10746e8880;
        assert_eq!(
            published_list_window(&descriptor, &(base..base + 76), 16, 3).unwrap(),
            base + 64..base + 76
        );
        for invalid in [
            base + 4..base + 80,
            base..base + 72,
            base..base + 75,
            base..base + 524_289 * 4,
        ] {
            assert!(published_list_window(&descriptor, &invalid, 16, 3).is_err());
        }
    }

    #[test]
    fn cluster_must_keep_both_primitive_and_vertex_loads_inside_inputs() {
        let mesh: Vec<_> = [1u32, 1, 0, 2, 0, 0, 0, 0x8080, 0x10000, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut packed = [0; 0x98];
        packed[..4].copy_from_slice(&0x4040u32.to_le_bytes());
        let mut identity = [0; 16];
        for row in 0..4 {
            identity[row * 5] = 1f32.to_bits();
        }
        let (start, stride) = packed_vertex(&packed, identity, identity).unwrap();
        assert_eq!((start, stride), (0x80, 8));
        let entry = 0x1234_0000u32.to_le_bytes();
        assert!(cluster_windows(&mesh, &entry, &packed, start, stride).is_ok());
        assert!(cluster_windows(&mesh, &entry, &packed[..0x97], start, stride).is_err());
        assert!(cluster_windows(&mesh[..39], &entry, &packed, start, stride).is_err());
        assert!(cluster_windows(&mesh, &1u32.to_le_bytes(), &packed, start, stride).is_err());
        let mut bad = mesh.clone();
        bad[28..32].copy_from_slice(&3u32.to_le_bytes());
        assert!(cluster_windows(&bad, &entry, &packed, start, stride).is_err());
    }
}
