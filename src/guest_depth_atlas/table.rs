use super::*;

const LOCAL_BYTES: u64 = 0x58;
const SCENE_BYTES: usize = 0x3c0;
const STRUCTURED_FLAGS: u32 = 0x0000_5204;
const TRANSFORM_STRIDE: u64 = 48;
const TRANSFORM_ROWS: u32 = 4096;
const ENTITY_STRIDE: u64 = 48;
const ENTITY_FIELD: u64 = 0x24;
const POSE_STRIDE: u64 = 0x62c;
const POSE_FIELD: u64 = 0x604;
const MAX_ENTITY_ROWS: u64 = 20_000;
const MAX_POSE_ROWS: u64 = 2000;
const MESH_BUDGET: u64 = 4 << 20;
const PACKED_BUDGET: u64 = 0xff_fff0;
const MASK_BYTES: u64 = 256 * 4;

#[derive(Clone, Copy)]
pub struct TableRequest {
    /// The caller verifies point list, one instance, and zero starting vertex and instance.
    pub vertex_count: u32,
    pub gs_user_data: [u32; 11],
}

pub struct TableMeshInput<'a> {
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub remap: Option<&'a [u8]>,
    pub remap_bias: u32,
    pub transform_rows: u32,
    pub points: u32,
}

struct TableStorage {
    mesh: Range<u64>,
    packed: Range<u64>,
    frame: Range<u64>,
    model: Range<u64>,
    transforms: Range<u64>,
    entity: Range<u64>,
    pose: Range<u64>,
    masks: Option<Range<u64>>,
}

pub struct TablePlan {
    points: u32,
    geometry: Vec<u32>,
    pixel: Vec<u32>,
    storage: TableStorage,
    captures: Vec<Capture>,
    entity_index: u32,
    pose_index: u32,
    remap_bias: u32,
}

pub struct TableBindings<'d> {
    pub geometry: Buffer<'d>,
    pub pixel: Buffer<'d>,
    pub gs_user_data: [u32; 11],
    storage: Buffer<'d>,
}

impl<'d> TableBindings<'d> {
    pub fn inputs(&self) -> [&Buffer<'d>; 1] {
        [&self.storage]
    }
}

fn descriptor<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    snapshots: &mut Snapshots<F>,
    scene: u64,
    offset: u64,
    stride: u64,
    flags: u32,
    alignment: u64,
    name: &str,
) -> Result<BufferView, String> {
    let index = snapshots.read(root_window(scene, offset, 16, 16)?, name)?;
    BufferView::check(
        words(snapshots.bytes(index)),
        stride as u32,
        flags,
        None,
        alignment,
        name,
    )
}

fn scalar<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    snapshots: &mut Snapshots<F>,
    view: &BufferView,
    offset: u64,
    name: &str,
) -> Result<u32, String> {
    let index = snapshots.read(view.window(offset, 4, 4)?, name)?;
    Ok(word(snapshots.bytes(index), 0))
}

/// Resolves an ordered read closure for the table-backed direct depth-atlas pair.
///
/// # Safety
/// `check_mesh` must validate all reached mesh indices, primitives and packed fetches,
/// including the shader's per-lane remap and transform selection for these exact inputs.
/// The supplied read callback must return immutable bytes from the same ordered draw state.
pub unsafe fn prepare_table(
    request: &TableRequest,
    gs: &[u32],
    ps: &[u32],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: impl FnOnce(TableMeshInput<'_>) -> Result<(), String>,
) -> Result<TablePlan, String> {
    let [
        _,
        _,
        scene_lo,
        scene_hi,
        local_lo,
        local_hi,
        _,
        _,
        packed_lo,
        packed_hi,
        selector,
    ] = request.gs_user_data;
    let maximum_points = if gs.len() == WEIGHTED_TABLE_GS_DWORDS {
        MAX_WEIGHTED_TABLE_POINTS
    } else {
        MAX_TABLE_POINTS
    };
    if !(1..=maximum_points).contains(&request.vertex_count) || selector != 0 {
        return Err("table depth atlas requires a bounded direct point launch with no list".into());
    }
    let (geometry, pixel) = lower_table_shaders(gs, ps)?;
    let scene = pointer([scene_lo, scene_hi])?;
    let local = pointer([local_lo, local_hi])?;
    let mut snapshots = Snapshots::new(read);
    let local_root = snapshots.read(range(local, LOCAL_BYTES, 16)?, "table depth atlas SRT")?;
    let root = snapshots.bytes(local_root);
    let local_view = |offset: usize, name: &str| {
        BufferView::check(words(&root[offset..]), 1, RAW_FLAGS, None, 4, name)
    };
    let transform_control = local_view(0, "table depth atlas transform control")?;
    let entity_control = local_view(0x20, "table depth atlas entity control")?;
    let mesh = local_view(0x30, "table depth atlas mesh")?;
    let model = local_view(0x40, "table depth atlas model matrix")?;
    let frame_base = pointer(words(&root[0x50..]))?;
    let packed_bytes = u64::from(packed_hi >> 12) * 16;
    let packed_address = (u64::from(packed_lo) << 4) | (u64::from(packed_hi & 0xfff) << 36);
    if !(12..=MESH_BUDGET).contains(&mesh.bytes)
        || !(PACKED_HEADER as u64..=PACKED_BUDGET).contains(&packed_bytes)
    {
        return Err("table depth atlas mesh or packed extent exceeds its checked profile".into());
    }

    let pose_mode = scalar(
        &mut snapshots,
        &entity_control,
        0x30,
        "table depth atlas pose mode",
    )?;
    let entity_index = scalar(
        &mut snapshots,
        &entity_control,
        0x14,
        "table depth atlas entity index",
    )?;
    if pose_mode != 0 || u64::from(entity_index) >= MAX_ENTITY_ROWS {
        return Err("table depth atlas requires its verified no-pose entity profile".into());
    }
    let transform_base = scalar(
        &mut snapshots,
        &transform_control,
        0x30,
        "table depth atlas transform base",
    )?;
    let remap_bias = scalar(
        &mut snapshots,
        &transform_control,
        0x54,
        "table depth atlas remap bias",
    )?;
    let remap_base = scalar(
        &mut snapshots,
        &transform_control,
        0x74,
        "table depth atlas remap offset",
    )?;
    let transform_view = descriptor(
        &mut snapshots,
        scene,
        0x20,
        TRANSFORM_STRIDE,
        STRUCTURED_FLAGS,
        16,
        "table depth atlas transform V#",
    )?;
    let entity_view = descriptor(
        &mut snapshots,
        scene,
        0x3b0,
        ENTITY_STRIDE,
        STRUCTURED_FLAGS,
        4,
        "table depth atlas entity V#",
    )?;
    let pose_view = descriptor(
        &mut snapshots,
        scene,
        0x340,
        POSE_STRIDE,
        STRUCTURED_FLAGS,
        4,
        "table depth atlas pose config V#",
    )?;
    let entity_offset = u64::from(entity_index) * ENTITY_STRIDE + ENTITY_FIELD;
    let entity = entity_view.window(entity_offset, 4, 4)?;
    let entity_row = snapshots.read(entity.clone(), "table depth atlas entity row")?;
    let pose_index = word(snapshots.bytes(entity_row), 0) >> 16;
    if u64::from(pose_index) >= MAX_POSE_ROWS {
        return Err("table depth atlas pose config exceeds the checked table".into());
    }
    let pose = pose_view.window(u64::from(pose_index) * POSE_STRIDE + POSE_FIELD, 12, 4)?;
    let pose_row = snapshots.read(pose.clone(), "table depth atlas pose row")?;
    // Only the selected no-pose profile reaches no position/weight palette reads.
    // The packed pose token itself still loads before the GS skips that branch.
    if words::<3>(snapshots.bytes(pose_row)) != [u32::MAX; 3] {
        return Err("table depth atlas pose row can activate an unbound palette".into());
    }
    let remaining_transforms = (transform_view.bytes / TRANSFORM_STRIDE)
        .checked_sub(u64::from(transform_base))
        .unwrap_or(0);
    let transform_rows = u64::from(TRANSFORM_ROWS).min(remaining_transforms) as u32;
    let transform_bytes = u64::from(transform_rows) * TRANSFORM_STRIDE;
    let masks = if remap_base == u32::MAX {
        None
    } else {
        let view = descriptor(
            &mut snapshots,
            scene,
            0x3a0,
            1,
            RAW_FLAGS,
            4,
            "table depth atlas remap V#",
        )?;
        if remap_base > u32::MAX - (MASK_BYTES as u32 - 1) {
            return Err("table depth atlas remap DWORD addresses can wrap".into());
        }
        Some(view.window(u64::from(remap_base), MASK_BYTES, 4)?)
    };
    let storage = TableStorage {
        mesh: mesh.window(0, mesh.bytes, 4)?,
        packed: range(packed_address, packed_bytes, 16)?,
        frame: root_window(frame_base, FRAME_OFFSET, MODEL_BYTES, 16)?,
        model: model.window(0, MODEL_BYTES, 16)?,
        transforms: transform_view.window(
            u64::from(transform_base) * TRANSFORM_STRIDE,
            transform_bytes,
            16,
        )?,
        entity,
        pose,
        masks,
    };
    let mesh = snapshots.read(storage.mesh.clone(), "table depth atlas mesh")?;
    let packed = snapshots.read(storage.packed.clone(), "table depth atlas packed vertices")?;
    let frame = snapshots.read(storage.frame.clone(), "table depth atlas frame matrix")?;
    let model = snapshots.read(storage.model.clone(), "table depth atlas model matrix")?;
    snapshots.read(
        storage.transforms.clone(),
        "table depth atlas transform rows",
    )?;
    let remap = storage
        .masks
        .as_ref()
        .map(|range| snapshots.read(range.clone(), "table depth atlas remap masks"))
        .transpose()?;
    packed_shape(
        snapshots.bytes(packed),
        snapshots.bytes(model),
        snapshots.bytes(frame),
    )?;
    check_mesh(TableMeshInput {
        mesh: snapshots.bytes(mesh),
        packed: snapshots.bytes(packed),
        remap: remap.map(|index| snapshots.bytes(index)),
        remap_bias,
        transform_rows,
        points: request.vertex_count,
    })?;
    Ok(TablePlan {
        points: request.vertex_count,
        geometry,
        pixel,
        storage,
        captures: snapshots.into_coalesced(),
        entity_index,
        pose_index,
        remap_bias,
    })
}

fn stage(data: &mut Vec<u8>, prefix: usize, bytes: &[u8], size: usize) -> usize {
    let offset = data.len().next_multiple_of(16);
    data.resize(offset + size, 0);
    data[offset + prefix..offset + prefix + bytes.len()].copy_from_slice(bytes);
    offset
}

fn put_descriptor(bytes: &mut [u8], address: u64, stride: u64, rows: u64, flags: u32) {
    put_words(
        bytes,
        &[
            address as u32,
            (address >> 32) as u32 | ((stride as u32) << 16),
            rows as u32,
            flags,
        ],
    );
}

impl TablePlan {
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
            .expect("validated table depth atlas capture contains its binding");
        &data.bytes
            [(range.start - data.range.start) as usize..(range.end - data.range.start) as usize]
    }

    /// Rebinds every reachable shader address to private storage and preserves the
    /// genuine mesh, remap masks, transform rows, and entity/pose lookup data.
    pub fn bind<'d>(&self, device: &'d Device) -> Result<TableBindings<'d>, String> {
        let mut data = vec![0; SCENE_BYTES + LOCAL_BYTES as usize];
        let packed_data = self.bytes(&self.storage.packed);
        let mesh_data = self.bytes(&self.storage.mesh);
        let transforms_data = self.bytes(&self.storage.transforms);
        let packed = stage(&mut data, 0, packed_data, packed_data.len());
        let mesh = stage(&mut data, 0, mesh_data, mesh_data.len());
        let transforms = stage(&mut data, 0, transforms_data, transforms_data.len());
        let model = stage(
            &mut data,
            0,
            self.bytes(&self.storage.model),
            MODEL_BYTES as usize,
        );
        let frame = stage(
            &mut data,
            FRAME_OFFSET as usize,
            self.bytes(&self.storage.frame),
            (FRAME_OFFSET + MODEL_BYTES) as usize,
        );
        let entity_rows = u64::from(self.entity_index) + 1;
        let pose_rows = u64::from(self.pose_index) + 1;
        let entity = stage(
            &mut data,
            (u64::from(self.entity_index) * ENTITY_STRIDE + ENTITY_FIELD) as usize,
            self.bytes(&self.storage.entity),
            (entity_rows * ENTITY_STRIDE) as usize,
        );
        let pose = stage(
            &mut data,
            (u64::from(self.pose_index) * POSE_STRIDE + POSE_FIELD) as usize,
            self.bytes(&self.storage.pose),
            (pose_rows * POSE_STRIDE) as usize,
        );
        let masks = self
            .storage
            .masks
            .as_ref()
            .map(|range| stage(&mut data, 0, self.bytes(range), MASK_BYTES as usize));
        let transform_control = stage(&mut data, 0, &[], 0x78);
        // The transform and mask V# bases now point to the start of their selected windows.
        put_words(&mut data[transform_control + 0x54..], &[self.remap_bias]);
        let remap_offset = if masks.is_some() { 0 } else { u32::MAX };
        put_words(&mut data[transform_control + 0x74..], &[remap_offset]);
        let entity_control = stage(&mut data, 0, &[], 0x34);
        put_words(&mut data[entity_control + 0x14..], &[self.entity_index]);
        let mut storage = device.alloc_at(data.len() as u64, DOMAIN_GTT, None)?;
        range(storage.va, storage.size, 16)?;
        let base = storage.va;
        let address = |offset: usize| base + offset as u64;
        put_descriptor(
            &mut data[0x20..],
            address(transforms),
            TRANSFORM_STRIDE,
            transforms_data.len() as u64 / TRANSFORM_STRIDE,
            STRUCTURED_FLAGS,
        );
        put_descriptor(
            &mut data[0x340..],
            address(pose),
            POSE_STRIDE,
            pose_rows,
            STRUCTURED_FLAGS,
        );
        put_descriptor(
            &mut data[0x3b0..],
            address(entity),
            ENTITY_STRIDE,
            entity_rows,
            STRUCTURED_FLAGS,
        );
        if let Some(masks) = masks {
            put_descriptor(&mut data[0x3a0..], address(masks), 1, MASK_BYTES, RAW_FLAGS);
        }
        let local = &mut data[SCENE_BYTES..];
        put_descriptor(local, address(transform_control), 1, 0x78, RAW_FLAGS);
        put_descriptor(
            &mut local[0x20..],
            address(entity_control),
            1,
            0x34,
            RAW_FLAGS,
        );
        put_descriptor(
            &mut local[0x30..],
            address(mesh),
            1,
            mesh_data.len() as u64,
            RAW_FLAGS,
        );
        put_descriptor(
            &mut local[0x40..],
            address(model),
            1,
            MODEL_BYTES,
            RAW_FLAGS,
        );
        let frame = address(frame);
        put_words(&mut local[0x50..], &[frame as u32, (frame >> 32) as u32]);
        storage.write(0, &data);
        let geometry = device.alloc_shader(&self.geometry)?;
        let pixel = device.alloc_shader(&self.pixel)?;
        let srt = address(SCENE_BYTES);
        let packed = address(packed);
        let gs_user_data = [
            0,
            0,
            base as u32,
            (base >> 32) as u32,
            srt as u32,
            (srt >> 32) as u32,
            0,
            0,
            (packed >> 4) as u32,
            (packed >> 36) as u32 | ((packed_data.len() as u32) << 8),
            0,
        ];
        Ok(TableBindings {
            geometry,
            pixel,
            gs_user_data,
            storage,
        })
    }
}
