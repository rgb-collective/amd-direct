//! Ordered inputs and native lowering for the direct 49E1 world geometry shader.

use super::{
    DitherMeshCheck, DitherRowSelector,
    geometry::{GeometryInput, GeometryPlan},
};
use crate::{
    guest_indirect_point::{
        BufferView, RAW_FLAGS, Snapshots, pointer, range, root_window, word, words,
    },
    guest_mrt_shader::matches_shader,
    isa::{self, Format, rdna2},
};
use std::sync::OnceLock;

pub(super) const GS_DWORDS: usize = 676;
const RETAIL_DWORDS: usize = 0xa04 / 4;
const DEBUG_BRANCH: usize = 0x18c / 4;
const NATIVE_DWORDS: usize = 977;
const MAX_PACKED_BYTES: u64 = 256 * 1024;
const FORMATTED_FLAGS: u32 = 0x5204;
const ENTITY_ROWS: u32 = 20_000;
const MATERIAL_ROWS: u32 = 10_000;
const ORIGINAL_SHA: [u8; 32] = [
    0x30, 0xca, 0x97, 0x47, 0x9c, 0xb8, 0x27, 0x10, 0x8f, 0xc2, 0x50, 0xf7, 0xb2, 0x43, 0x83, 0xe9,
    0x99, 0x4d, 0x68, 0xe7, 0x40, 0xab, 0x3f, 0x30, 0x8e, 0xb7, 0x71, 0x53, 0x4b, 0xdf, 0x1d, 0xa0,
];
const NATIVE_SHA: [u8; 32] = [
    0x48, 0xd2, 0xff, 0xce, 0x55, 0x9d, 0x1c, 0x2b, 0x61, 0x0e, 0x1c, 0x5c, 0x08, 0x83, 0x90, 0x8a,
    0xd4, 0x93, 0x1f, 0xe6, 0x70, 0x2d, 0x0a, 0x35, 0x3c, 0x6f, 0x23, 0x8c, 0x4b, 0xb1, 0xdf, 0xb7,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, GS_DWORDS, ORIGINAL_SHA) {
        return Err("49E1 world geometry differs from the authenticated program".into());
    }
    NATIVE
        .get_or_init(|| {
            let prefix = &text[..RETAIL_DWORDS];
            let (instructions, error) = isa::decode(prefix);
            if error.is_some()
                || prefix.last() != Some(&0xbf81_0000)
                || prefix[DEBUG_BRANCH] != 0xbf97_021d
                || DEBUG_BRANCH + 1 + 0x21d != RETAIL_DWORDS
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("49E1 world geometry retail debugger boundary differs".into());
            }
            for (offset, inst) in &instructions {
                let offset = *offset;
                if offset == DEBUG_BRANCH {
                    continue;
                }
                match (inst.format, inst.op) {
                    (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x08) => {
                        let target = offset as isize + 1 + prefix[offset] as i16 as isize;
                        if target <= offset as isize
                            || instructions
                                .binary_search_by_key(&(target as usize), |(at, _)| *at)
                                .is_err()
                        {
                            return Err(
                                "49E1 world geometry branch escapes the retail prefix".into()
                            );
                        }
                    }
                    (Format::Sopp, 0x01) if offset + 1 == RETAIL_DWORDS => {}
                    (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
                    (Format::Sopp, _)
                    | (Format::Sop1, 0x1f..=0x22)
                    | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                        return Err("49E1 world geometry has unexpected retail control flow".into());
                    }
                    _ => {}
                }
            }
            let mut retail = prefix.to_vec();
            // CDBG_SYS targets the isolated external debugger tail.
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let lowered = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &lowered)?;
            if (
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
                lowered.pc_relocs,
                lowered.image_sample_adjustments,
            ) != (37, 107, 12, 0, 0)
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, NATIVE_DWORDS, NATIVE_SHA)
            {
                return Err("native 49E1 world geometry differs from its checked lowering".into());
            }
            Ok(lowered.code)
        })
        .clone()
}

fn descriptor<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    snapshots: &mut Snapshots<F>,
    root: u64,
    offset: u64,
    stride: u32,
    records: Option<u32>,
    role: &str,
) -> Result<BufferView, String> {
    let capture = snapshots.read(root_window(root, offset, 16, 4)?, role)?;
    let flags = if stride == 1 {
        RAW_FLAGS
    } else {
        FORMATTED_FLAGS
    };
    BufferView::check(
        words(snapshots.bytes(capture)),
        stride,
        flags,
        records,
        4,
        role,
    )
}

fn verify_constants<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    snapshots: &mut Snapshots<F>,
    range: std::ops::Range<u64>,
    role: &str,
) -> Result<(), String> {
    let capture = snapshots.read(range, role)?;
    if snapshots
        .bytes(capture)
        .chunks_exact(4)
        .any(|bytes| !f32::from_bits(word(bytes, 0)).is_finite())
    {
        return Err(format!("49E1 world geometry {role} has a nonfinite value"));
    }
    Ok(())
}

fn check_mesh_cpu(
    mesh: &[u8],
    points: u32,
    packed_bytes: u64,
    streams: &[(u64, u64, u64); 5],
) -> Result<(), String> {
    if mesh.len() < 12 || word(mesh, 0) & 0x1_ffff != points {
        return Err("49E1 world geometry points differ from the mesh cluster count".into());
    }
    let primitive_count = u64::from(word(mesh, 4));
    let primitives = 12 + u64::from(points) * 16;
    let indices = primitives + primitive_count * 4;
    let mesh_bytes = mesh.len() as u64;
    if indices > mesh_bytes.min(0x7fff_fffc) {
        return Err("49E1 world geometry mesh sections exceed the checked backing".into());
    }
    for point in 0..points as usize {
        let [counts, offsets] = words(&mesh[12 + point * 16..]);
        let triangle_count = u64::from(((counts >> 7) & 127) + 1);
        let vertex_count = (counts & 127) + 1;
        let first_triangle = u64::from((offsets >> 16) | ((counts << 1) & 0x1_0000));
        if first_triangle + triangle_count > primitive_count {
            return Err("49E1 world geometry cluster exceeds the primitive section".into());
        }
        for triangle in first_triangle..first_triangle + triangle_count {
            let encoded = word(mesh, (primitives + triangle * 4) as usize);
            if [0, 7, 14]
                .into_iter()
                .any(|shift| (encoded >> shift) & 127 >= vertex_count)
            {
                return Err("49E1 world geometry triangle exceeds its cluster vertices".into());
            }
        }
        let first_index = u64::from((offsets & 0xffff) | ((counts << 2) & 0x1_0000));
        let begin = indices + first_index * 2;
        let end = begin + u64::from(vertex_count) * 2;
        if end.next_multiple_of(4) > mesh_bytes.min(0x8000_0000) {
            return Err("49E1 world geometry aligned index load exceeds the checked mesh".into());
        }
        for &bytes in mesh[begin as usize..end as usize].as_chunks::<2>().0 {
            let vertex = u64::from(u16::from_le_bytes(bytes));
            if streams
                .iter()
                .any(|&(start, stride, width)| start + stride * vertex + width > packed_bytes)
            {
                return Err("49E1 world geometry vertex exceeds a checked packed stream".into());
            }
        }
    }
    Ok(())
}

fn select_row_cpu(raw: [u8; 4], step: u32) -> Result<u32, String> {
    let bits = u32::from_le_bytes(raw);
    match step {
        0 if bits < ENTITY_ROWS => Ok(bits),
        0 => Err("49E1 world geometry entity index exceeds its checked table".into()),
        1 if bits >> 16 < MATERIAL_ROWS => Ok(bits >> 16),
        1 => Err("49E1 world geometry material index exceeds its checked table".into()),
        2 => {
            let magnitude = bits & 0x7fff_ffff;
            if magnitude >= 0x7f80_0000 {
                return Err("49E1 world geometry dither control is nonfinite".into());
            }
            Ok(u32::from(magnitude != 0))
        }
        _ => Err("49E1 world geometry row selection step is invalid".into()),
    }
}

/// Authenticates the program and captures its immutable, ordered resources.
/// Live execution supplies the GPU mesh proof and row selection. Offline fixtures
/// can use the CPU equivalents.
pub(super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    points: u32,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    check_mesh: Option<&mut DitherMeshCheck<'_>>,
    mut select_row: Option<&mut DitherRowSelector<'_>>,
) -> Result<GeometryPlan, String> {
    if !(1..=128).contains(&points) {
        return Err("49E1 world geometry has an unsupported direct point count".into());
    }
    let code = lower(text)?;
    let mut snapshots = Snapshots::new(read);
    let scene = pointer([user[2], user[3]])?;
    let local = pointer([user[4], user[5]])?;
    let draw = pointer([user[6], user[7]])?;
    let scale = descriptor(
        &mut snapshots,
        local,
        0x20,
        1,
        Some(0x120),
        "dither scale V#",
    )?;
    let model = descriptor(
        &mut snapshots,
        local,
        0x30,
        1,
        Some(0x80),
        "dither matrix V#",
    )?;
    verify_constants(&mut snapshots, scale.window(0x44, 8, 4)?, "dither scale")?;
    verify_constants(
        &mut snapshots,
        model.window(0, 128, 4)?,
        "dither model matrices",
    )?;

    let pointers = snapshots.read(
        root_window(local, 0x40, 16, 8)?,
        "dither frame and scalar pointers",
    )?;
    let [frame_lo, frame_hi, scalar_lo, scalar_hi] = words(snapshots.bytes(pointers));
    let frame = pointer([frame_lo, frame_hi])?;
    let scalar = pointer([scalar_lo, scalar_hi])?;
    for (offset, bytes) in [(0x54, 4), (0xa0, 16), (0x134, 4), (0x160, 128)] {
        verify_constants(
            &mut snapshots,
            root_window(frame, offset, bytes, 4)?,
            "dither frame constants",
        )?;
    }
    verify_constants(&mut snapshots, range(scalar, 4, 4)?, "dither scalar")?;
    let draw_pointer = snapshots.read(range(draw, 8, 8)?, "dither draw constants pointer")?;
    let draw = pointer(words(snapshots.bytes(draw_pointer)))?;
    verify_constants(
        &mut snapshots,
        range(draw, 0x3c, 4)?,
        "dither draw constants",
    )?;

    let entity = descriptor(
        &mut snapshots,
        local,
        0,
        1,
        Some(0x44),
        "dither entity selector V#",
    )?;
    let entities = descriptor(
        &mut snapshots,
        scene,
        0x590,
        48,
        Some(ENTITY_ROWS),
        "dither scene entity V#",
    )?;
    let material = descriptor(
        &mut snapshots,
        scene,
        0x1f0,
        8,
        Some(MATERIAL_ROWS),
        "dither material V#",
    )?;
    let options = descriptor(
        &mut snapshots,
        scene,
        0x370,
        0x800,
        Some(1),
        "dither options V#",
    )?;
    let mut select = |bytes: &[u8], step| {
        let raw = bytes.try_into().unwrap();
        match &mut select_row {
            Some(select_gpu) => select_gpu(raw, step),
            None => select_row_cpu(raw, step),
        }
    };
    let entity_index = snapshots.read(entity.window(0x14, 4, 4)?, "dither entity index")?;
    let entity_row = select(snapshots.bytes(entity_index), 0)?;
    let material_index = snapshots.read(
        entities.window(48 * u64::from(entity_row), 4, 4)?,
        "dither material index",
    )?;
    let material_row = select(snapshots.bytes(material_index), 1)?;
    let control = snapshots.read(
        material.window(8 * u64::from(material_row), 4, 4)?,
        "dither material control",
    )?;
    let enabled = select(snapshots.bytes(control), 2)?;
    if enabled > 1 {
        return Err("49E1 world geometry row selector returned an invalid control".into());
    }
    verify_constants(
        &mut snapshots,
        options.window(0xcc, 16, 4)?,
        "dither options",
    )?;
    if enabled == 1 {
        for offset in [0xdc, 0x11c] {
            verify_constants(
                &mut snapshots,
                options.window(offset, 16, 4)?,
                "dither wave options",
            )?;
        }
    }

    let mesh = descriptor(&mut snapshots, local, 0x10, 1, None, "dither mesh V#")?;
    let mesh = snapshots.read(mesh.window(0, mesh.bytes, 4)?, "dither mesh storage")?;
    let packed_va = (u64::from(user[8]) << 4) | (u64::from(user[9] & 0xfff) << 36);
    let packed_bytes = u64::from(user[9] >> 12) * 16;
    if !(20..=MAX_PACKED_BYTES).contains(&packed_bytes) {
        return Err("49E1 world geometry packed stream exceeds its checked extent".into());
    }
    let packed = snapshots.read(
        range(packed_va, packed_bytes, 16)?,
        "dither packed vertices",
    )?;
    let controls = words::<5>(snapshots.bytes(packed));
    let mut streams = [(0, 0, 0); 5];
    for ((control, (mode, width)), stream) in controls
        .into_iter()
        .zip([(3, 12), (6, 4), (3, 12), (2, 8), (2, 8)])
        .zip(&mut streams)
    {
        let start = u64::from((control >> 7) & !3);
        let stride = u64::from((control >> 3) & 60);
        if control & 15 != mode || start < 20 || stride < width {
            return Err(
                "49E1 world geometry packed stream controls differ from the capture".into(),
            );
        }
        *stream = (start, stride, width);
    }
    match check_mesh {
        Some(check) => check(snapshots.bytes(mesh), points, packed_bytes, &streams)?,
        None => check_mesh_cpu(snapshots.bytes(mesh), points, packed_bytes, &streams)?,
    }

    Ok(GeometryPlan {
        code,
        texture: None,
        inputs: snapshots
            .into_coalesced()
            .into_iter()
            .map(|capture| GeometryInput {
                guest_va: capture.range.start,
                bytes: capture.bytes,
            })
            .collect(),
    })
}
