//! Checked E09C geometry inputs for an ordered indirect five-target draw.

use super::{
    DEBUG_BRANCH, GeometryPlan, GeometryTexture, LIMIT, MAX_PACKED_BYTES, MAX_POINTS, RAW, RECORDS,
    Reader, address, at, check_image_texels, checked_clusters, checked_vertices, finite,
    packed_stream, range, words,
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    isa::{self, Format, rdna2},
    tile,
};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock};

const GS_DWORDS: usize = 776;
const RETAIL_DWORDS: usize = 0xb9c / 4;
const NATIVE_DWORDS: usize = 1015;
const ORIGINAL_SHA: [u8; 32] = [
    0x47, 0x8d, 0x5e, 0x6c, 0x72, 0x5b, 0xb4, 0xe6, 0x84, 0x1b, 0x35, 0x86, 0x71, 0x1b, 0xf5, 0x76,
    0x27, 0x76, 0xe2, 0xa4, 0xe4, 0x4f, 0x6a, 0x33, 0xb5, 0x0a, 0x33, 0x0d, 0xb3, 0xa9, 0xcd, 0x14,
];
const NATIVE_SHA: [u8; 32] = [
    0x1e, 0xf4, 0xaa, 0x78, 0x41, 0x52, 0x80, 0x9e, 0x23, 0xe3, 0x27, 0x2a, 0x94, 0x19, 0x71, 0x23,
    0x8f, 0x41, 0x36, 0x28, 0xaf, 0x70, 0x25, 0xb3, 0x5b, 0x57, 0x4e, 0xfe, 0xe9, 0xb0, 0x3b, 0xe1,
];

fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    if !matches_shader(text, GS_DWORDS, ORIGINAL_SHA) {
        return Err("E09C geometry shader differs from the verified program".into());
    }
    NATIVE
        .get_or_init(|| {
            let prefix = &text[..RETAIL_DWORDS];
            let (instructions, decode_error) = isa::decode(prefix);
            if let Some(error) = decode_error {
                return Err(format!("E09C geometry retail decode failed: {error:?}"));
            }
            if prefix.last() != Some(&0xbf81_0000)
                || prefix[DEBUG_BRANCH] != 0xbf97_0268
                || DEBUG_BRANCH + 1 + 0x268 != RETAIL_DWORDS
                || !instructions.iter().any(|(offset, inst)| {
                    *offset == DEBUG_BRANCH && inst.format == Format::Sopp && inst.op == 0x17
                })
            {
                return Err("E09C geometry debugger boundary differs".into());
            }
            for &(offset, ref inst) in &instructions {
                if offset == DEBUG_BRANCH {
                    continue;
                }
                match (inst.format, inst.op) {
                    (Format::Sopp, 0x02 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09) => {
                        let target = (offset as isize + 1) + prefix[offset] as i16 as isize;
                        if target <= offset as isize
                            || instructions
                                .binary_search_by_key(&(target as usize), |(at, _)| *at)
                                .is_err()
                        {
                            return Err(
                                "E09C geometry branch escapes its retail instructions".into()
                            );
                        }
                    }
                    (Format::Sopp, 0x01) if offset + 1 == RETAIL_DWORDS => {}
                    (Format::Sopp, 0x00 | 0x0a | 0x0c | 0x10 | 0x20) => {}
                    (Format::Sopp, _)
                    | (Format::Sop1, 0x1f..=0x22)
                    | (Format::Sopk, 0x16 | 0x1b | 0x1c | 0x1f) => {
                        return Err("E09C geometry has unexpected retail control flow".into());
                    }
                    _ => {}
                }
            }
            // CDBG_SYS alone enters the system debugger path. The retail prefix
            // retains all ordinary shader operations and never calls the tail.
            let mut retail = prefix.to_vec();
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            let lowered = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &lowered)?;
            if (
                lowered.vgprs,
                lowered.mads,
                lowered.branches,
                lowered.pc_relocs,
                lowered.image_sample_adjustments,
            ) != (41, 94, 18, 0, 0)
                || !lowered.islands.is_empty()
                || !matches_shader(&lowered.code, NATIVE_DWORDS, NATIVE_SHA)
            {
                return Err("native E09C geometry differs from verified retail lowering".into());
            }
            Ok(lowered.code)
        })
        .clone()
}

fn check_secondary_uv(packed: &[u8], vertices: &BTreeSet<u16>) -> Result<(), String> {
    let header = words::<32>(packed);
    let stream = header[4];
    let width = if stream & 15 == 2 { 8 } else { 4 };
    if ((stream >> 3) & 60) < width as u32 {
        return Err("E09C second UV stream records overlap".into());
    }
    if width == 4 && !f32::from_bits(header[31]).is_finite() {
        return Err("E09C second UV packed scale is nonfinite".into());
    }
    for &vertex in vertices {
        let bytes = packed_stream(stream, vertex, width, packed)
            .map_err(|error| format!("E09C second UV stream: {error}"))?;
        if width == 8 && !finite(bytes) {
            return Err("E09C second UV stream contains a nonfinite float".into());
        }
    }
    Ok(())
}

/// The caller supplies retired draw arguments, the corresponding completed
/// B266 list extent, and immutable ordered bytes for every requested window.
pub(in super::super) fn validate_geometry(
    text: &[u32],
    user: &[u32; 32],
    expected_args: [u32; 4],
    published_list: Range<u64>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<GeometryPlan, String> {
    let [points @ 1..=MAX_POINTS, 1, 0, 0] = expected_args else {
        return Err("world geometry requires one bounded ordered point list".into());
    };
    let code = lower(text)?;
    let mut memory = Reader {
        read,
        inputs: Vec::new(),
        captured: 0,
    };
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let local = address([user[4], user[5]]);
    let draw = address([user[6], user[7]]);
    let clusters = checked_clusters(&mut memory, global, user[10], points, published_list)?;
    let mesh = memory.descriptor(local, 0x20, 1, RAW, "mesh")?;
    let vertices = checked_vertices(&mut memory, &mesh, clusters)?;
    let draws_scalars = address(words(
        memory.input(range(draw, 8, 8)?, "draw scalar pointer")?,
    ));
    let [fallback, _, uv_mode] =
        words(memory.input(range(draws_scalars, 12, 4)?, "draw selectors")?).map(f32::from_bits);
    // E09C always reads this scalar on the active vertex path. It controls
    // coefficient application only and does not gate reading either UV stream.
    if !finite(memory.input(
        at(draws_scalars, 0x5c, 4, 4)?,
        "second UV transform control",
    )?) {
        return Err("world geometry second UV transform control is nonfinite".into());
    }
    let model = memory.descriptor(local, 0x40, 1, RAW, "model matrices")?;
    let scale = memory.descriptor(local, 0x30, 1, RAW, "scale scalars")?;
    let frame = address(words(
        memory.input(at(local, 0x50, 8, 8)?, "frame pointer")?,
    ));
    if !finite(memory.input(
        model.window(0, 128, 4)?,
        "current and previous model matrices",
    )?) || !finite(memory.input(scale.window(0x44, 8, 4)?, "scale constants")?)
        || !finite(memory.input(
            at(frame, 0x160, 128, 4)?,
            "current and previous frame matrices",
        )?)
    {
        return Err("world geometry transform contains a nonfinite value".into());
    }

    let object = memory.descriptor(local, 0x10, 1, RAW, "entity selector")?;
    let entities = memory.descriptor(scene, 0x590, 48, RECORDS, "entity records")?;
    let entity = words::<1>(memory.input(object.window(0x14, 4, 4)?, "entity row index")?)[0];
    let [entity_flags, uv_row] =
        words(memory.input(entities.record(entity, 8)?, "selected entity record")?);
    let fallback_view = memory.descriptor(scene, 0x490, 8, RECORDS, "fallback table")?;
    let fallback_row = f32::from_bits(
        words::<1>(memory.input(
            fallback_view.record(entity_flags & 0xffff, 4)?,
            "selected fallback scalar",
        )?)[0],
    );
    if !fallback_row.is_finite() || !uv_mode.is_finite() || uv_mode >= 4.0 {
        return Err("world geometry entity or UV selector has undefined conversion".into());
    }
    let uv = memory.descriptor(scene, 0x300, 96, RECORDS, "UV coefficients")?;
    if uv_mode >= 0.0 {
        let row = uv.record(uv_row >> 16, 96)?;
        let offset = uv_mode as u64 * 12;
        if !finite(memory.input(at(row.start, offset, 12, 4)?, "current UV selection")?)
            || !finite(memory.input(at(row.start, offset + 48, 12, 4)?, "previous UV selection")?)
        {
            return Err("world geometry selected nonfinite UV coefficients".into());
        }
    }

    let materials = memory.descriptor(scene, 0x560, 1, RAW, "material table")?;
    let material_offset = user[11]
        .checked_add(8)
        .ok_or("E09C material offset wraps in the original shader")?;
    let slot = words::<1>(memory.input(
        materials.window(u64::from(material_offset), 4, 4)?,
        "material image index",
    )?)[0];
    let textures = memory.descriptor(global, 0x10, 32, RECORDS, "global texture table")?;
    if slot > u32::MAX >> 5 {
        return Err("E09C texture slot wraps in the original shader".into());
    }
    let descriptor_span = textures.record(slot, 32)?;
    let descriptor_guest_va = descriptor_span.start;
    let descriptor = words(memory.input(descriptor_span, "material T#")?);
    let image = TSharp(descriptor);
    if descriptor[1] & 0x3fff_ff00 != 0x0820_0000
        || descriptor[2] & !0xfff != 0
        || descriptor[3..] != [0x8000_0fac, 0, 0x0070_0000, 0, 0]
        || image.width() > 4096
        || image.is_null()
    {
        return Err("world geometry requires a verified linear RGBA8 sRGB 1D image".into());
    }
    let packed_words = address([user[8], user[9]]);
    let packed_bytes = (packed_words >> 44) << 4;
    if !(128..=MAX_PACKED_BYTES).contains(&packed_bytes) {
        return Err("world geometry packed stream exceeds its bounded descriptor".into());
    }
    let packed_va = (packed_words << 4) & (LIMIT - 1);
    let packed = memory.input(range(packed_va, packed_bytes, 16)?, "packed vertices")?;
    check_image_texels(
        packed,
        &vertices,
        image,
        if fallback_row >= 0.0 {
            fallback_row
        } else {
            fallback
        },
    )?;

    let format =
        tile::format(image.format()).ok_or("world geometry material format layout missing")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    check_secondary_uv(packed, &vertices)?;

    let source = memory.capture(
        range(
            image.base_field(),
            layout.total_size,
            u64::from(layout.base_align),
        )?,
        "material image",
    )?;
    Ok(GeometryPlan {
        code,
        inputs: memory.inputs,
        texture: Some(GeometryTexture {
            descriptor_guest_va,
            descriptor,
            guest_va: source.guest_va,
            bytes: source.bytes,
        }),
    })
}
