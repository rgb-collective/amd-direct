//! C94D resources and native lowering for the grouped NGG single-sample raster profile.

use super::{
    FORMATTED, PixelPlan, PixelTexture, RAW, ReadKind, Reader, code_digest, pointer, rdna2,
    require, valid_range, words,
};
use crate::{
    guest_texture::{TSharp, TextureUpload},
    tile::{self, Layout},
};
use std::collections::BTreeSet;

pub const SOURCE_DWORDS: usize = 928;
const SOURCE_SHA: &str = "d79051db880d2209af8c8e614d5d457ef47f635249cda649584c05a1cf8c4562";
const NATIVE_SHA: &str = "2c87480deb7b53ba51a24c95d88826f9555e193f92284dc73ad1490f17c7b104";
const ADJUSTED_SAMPLES: [(usize, u32); 12] = [
    (0x0e8, 0xf094_0309),
    (0x18c, 0xf094_0309),
    (0x244, 0xf094_0309),
    (0x358, 0xf080_0f09),
    (0x39c, 0xf080_0709),
    (0x3e0, 0xf080_0f09),
    (0x5b4, 0xf080_0f09),
    (0x5e8, 0xf080_0709),
    (0x61c, 0xf080_0f09),
    (0x81c, 0xf080_0f09),
    (0x850, 0xf080_0709),
    (0x884, 0xf080_0f09),
];

const OBJECT_RECORDS: u32 = 0x400;
const MATERIAL_RECORDS: u32 = 5 * OBJECT_RECORDS;
const IMAGE_RECORDS: u32 = 0x20000;
const MATERIAL_SELECTION_BATCH: usize = 129;
const INLINE_TEXTURE_CONTROLS: [u32; 7] =
    [0xcb10_0000, 0x003f_c03f, 0x9056_022c, 0, 0x0070_0060, 0, 0];

/// Return the three selected image slots per original object ID in the given order.
/// Implementations must prove the selection on Radeon using these immutable 4-byte material
/// records and the image table extent. The caller retains exactly the same material snapshot.
pub type MaterialSelector<'a> = dyn FnMut(&[u32], &[u8], u32) -> Result<Vec<[u32; 3]>, String> + 'a;

/// The caller must supply every possible flat PARAM8 ID from the native GS proof for this
/// draw. This includes ID zero, since the GS can use the default PARAM8 export. The native
/// pipeline must select the verified C94D single-sample raster and ancillary layout.
pub(in super::super) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    object_ids: &[u32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select_materials: &mut MaterialSelector<'_>,
) -> Result<PixelPlan, String> {
    let code = lower_pixel(text)?;
    require(
        object_ids.first() == Some(&0)
            && object_ids.windows(2).all(|w| w[0] < w[1])
            && object_ids.last().is_some_and(|&last| last < OBJECT_RECORDS),
        "C94D GS candidates are not a bounded ordered set including default object zero",
    )?;
    let [global, scene, local] = [0, 2, 4].map(|index| pointer(user[index], user[index + 1]));
    valid_range(global, 0x20, 4)?;
    valid_range(scene, 0x11a8, 4)?;
    valid_range(local, 0x88, 4)?;
    let mut reader = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
    };

    let image_table = reader.buffer(global + 0x10, 32, IMAGE_RECORDS, FORMATTED)?;
    let material = reader.buffer(scene + 0xf0, 4, MATERIAL_RECORDS, FORMATTED)?;
    let objects = reader.buffer(scene, 64, OBJECT_RECORDS, FORMATTED)?;
    let local_flags = reader.buffer(local, 1, 0x80, RAW)?;
    local_flags.read(&mut reader, &[(0, 4)])?;
    let coefficients = reader.buffer(local + 0x40, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(8, 8), (0x44, 8)])?;
    let scene_state = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    scene_state.read(&mut reader, &[(0x52c, 4), (0x5f0, 4)])?;
    let frame = reader.pointer(local + 0x80)?;
    reader.take(frame + 0xa0, 16)?;
    let scene_values = reader.pointer(scene + 0x11a0)?;
    reader.take(scene_values + 0x20, 24)?;

    let materials = reader.take(material.base, material.bytes as usize)?;
    let slots = select_slots(object_ids, &materials, select_materials)?;
    for &id in object_ids {
        let row = u64::from(id) * 64;
        // These are the exact union of the scene object loads at +0xab8, +0xbc0 and +0xc74.
        objects.read(&mut reader, &[(row + 0x18, 4), (row + 0x24, 20)])?;
    }

    let mut descriptors = Vec::with_capacity(slots.len() + 1);
    // +0xbb8 samples the inline BC5 image when the original object scalar allows it.
    // Retain the real image for every draw so no host-side branch evaluation is required.
    descriptors.push((local + 0x60, words(&reader.take(local + 0x60, 32)?), true));
    for slot in slots {
        let va = image_table.window(u64::from(slot) * 32, 32)?;
        descriptors.push((va, words(&reader.take(va, 32)?), false));
    }
    let inputs = reader.inputs;
    let textures = descriptors
        .into_iter()
        .map(|(va, descriptor, inline)| {
            capture_texture(va, descriptor, inline, |address, bytes| {
                read(ReadKind::SampledImage, address, bytes)
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

fn select_slots(
    object_ids: &[u32],
    materials: &[u8],
    select: &mut MaterialSelector<'_>,
) -> Result<BTreeSet<u32>, String> {
    let mut slots = BTreeSet::new();
    for batch in object_ids.chunks(MATERIAL_SELECTION_BATCH) {
        let selected = select(batch, materials, IMAGE_RECORDS)?;
        slots.extend(checked_slots(batch, selected)?);
    }
    Ok(slots)
}

fn checked_slots(object_ids: &[u32], selected: Vec<[u32; 3]>) -> Result<BTreeSet<u32>, String> {
    require(
        selected.len() == object_ids.len()
            && selected.iter().flatten().all(|&slot| slot < IMAGE_RECORDS),
        "C94D Radeon material selection differs from its checked result layout",
    )?;
    Ok(selected.into_iter().flatten().collect())
}

fn capture_texture(
    descriptor_va: u64,
    descriptor: [u32; 8],
    inline: bool,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<PixelTexture, String> {
    // RDNA2 samples an all-zero resource as unbound. Keep the original T# in
    // the mirrored table so the shader can sample it without an upload.
    if !inline && descriptor == [0; 8] {
        return Ok(PixelTexture {
            descriptor_va,
            guest_base: 0,
            descriptor,
            bytes: Vec::new(),
        });
    }
    let capture = |error: String| format!("C94D image at {descriptor_va:#x}: {error}");
    let bytes = texture_bytes(descriptor, inline).map_err(&capture)?;
    let mut texture = PixelTexture {
        descriptor_va,
        guest_base: TSharp(descriptor).base_field(),
        descriptor,
        bytes: vec![0; bytes],
    };
    read(texture.guest_base, &mut texture.bytes).map_err(&capture)?;
    texture.upload().map_err(&capture)?;
    Ok(texture)
}

fn texture_bytes(descriptor: [u32; 8], inline: bool) -> Result<usize, String> {
    let view = TSharp(descriptor);
    let base = view.base_field();
    let extent = [view.width(), view.height()];
    if inline {
        let [_, base_hi, size, levels, array, perf, aux, metadata] = descriptor;
        require(
            [base_hi & !0xff, size, levels, array, perf, aux, metadata] == INLINE_TEXTURE_CONTROLS,
            "inline T# differs from the checked BC5 view",
        )?;
    }
    // All C94D MIMG instructions use IMG_2D. These upload paths retain the descriptor's
    // selectors, format and visible mip bounds and reject arrays, MSAA and unresolved DCC.
    require(
        view.ty() == 9 && !view.is_null(),
        "C94D needs a bound non-array 2D image",
    )?;
    let bytes = match view.format() {
        22 | 23 | 130 => {
            TextureUpload::standard_uncompressed_capture_bytes(descriptor, base, extent)?
        }
        56 => {
            TextureUpload::validate_rgba8_layout(descriptor, base, extent)?;
            require(
                descriptor[4] == 0 && descriptor[6] == 0 && descriptor[7] == 0,
                "C94D RGBA8 needs standard pitch and no metadata",
            )?;
            let format =
                tile::format(56).ok_or("C94D RGBA8 format is missing from the tile table")?;
            Layout::new(&view.surface(format, 1, 1)?)?.total_size
        }
        169 | 170 => TextureUpload::world_bc1_capture_bytes(view, base, extent)?,
        174 | 175 | 177 | 181 | 182 => {
            TextureUpload::block_compressed_capture_bytes(descriptor, base, extent)?
        }
        _ => return Err("unsupported C94D sampled image format".into()),
    };
    require(
        bytes <= 4 * 1024 * 1024,
        "C94D image exceeds the checked world capture limit",
    )?;
    Ok(bytes as usize)
}

fn lower_pixel(text: &[u32]) -> Result<Vec<u32>, String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "C94D pixel shader differs from its authenticated capture",
    )?;
    let mut normalized = text.to_vec();
    // On the checked wave64 single-sample raster, ancillary sample ID is zero for active
    // lanes and WQM helpers. The authentic s19 calculation consequently yields zero
    // for both the bias samples and the ordinary samples using s[16:19]. Clearing the
    // adjustment flag retains the bias coordinate and the original sampler registers.
    for (offset, expected) in ADJUSTED_SAMPLES {
        let instruction = &mut normalized[offset / 4];
        if *instruction != expected {
            return Err(format!("C94D adjustment opcode differs at {offset:#x}"));
        }
        *instruction &= !1;
    }
    let lowered = rdna2::lower(&normalized)?;
    rdna2::verify(&normalized, &lowered)?;
    require(
        (
            lowered.code.len(),
            lowered.vgprs,
            lowered.mads,
            lowered.branches,
            lowered.pc_relocs,
            lowered.image_sample_adjustments,
        ) == (1008, 39, 9, 28, 0, 0)
            && lowered.islands.is_empty()
            && code_digest(&lowered.code) == NATIVE_SHA,
        "C94D native shader differs from the verified single-sample program",
    )?;
    Ok(lowered.code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_all_gpu_selected_slots_and_rejects_incomplete_results() {
        let ids = [0, 688];
        let selected = vec![[11; 3], [0x5f75, 0x5f76, 0x5f77]];
        assert_eq!(
            checked_slots(&ids, selected.clone()).unwrap(),
            BTreeSet::from([11, 0x5f75, 0x5f76, 0x5f77]),
        );
        assert!(checked_slots(&ids, selected[..1].to_vec()).is_err());
        assert!(checked_slots(&ids, vec![[11; 3], [0, 1, IMAGE_RECORDS]]).is_err());
    }

    #[test]
    fn preserves_material_slots_across_gpu_batches() {
        let object_ids: Vec<_> = (0..140).collect();
        let mut batches = Vec::new();
        let slots = select_slots(&object_ids, &[], &mut |ids, _, _| {
            batches.push(ids.len());
            Ok(ids.iter().map(|&id| [id, 1024, 1025]).collect())
        })
        .unwrap();
        assert_eq!(batches, [129, 11]);
        assert_eq!(slots, object_ids.into_iter().chain([1024, 1025]).collect());
    }

    #[test]
    fn inline_image_uses_original_bc5_layout() {
        let mut descriptor = [
            0x0611_e140,
            0xcb10_0008,
            0x003f_c03f,
            0x9056_022c,
            0,
            0x70_0060,
            0,
            0,
        ];
        assert_eq!(texture_bytes(descriptor, true).unwrap(), 0x16_000);
        descriptor[3] ^= 1 << 12;
        assert!(texture_bytes(descriptor, true).is_err());
    }

    #[test]
    fn retains_original_unbound_table_descriptor_without_upload() {
        let descriptor_va = 0x8000;
        let check = |descriptor, inline| {
            capture_texture(descriptor_va, descriptor, inline, |_, _| {
                panic!("unbound or malformed descriptor tried to read image backing")
            })
        };
        let captured = check([0; 8], false).unwrap();
        assert_eq!(captured.descriptor_va, descriptor_va);
        assert_eq!(captured.descriptor, [0; 8]);
        assert_eq!(captured.guest_base, 0);
        assert!(captured.bytes.is_empty());
        assert!(check([0; 8], true).is_err());
        let mut partial = [0; 8];
        partial[7] = 1;
        assert!(check(partial, false).is_err());
    }
}
