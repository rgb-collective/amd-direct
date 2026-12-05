//! Authenticated GS53EF geometry and bounded resources from the retired cull list.

use super::{
    GeometryPlan, LIMIT, RAW, RECORDS, Reader, View, address, at, checked_list, finite, range,
    words,
};
use crate::{
    guest_mrt_shader::matches_shader,
    guest_texture::TSharp,
    guest_world_mrt::{
        PaletteRowSelector, WorldPaletteRow,
        pixel::{PixelTexture, ReadKind},
    },
    isa::rdna2,
    tile::{self, Layout},
};
use std::{ops::Range, sync::OnceLock};

pub(in crate::guest_world_mrt) const GS_WORDS: usize = 1900;
const RETAIL_END: usize = 0x1d28 / 4;
const DEBUG_BRANCH: usize = 0x40c / 4;
const GS_SHA: [u8; 32] = [
    0xf7, 0x02, 0x14, 0x5b, 0x0a, 0x17, 0x8c, 0xe9, 0xc0, 0x45, 0x37, 0x4b, 0xed, 0x5d, 0x73, 0x9b,
    0xfa, 0x3c, 0x20, 0xf4, 0x8a, 0xfb, 0x70, 0xdb, 0xea, 0x68, 0x7f, 0x1b, 0xee, 0xbc, 0xf9, 0x54,
];
const NATIVE_SHA: [u8; 32] = [
    0xe6, 0xea, 0x2e, 0xb0, 0x8e, 0xc1, 0x7a, 0x4a, 0xdb, 0x46, 0xcb, 0x69, 0xe2, 0xb1, 0xba, 0xbe,
    0x28, 0xf6, 0x4e, 0x5b, 0xef, 0x1c, 0x48, 0xe3, 0x5f, 0x31, 0xb0, 0xf3, 0x8d, 0xc7, 0x47, 0xb7,
];

pub(in crate::guest_world_mrt) fn lower(text: &[u32]) -> Result<Vec<u32>, String> {
    if !matches_shader(text, GS_WORDS, GS_SHA) {
        return Err("GS53EF source differs from its captured original".into());
    }
    static NATIVE: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    NATIVE
        .get_or_init(|| {
            if text[DEBUG_BRANCH] != 0xbf97_0646 || text[RETAIL_END - 1] != 0xbf81_0000 {
                return Err("GS53EF debug and normal exit boundaries differ".into());
            }
            let mut retail = text.to_vec();
            retail[DEBUG_BRANCH] = 0xbf80_0000;
            retail[RETAIL_END..].fill(0xbf9f_0000);
            let native = rdna2::lower(&retail)?;
            rdna2::verify(&retail, &native)?;
            if (
                native.vgprs,
                native.mads,
                native.branches,
                native.pc_relocs,
                native.image_sample_adjustments,
            ) != (81, 269, 35, 0, 0)
                || !native.islands.is_empty()
                || !matches_shader(&native.code, 2620, NATIVE_SHA)
            {
                return Err("GS53EF native output differs from the verified lowering".into());
            }
            Ok(native.code)
        })
        .clone()
}

pub struct Gs53efMeshInput<'a> {
    pub list: &'a [u8],
    pub mesh: &'a [u8],
    pub packed: &'a [u8],
    pub remap: &'a [u8],
    pub current: &'a [u8],
    pub previous: &'a [u8],
    pub mask_rows: u32,
    pub atlas_width: u32,
}

pub struct Gs53efDecalInput<'a> {
    pub wind: &'a [u8],
    pub decals: &'a [u8],
    pub texture_slots: u32,
}

pub trait Gs53efChecks {
    /// Prove that the retired nonnegative token reaches only backed cluster/primitive,
    /// vertex/packed streams, remap/mask/matrix rows and integer atlas texels.
    fn check_mesh(&mut self, source: Gs53efMeshInput<'_>) -> Result<(), String>;

    /// Return the unique T# indices for both original wind-controlled decal loops.
    /// The loops visit [0, wind[0]) and [wind[0x2a8 / 4], 2 * wind[0x2a8 / 4]).
    /// Keep both ends within the four-row table before reading row * 0x90 + 0x8c.
    fn select_decals(&mut self, source: Gs53efDecalInput<'_>) -> Result<Vec<u32>, String>;
}

fn exact_view<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    memory: &mut Reader<F>,
    root: u64,
    offset: u64,
    [stride, count, flags]: [u32; 3],
    role: &str,
) -> Result<View, String> {
    let view = memory.descriptor(root, offset, stride, flags, role)?;
    if view.count != count {
        return Err(format!(
            "GS53EF {role} capacity differs from the captured layout"
        ));
    }
    Ok(view)
}

fn check_geometry_extents(mesh: u32, packed: u64) -> Result<(), String> {
    if matches!(
        (mesh, packed),
        (0x70, 0x210) | (0x120, 0x530) | (0x150, 0x580)
    ) {
        Ok(())
    } else {
        Err("GS53EF requires a captured mesh and packed stream extent".into())
    }
}

fn checked_image(
    memory: &mut Reader<impl FnMut(u64, &mut [u8]) -> Result<(), String>>,
    descriptor_va: u64,
    controls: [u32; 7],
    role: &str,
) -> Result<(u64, TSharp, Layout), String> {
    let image = TSharp(words(memory.input(range(descriptor_va, 32, 4)?, role)?));
    let mut actual: [u32; 7] = image.0[1..].try_into().unwrap();
    actual[0] &= !0xff;
    if actual != controls {
        return Err(format!(
            "GS53EF {role} T# layout differs from its checked role: {actual:x?}"
        ));
    }
    let format =
        tile::format(image.format()).ok_or("GS53EF T# format does not have a tile layout")?;
    let layout = Layout::new(&image.surface(format, image.max_mip() + 1, 1)?)?;
    range(
        image.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    Ok((descriptor_va, image, layout))
}

// The fixed shadow view is identical in 14 same-scene captures from the stopped run.
// The atlas and decal controls are strict candidate layouts from the proven adjacent GS175D route.
// A distinct original GS53EF T# must fail here until authenticated by a complete capture.
const SHADOW: [u32; 7] = [0xc070_0000, 0x01b4_c17f, 0x9050_0204, 0, 0x0070_0000, 0, 0];
const ATLAS: [u32; 7] = [0xc820_0000, 0x0000_003f, 0x8000_0fac, 0, 0x0070_0000, 0, 0];
const DECAL: [u32; 7] = [0xca90_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0, 0, 0];

/// The outer draw supplies the immutable list published by the matching graphics cull fence.
/// GPU selectors must run against the exact bytes retained by this plan.
pub(in crate::guest_world_mrt) fn prepare_geometry(
    text: &[u32],
    user: &[u32; 32],
    args: [u32; 4],
    published: Range<u64>,
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    checks: &mut dyn Gs53efChecks,
    select: &mut PaletteRowSelector<'_>,
) -> Result<(GeometryPlan, Vec<PixelTexture>), String> {
    let code = lower(text)?;
    if args != [1, 1, 0, 0] || user[10] & 0xf800_0000 != 0x1000_0000 {
        return Err("GS53EF requires one point and its captured cull selector".into());
    }
    let global = address([user[0], user[1]]);
    let scene = address([user[2], user[3]]);
    let frame = address([user[4], user[5]]);
    let root = address([user[6], user[7]]);
    let mut memory = Reader {
        read: |va, bytes: &mut [u8]| read(ReadKind::Ordinary, va, bytes),
        inputs: Vec::new(),
        captured: 0,
    };

    // Retain the descriptor and token bytes exactly as consumed by the retail ISA.
    let list: [u8; 4] = checked_list(&mut memory, global, user[10], 1, published, Some(select))?
        .try_into()
        .map_err(|_| "GS53EF selected list is not one complete DWORD")?;
    let mesh_view = memory.descriptor(frame, 0x40, 1, RAW, "GS53EF mesh")?;
    let packed_pointer = address([user[8], user[9]]);
    let packed_bytes = (packed_pointer >> 44) << 4;
    check_geometry_extents(mesh_view.count, packed_bytes)?;
    let mesh = memory.capture(mesh_view.extent, "GS53EF complete mesh")?;
    let packed = memory.capture(
        range((packed_pointer << 4) & (LIMIT - 1), packed_bytes, 16)?,
        "GS53EF complete packed streams",
    )?;
    let remap_view = exact_view(&mut memory, frame, 0x60, [4, 8192, RECORDS], "remap")?;
    let remap = memory.capture(remap_view.extent, "GS53EF complete remap records")?;
    let current_view = exact_view(
        &mut memory,
        frame,
        0x30,
        [64, 1, RECORDS],
        "current transform",
    )?;
    let current = memory.capture(current_view.extent, "GS53EF current transform")?;
    let previous_view = exact_view(
        &mut memory,
        frame,
        0x10,
        [64, 1, RECORDS],
        "previous transform",
    )?;
    let previous = memory.capture(previous_view.extent, "GS53EF previous transform")?;
    let mask = exact_view(&mut memory, frame, 0x70, [4, 256, RECORDS], "object mask")?;
    let mask_rows = mask.count;
    memory.input(mask.extent, "GS53EF complete object mask")?;

    let images = exact_view(
        &mut memory,
        global,
        0x10,
        [32, 0x20000, RECORDS],
        "texture table",
    )?;
    let materials = exact_view(
        &mut memory,
        scene,
        0x560,
        [1, 0x0ae0_0000, RAW],
        "material table",
    )?;
    let [atlas_index] = words(memory.input(
        materials.window(u64::from(user[11]) + 8, 4, 4)?,
        "GS53EF material atlas index",
    )?);
    let atlas_index = select(atlas_index, WorldPaletteRow::Entity, images.count)?;
    let atlas = checked_image(
        &mut memory,
        images.record(atlas_index, 32)?.start,
        ATLAS,
        "material atlas",
    )?;
    checks.check_mesh(Gs53efMeshInput {
        list: &list,
        mesh: &mesh.bytes,
        packed: &packed.bytes,
        remap: &remap.bytes,
        current: &current.bytes,
        previous: &previous.bytes,
        mask_rows,
        atlas_width: atlas.1.width(),
    })?;
    memory
        .inputs
        .extend([mesh, packed, remap, current, previous]);

    let child = address(words(
        memory.input(at(root, 0, 8, 8)?, "GS53EF draw pointer")?,
    ));
    if !finite(memory.input(at(child, 0x30, 0x2c, 4)?, "GS53EF draw controls")?) {
        return Err("GS53EF draw controls contain nonfinite values".into());
    }
    let camera = address(words(
        memory.input(at(frame, 0x90, 8, 8)?, "GS53EF camera pointer")?,
    ));
    for (offset, bytes) in [(0xc0, 0x20), (0x160, 0x80)] {
        if !finite(memory.input(at(camera, offset, bytes, 4)?, "GS53EF camera values")?) {
            return Err("GS53EF camera controls contain nonfinite values".into());
        }
    }
    let scales = exact_view(&mut memory, frame, 0x50, [1, 0x120, RAW], "position scale")?;
    memory.input(scales.window(0x44, 8, 4)?, "GS53EF position scale")?;
    let light = exact_view(
        &mut memory,
        scene,
        0x370,
        [0x800, 1, RECORDS],
        "light constants",
    )?;
    memory.input(light.window(0, 0x610, 4)?, "GS53EF sampled light controls")?;
    let samplers = exact_view(&mut memory, global, 0, [16, 128, RECORDS], "samplers")?;
    if words::<4>(memory.input(samplers.record(0x40, 16)?, "GS53EF decal sampler")?)
        != [0x92, 0x00ff_f000, 0x0a50_0000, 0]
    {
        return Err("GS53EF decal sampler differs from the checked sampler".into());
    }
    let wind_view = exact_view(
        &mut memory,
        scene,
        0x1c0,
        [0x2a8, 2, RECORDS],
        "wind constants",
    )?;
    let wind = memory.capture(wind_view.extent, "GS53EF both wind records")?;
    let decal_view = exact_view(&mut memory, scene, 0x530, [0x90, 4, RECORDS], "decals")?;
    let decals = memory.capture(decal_view.extent, "GS53EF complete decal rows")?;
    let mut slots = checks.select_decals(Gs53efDecalInput {
        wind: &wind.bytes,
        decals: &decals.bytes,
        texture_slots: images.count,
    })?;
    if slots.len() > decal_view.count as usize {
        return Err("GS53EF native decal selection exceeds the verified loop extent".into());
    }
    slots.sort_unstable();
    slots.dedup();
    memory.inputs.extend([wind, decals]);

    let shadow = checked_image(
        &mut memory,
        at(scene, 0xc90, 32, 4)?.start,
        SHADOW,
        "shadow",
    )?;
    let mut views = vec![atlas, shadow];
    for slot in slots {
        views.push(checked_image(
            &mut memory,
            images.record(slot, 32)?.start,
            DECAL,
            "decal",
        )?);
    }
    let inputs = std::mem::take(&mut memory.inputs);
    drop(memory);
    let mut textures = Vec::with_capacity(views.len());
    let mut size = 0;
    for (descriptor_va, view, layout) in views {
        size += layout.total_size;
        if size > 32 * 1024 * 1024 {
            return Err("GS53EF sampled resources exceed the checked byte budget".into());
        }
        let guest_base = view.base_field();
        let mut bytes = vec![0; layout.total_size as usize];
        read(ReadKind::SampledImage, guest_base, &mut bytes)?;
        textures.push(PixelTexture {
            descriptor_va,
            guest_base,
            descriptor: view.0,
            bytes,
        });
    }
    Ok((
        GeometryPlan {
            code,
            inputs,
            texture: None,
        },
        textures,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn words_from_file(path: impl AsRef<std::path::Path>) -> Vec<u32> {
        fs::read(path)
            .unwrap()
            .chunks_exact(4)
            .map(|word| words::<1>(word)[0])
            .collect()
    }

    struct NoGeometryProof;

    impl Gs53efChecks for NoGeometryProof {
        fn check_mesh(&mut self, _: Gs53efMeshInput<'_>) -> Result<(), String> {
            panic!("thin capture cannot supply a native mesh proof");
        }
        fn select_decals(&mut self, _: Gs53efDecalInput<'_>) -> Result<Vec<u32>, String> {
            panic!("thin capture cannot supply native decal selectors");
        }
    }

    #[test]
    fn original_shader_pair_and_thin_geometry_fail_closed() {
        let Some(shaders) = std::env::var_os("GS53EF_CAPTURE_SHADERS") else {
            return;
        };
        let shaders = std::path::PathBuf::from(shaders);
        let rejected = shaders.join("neo-rejected-queue/00104bfc0040");
        let descriptor = fs::read(shaders.join(
            "neo-cull-checkpoint-point/00104bfc0040/draw-00104c140080-028c/point-indirect-gs-list-vsharp.bin",
        )).unwrap();
        for (folder, expected_mesh, list_index) in [
            ("draw-00-00104c540080-01cc", 0x8004f48ff20u64, 0u64),
            ("draw-01-00104c540080-01f5", 0x8004f48fd40u64, 16u64),
        ] {
            let draw = rejected.join(folder);
            let program = words_from_file(draw.join("GS_53ef21894c7c1274.bin"));
            assert_eq!(lower(&program).unwrap().len(), 2620);
            let mut changed = program.clone();
            changed[DEBUG_BRANCH] ^= 1;
            assert!(lower(&changed).is_err());
            let arguments = fs::read(draw.join("indirect-draw-arguments-before.bin")).unwrap();
            let args = words::<4>(&arguments);
            let mut user = [0; 32];
            for line in fs::read_to_string(draw.join("manifest.txt"))
                .unwrap()
                .lines()
            {
                if let Some((index, value)) = line
                    .strip_prefix("GS user+")
                    .and_then(|x| x.split_once(' '))
                {
                    user[index.parse::<usize>().unwrap()] =
                        u32::from_str_radix(&value[2..], 16).unwrap();
                }
            }
            let ranges = [
                (
                    address([user[0], user[1]]),
                    fs::read(draw.join("indirect-gs-u0-before.bin")).unwrap(),
                ),
                (
                    address([user[4], user[5]]),
                    fs::read(draw.join("indirect-gs-u4-before.bin")).unwrap(),
                ),
                (0x10046fa120, descriptor.clone()),
            ];
            let list_start = 0x10746e8880;
            let list_va = list_start + list_index * 4;
            let include_controlled_list_word = std::cell::Cell::new(false);
            let mut read = |_: ReadKind, va: u64, out: &mut [u8]| {
                if let Some((start, bytes)) = ranges.iter().find(|(start, bytes)| {
                    va >= *start && va + out.len() as u64 <= *start + bytes.len() as u64
                }) {
                    let at = (va - start) as usize;
                    out.copy_from_slice(&bytes[at..at + out.len()]);
                    return Ok(());
                }
                // This word tests only progress through the range gate. The
                // earlier cull's list is unsuitable as this draw's preimage.
                if include_controlled_list_word.get() && va == list_va && out.len() == 4 {
                    out.fill(0);
                    return Ok(());
                }
                Err("no original backing in thin capture".into())
            };
            let mut select = |value: u32, role, count| {
                assert!(matches!(role, WorldPaletteRow::List));
                assert_eq!(value, user[10]);
                assert_eq!(count, 0x30000);
                Ok(23)
            };
            let result = prepare_geometry(
                &program,
                &user,
                args,
                list_start..list_va + 4,
                &mut read,
                &mut NoGeometryProof,
                &mut select,
            );
            assert!(
                result
                    .err()
                    .unwrap()
                    .contains(&format!("retired B266 list {list_va:#x}"))
            );
            let result = prepare_geometry(
                &program,
                &user,
                args,
                list_start..list_va,
                &mut read,
                &mut NoGeometryProof,
                &mut select,
            );
            assert!(result.err().unwrap().contains("selected list exceeds"));
            include_controlled_list_word.set(true);
            let result = prepare_geometry(
                &program,
                &user,
                args,
                list_start..list_va + 4,
                &mut read,
                &mut NoGeometryProof,
                &mut select,
            );
            assert!(
                result
                    .err()
                    .unwrap()
                    .contains(&format!("mesh {expected_mesh:#x}"))
            );
        }
    }
}

#[cfg(test)]
#[path = "geometry_53ef_fixture.rs"]
mod exact_fixture;
