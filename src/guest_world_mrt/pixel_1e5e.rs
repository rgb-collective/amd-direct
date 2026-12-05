//! Checked pixel resources and native lowering for E075's six-target PS1E5E.

use super::{
    BufferView, FORMATTED, Format, ImageRole, PixelPlan, PixelTexture, RAW, ReadKind, Reader,
    SAMPLERS, code_digest, describe_texture, material_tables, pointer, program_insts, rdna2,
    require, valid_range, words,
};
use crate::guest_texture::TSharp;

pub const SOURCE_DWORDS: usize = 1548;
const SOURCE_SHA: &str = "b4540835c3d058a2c0efc13515375d2031d9d60f3e94f2862af3f0d160cd27b1";
const NATIVE_SHA: &str = "ad24da09c4fee55a3bdb804469c958052e9324b39b7f293b9747504e247d4abc";
const DRAW_BYTES: usize = 0x13c;
const MATERIAL_BYTES: usize = 0x1c;
const TINT_BYTES: usize = 0x18;
const TEXTURE_COUNT: u32 = 0x2_0000;

const ADJUSTED_SAMPLES: [(usize, [u32; 2]); 7] = [
    (0x16c, [0xf080_0109, 0x0105_0608]),
    (0x4a4, [0xf080_0709, 0x0205_0506]),
    (0x5e0, [0xf080_0f09, 0x0245_050e]),
    (0x91c, [0xf080_0729, 0x0225_0808]),
    (0x9bc, [0xf080_0309, 0x0225_050e]),
    (0x9c4, [0xf080_0709, 0x0207_080e]),
    (0xbc0, [0xf080_0b09, 0x0241_0b0e]),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Ps1e5eLookup {
    /// Use the entire frame-object DWORD to select a 48-byte scene entity.
    Entity = 0,
    /// Use the high sixteen bits of entity +0x10 to select a 24-byte tint row.
    Tint = 1,
}

/// The original shader words controlling texture and layer selection.
#[derive(Clone, Copy)]
pub struct Ps1e5eTextureControls {
    pub scales: [u32; 2],
    pub direct_layer: u32,
    pub gradient: u32,
    pub packed_layers: [u32; 3],
    pub shadow: u32,
}

pub struct Ps1e5eArraySelection {
    pub slot: u32,
    /// Upper bound for every array layer the submitted shader can sample.
    pub last_layer: u32,
    pub gradient: bool,
}

pub struct Ps1e5eTextureSelection {
    /// Slots from material fields +0, +4, +0x10, +0x14 and +0x18.
    pub material: [u32; 5],
    /// Tint slots in +0x14, +0x10 order, when its signed +0xc word is nonnegative.
    pub tint: Option<[u32; 2]>,
    pub array: Option<Ps1e5eArraySelection>,
    pub shadow_e70: bool,
}

/// Radeon resource lookup for the original data tables. Offsets and slots are
/// checked against the original V#s again before the planner reads any leaf.
pub trait Ps1e5eGpuSelection {
    fn lookup(&mut self, role: Ps1e5eLookup, word: u32, byte_bound: u32) -> Result<u32, String>;

    /// Implements the branch at +0x70c (both scales 24 disables array sampling).
    /// For the active branch, truncate a nonnegative direct layer, or bound
    /// all sixteen packed candidates. Each packed word contributes two bits.
    /// The gradient T# is read only in the active array branch with a nonzero
    /// floating point gradient flag. The shadow arm uses bit 0 of state +0x214.
    fn textures(
        &mut self,
        material: &[u8; MATERIAL_BYTES],
        tint: &[u8; TINT_BYTES],
        controls: Ps1e5eTextureControls,
        texture_count: u32,
    ) -> Result<Ps1e5eTextureSelection, String>;
}

fn authenticate(text: &[u32]) -> Result<(), String> {
    require(
        text.len() == SOURCE_DWORDS && code_digest(text) == SOURCE_SHA,
        "PS1E5E differs from the authenticated pixel shader",
    )
}

fn lower_pixel(text: &[u32], samplers: &[u8; 64]) -> Result<Vec<u32>, String> {
    require(
        samplers
            .chunks_exact(16)
            .map(words::<4>)
            .eq(SAMPLERS.map(|(_, row)| row)),
        "PS1E5E fixed sampler words differ from the checked original controls",
    )?;
    let (instructions, complete) = program_insts(text);
    require(
        complete
            && instructions
                .iter()
                .filter(|(_, inst)| inst.format == Format::Mimg && inst.op == 0xa0)
                .map(|(at, inst)| (*at * 4, inst.w, inst.nsa.is_empty()))
                .eq(ADJUSTED_SAMPLES.map(|(at, raw)| (at, raw, true))),
        "PS1E5E sampler-adjustment sites differ from the checked shader",
    )?;
    let mut lowerable = text.to_vec();
    // The inline shadow adjustment stays under the standard lowerer's proof.
    // The six other sites use the fixed table rows above, each with word 3 zero.
    for (at, _) in ADJUSTED_SAMPLES.into_iter().skip(1) {
        lowerable[at / 4] &= !1;
    }
    let native = rdna2::lower(&lowerable)?;
    rdna2::verify(&lowerable, &native)?;
    require(
        native.code.len() == 1948
            && native.vgprs == 56
            && native.mads == 135
            && native.branches == 21
            && native.pc_relocs == 0
            && native.islands.is_empty()
            && native.image_sample_adjustments == 1
            && code_digest(&native.code) == NATIVE_SHA,
        "native PS1E5E differs from the audited lowering",
    )?;
    Ok(native.code)
}

fn tint_view<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    descriptor: u64,
) -> Result<BufferView, String> {
    let [lo, packed, records, flags] = words(&reader.take(descriptor, 16)?);
    let stride = packed >> 16;
    let bytes = u64::from(stride) * u64::from(records);
    let row_bytes = TINT_BYTES as u64;
    // The shader supplies a byte offset for scalar loads. Verify that a V#
    // using explicit record stride or byte extent covers complete tint rows.
    require(
        matches!((stride, flags), (24, FORMATTED) | (1, RAW))
            && bytes.is_multiple_of(row_bytes)
            && bytes <= (1 << 16) * row_bytes,
        "PS1E5E tint table differs from a checked 24-byte row layout",
    )?;
    let base = pointer(lo, packed & 0xffff);
    valid_range(base, bytes, 4)?;
    Ok(BufferView { base, bytes })
}

fn row(
    table: &BufferView,
    bytes: u32,
    select: &mut dyn Ps1e5eGpuSelection,
    role: Ps1e5eLookup,
    word: u32,
) -> Result<u64, String> {
    let offset = select.lookup(role, word, table.bytes as u32)?;
    require(
        offset.is_multiple_of(bytes),
        "PS1E5E Radeon lookup returned a misaligned row",
    )?;
    table.window(u64::from(offset), u64::from(bytes))
}

fn texture_va(table: &BufferView, slot: u32) -> Result<u64, String> {
    require(
        (1..TEXTURE_COUNT).contains(&slot),
        "PS1E5E Radeon lookup returned an invalid texture slot",
    )?;
    table.window(u64::from(slot) * 32, 32)
}

pub(in crate::guest_world_mrt) fn validate_pixel(
    text: &[u32],
    user: &[u32; 32],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    select: &mut dyn Ps1e5eGpuSelection,
) -> Result<PixelPlan, String> {
    authenticate(text)?;
    let global = pointer(user[0], user[1]);
    let scene = pointer(user[2], user[3]);
    let frame = pointer(user[4], user[5]);
    let draw_root = pointer(user[6], user[7]);
    for (base, extent) in [
        (global, 0x20),
        (scene, 0xeb0),
        (frame, 0x58),
        (draw_root, 8),
    ] {
        valid_range(base, extent, 8)?;
    }
    let mut reader = Reader {
        read: |address, data: &mut [u8]| read(ReadKind::Ordinary, address, data),
        inputs: Vec::new(),
    };
    let coefficients = reader.buffer(frame + 0x30, 1, 0x120, RAW)?;
    coefficients.read(&mut reader, &[(0x10, 0x24), (0x44, 0x10)])?;
    let matrix = reader.pointer(frame + 0x50)?;
    valid_range(matrix, 0xd0, 4)?;
    reader.take(matrix + 0xc0, 16)?;
    let object = reader.buffer(frame + 0x10, 1, 0x44, RAW)?;
    object.read(&mut reader, &[(0, 4), (0xc, 4)])?;
    let entity = reader.word(object.window(0x14, 4)?)?;
    let draw = reader.pointer(draw_root)?;
    valid_range(draw, DRAW_BYTES as u64, 4)?;
    let constants = reader.take(draw + 0xc, DRAW_BYTES - 0xc)?;
    let draw_word = |offset: usize| words::<1>(&constants[offset - 0xc..])[0];

    let state = reader.buffer(scene + 0x320, 0x7fc, 1, FORMATTED)?;
    state.read(
        &mut reader,
        &[(0xe8, 4), (0x1f8, 4), (0x218, 4), (0x224, 4)],
    )?;
    let shadow = reader.word(state.window(0x214, 4)?)?;
    let lighting = reader.buffer(scene + 0x370, 0x800, 1, FORMATTED)?;
    // These scalar loads participate in lane-dependent shading branches. The
    // table is small and the same ordered windows cover either lane outcome.
    lighting.read(
        &mut reader,
        &[(0x130, 0x18), (0x5f0, 4), (0x620, 4), (0x628, 4)],
    )?;
    let modes = reader.buffer(scene + 0x290, 16, 1, FORMATTED)?;
    modes.read(&mut reader, &[(4, 4)])?;

    let entities = reader.buffer(scene + 0x590, 48, 20_000, FORMATTED)?;
    let entity_address = row(&entities, 48, select, Ps1e5eLookup::Entity, entity)?;
    let tint_key = reader.word(entity_address + 0x10)?;
    let tints = tint_view(&mut reader, scene + 0x2c0)?;
    let tint_address = row(
        &tints,
        TINT_BYTES as u32,
        select,
        Ps1e5eLookup::Tint,
        tint_key,
    )?;
    let tint = reader.take(tint_address, TINT_BYTES)?.try_into().unwrap();

    let tables = material_tables(&mut reader, [global, scene], true)?;
    let code = lower_pixel(text, &tables.samplers)?;
    let material = reader
        .take(
            tables
                .materials
                .window(u64::from(user[11]), MATERIAL_BYTES as u64)?,
            MATERIAL_BYTES,
        )?
        .try_into()
        .unwrap();
    let controls = Ps1e5eTextureControls {
        scales: [draw_word(0xf8), draw_word(0xfc)],
        direct_layer: draw_word(0x104),
        gradient: draw_word(0x108),
        packed_layers: [draw_word(0x130), draw_word(0x134), draw_word(0x138)],
        shadow,
    };
    let selected = select.textures(&material, &tint, controls, TEXTURE_COUNT)?;
    let shadow_offset = if selected.shadow_e70 {
        state.read(&mut reader, &[(0xac, 0x18), (0x1d4, 8)])?;
        0xe70
    } else {
        state.read(&mut reader, &[(0x94, 0x18)])?;
        0xe90
    };

    let mut descriptors = vec![
        (ImageRole::Shadow, scene + shadow_offset),
        (ImageRole::LateScene, scene + 0x670),
    ];
    for (role, slot) in [
        ImageRole::MaterialSrgb,
        ImageRole::Ps1e5eMaterialNormal,
        ImageRole::MaterialProperties,
        ImageRole::MaterialBc1,
        ImageRole::Ps1e5eMaterialTail,
    ]
    .into_iter()
    .zip(selected.material)
    {
        descriptors.push((role, texture_va(&tables.textures, slot)?));
    }
    if let Some([mask, color]) = selected.tint {
        descriptors.push((
            ImageRole::MaterialProperties,
            texture_va(&tables.textures, mask)?,
        ));
        descriptors.push((
            ImageRole::MaterialSrgb,
            texture_va(&tables.textures, color)?,
        ));
    }
    if let Some(array) = &selected.array {
        descriptors.push((
            ImageRole::MaterialArray,
            texture_va(&tables.textures, array.slot)?,
        ));
        if array.gradient {
            descriptors.push((ImageRole::GradientArray, scene + 0xdf0));
        }
    }
    let views = descriptors
        .into_iter()
        .map(|(role, va)| Ok((role, va, words(&reader.take(va, 32)?))))
        .collect::<Result<Vec<_>, String>>()?;
    let Reader { inputs, .. } = reader;
    let mut textures = Vec::with_capacity(views.len());
    for (role, va, descriptor) in views {
        if matches!(role, ImageRole::MaterialArray) {
            let image = TSharp(descriptor);
            let layer = selected.array.as_ref().unwrap().last_layer;
            require(
                image.ty() == 13
                    && image.base_array() == 0
                    && layer <= 63
                    && layer <= image.depth(),
                "PS1E5E array view does not cover the Radeon-proven layer range",
            )?;
        }
        let mut texture = describe_texture(descriptor, va, role)?;
        if textures
            .iter()
            .any(|previous: &PixelTexture| previous.descriptor_va == va)
        {
            continue;
        }
        let kind = if matches!(role, ImageRole::MaterialArray | ImageRole::GradientArray) {
            ReadKind::Array
        } else {
            ReadKind::SampledImage
        };
        read(kind, texture.guest_base, &mut texture.bytes)?;
        texture.upload()?;
        textures.push(texture);
    }
    Ok(PixelPlan {
        code,
        inputs,
        textures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::PathBuf};

    struct TestOffsets(u32);

    impl Ps1e5eGpuSelection for TestOffsets {
        fn lookup(&mut self, _: Ps1e5eLookup, _: u32, _: u32) -> Result<u32, String> {
            Ok(self.0)
        }

        fn textures(
            &mut self,
            _: &[u8; MATERIAL_BYTES],
            _: &[u8; TINT_BYTES],
            _: Ps1e5eTextureControls,
            _: u32,
        ) -> Result<Ps1e5eTextureSelection, String> {
            panic!("this test must stop before texture selection")
        }
    }

    #[test]
    fn rejects_misaligned_or_out_of_range_gpu_rows_and_texture_slots() {
        let table = BufferView {
            base: 0x1000,
            bytes: 48,
        };
        let mut selector = TestOffsets(24);
        assert_eq!(
            row(&table, 24, &mut selector, Ps1e5eLookup::Tint, 0).unwrap(),
            0x1018
        );
        selector.0 = 25;
        assert!(row(&table, 24, &mut selector, Ps1e5eLookup::Tint, 0).is_err());
        selector.0 = 48;
        assert!(row(&table, 24, &mut selector, Ps1e5eLookup::Tint, 0).is_err());

        let table = BufferView {
            base: 0x4000,
            bytes: u64::from(TEXTURE_COUNT) * 32,
        };
        assert_eq!(texture_va(&table, TEXTURE_COUNT - 1).unwrap(), 0x403fe0);
        assert!(texture_va(&table, TEXTURE_COUNT).is_err());
        assert!(texture_va(&table, 0).is_err());
    }

    fn source() -> (PathBuf, Vec<u32>) {
        let capture = PathBuf::from(std::env::var_os("PS1E5E_CAPTURE").unwrap());
        let shader = fs::read(capture.join("PS_1e5e23667af7c393.bin")).unwrap();
        let code = shader
            .chunks_exact(4)
            .map(|part| words::<1>(part)[0])
            .collect();
        (capture, code)
    }

    #[test]
    #[ignore = "requires the original draw and same-run ordered sampler archive"]
    fn authenticates_original_and_verifies_native_code() {
        let (_, mut code) = source();
        let records = fs::read(std::env::var_os("PS1E5E_SAMPLERS").unwrap()).unwrap();
        let addresses = SAMPLERS.map(|(slot, _)| 0x1004279790 + u64::from(slot) * 16);
        let mut samplers = [0; 64];
        let mut seen = [false; 4];
        let mut bytes = records.as_slice();
        while !bytes.is_empty() {
            let [address, size] = std::array::from_fn(|i| {
                u64::from_le_bytes(bytes[8 * i..8 * (i + 1)].try_into().unwrap())
            });
            let (entry, rest) = bytes[16..].split_at(size as usize);
            if let Some(i) = addresses.iter().position(|&wanted| wanted == address) {
                assert_eq!(entry.len(), 16);
                samplers[i * 16..i * 16 + 16].copy_from_slice(entry);
                seen[i] = true;
            }
            bytes = rest;
        }
        assert_eq!(seen, [true; 4]);
        authenticate(&code).unwrap();
        assert_eq!(lower_pixel(&code, &samplers).unwrap().len(), 1948);
        samplers[0x1c] = 1;
        assert!(lower_pixel(&code, &samplers).is_err());
        code[0x4a4 / 4] ^= 1;
        assert!(authenticate(&code).is_err());
    }

    #[test]
    #[ignore = "requires the original shader and partial PS user roots"]
    fn original_sparse_capture_stops_before_any_unobserved_scalar_or_table_leaf() {
        let (capture, code) = source();
        let manifest = fs::read_to_string(capture.join("manifest.txt")).unwrap();
        let mut user = [0; 32];
        for (register, value) in manifest
            .lines()
            .filter_map(|line| line.strip_prefix("PS user+")?.split_once(" 0x"))
        {
            user[register.parse::<usize>().unwrap()] = u32::from_str_radix(value, 16).unwrap();
        }
        let mut archive = Vec::new();
        for user_index in [0, 2, 4, 6] {
            let bytes =
                fs::read(capture.join(format!("indirect-ps-u{user_index}-before.bin"))).unwrap();
            let va = pointer(user[user_index], user[user_index + 1]);
            archive.push((va, bytes));
        }
        let read = |kind, address: u64, dest: &mut [u8]| {
            assert!(matches!(kind, ReadKind::Ordinary));
            for (base, bytes) in &archive {
                if let Some(offset) = address.checked_sub(*base).map(|index| index as usize)
                    && let Some(source) = bytes.get(offset..offset + dest.len())
                {
                    dest.copy_from_slice(source);
                    return Ok(());
                }
            }
            Err(format!("missing original {address:#x}+{:#x}", dest.len()))
        };
        let mut selector = TestOffsets(u32::MAX);
        let error = validate_pixel(&code, &user, read, &mut selector)
            .err()
            .unwrap();
        assert_eq!(error, "missing original 0x104c889c40+0x24");
    }
}
