//! Native two-stream skinning with the observed two-dimensional terrain inputs.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, ops::Range, sync::OnceLock, time::Duration};

pub use crate::guest_skin::Request;

pub const SHADER_BYTES: usize = 4208 * 4;
pub const A6CE_SHADER_BYTES: usize = 3512 * 4;
pub const SHADER_8CA3_BYTES: usize = 4296 * 4;
pub const SHADER_96C2_BYTES: usize = 3576 * 4;
pub const SHADER_412D_BYTES: usize = 4744 * 4;
pub const RSRC: [u32; 3] = [0x402c_0307, 0x8c, 0];
pub const PACKED_RSRC: [u32; 3] = [0x402c_030a, 0x8c, 0];
pub const MAX_GROUPS: u32 = groups_for_input_budget(56);
pub const A6CE_MAX_GROUPS: u32 = groups_for_input_budget(32);
pub const MAX_8CA3_GROUPS: u32 = groups_for_input_budget(48);
pub const MAX_96C2_GROUPS: u32 = groups_for_input_budget(48);
pub const MAX_412D_GROUPS: u32 = groups_for_input_budget(32);
const DIGEST: &str = "24f019b0c461d9638ee312179cfddd5b4d2e0dcb9bc52e9dd7a8b3c6b31bb434";
const A6CE_DIGEST: &str = "bee152f0010252a29fb7dfffa39947e031adead74a32b428567d6ea61da34bdb";
const DIGEST_8CA3: &str = "063696d0f5182d8d648a2dd8ac33b196f49d1b02db1f02bc0df542e124f2fdf9";
const DIGEST_96C2: &str = "99c0821208717970e1a0681701328470eca4281d218b0e49fcc9f1f104e439dc";
const DIGEST_412D: &str = "aa20f9436e55b00aa6e9f0b5d4a74714b6657628a01f4a9418d3604ccc36c38a";
const PAGE: usize = 4096;
const HEADER: usize = 32;
const POSITION: usize = 8;
const PREVIOUS: usize = 12;
const RAW: u32 = 0x3000_5004;
const FORMATTED: u32 = 0x5204;
const U16_UINT: u32 = 0xb204;
const MAX_SHADER_INPUT_BYTES: usize = 2 * 1024 * 1024;

// Mandatory mesh streams give an outer group bound even when the optional
// visibility stream is empty. The reader checks the actual sum of all windows.
const fn groups_for_input_budget(min_bytes_per_vertex: u32) -> u32 {
    (MAX_SHADER_INPUT_BYTES as u32 / min_bytes_per_vertex).div_ceil(32)
}
const MAX_PAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_WINDOWS: usize = 1024;
const GUARD: u8 = 0xa7;
const VA_LIMIT: u64 = 1 << 48;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Program {
    Wide7585,
    CompactA6ce,
    Terrain8ca3,
    Compact96c2,
    Compact412d,
}

struct Window {
    address: u64,
    bytes: Vec<u8>,
}

impl Window {
    fn range(&self) -> Range<u64> {
        self.address..self.address + self.bytes.len() as u64
    }
}

pub struct Plan {
    code: &'static rdna2::Lowered,
    request: Request,
    output: Range<u64>,
    output_mode: u32,
    hidden: Vec<bool>,
    pass: u64,
    job: u64,
    windows: Vec<Window>,
    textures: Vec<Range<u64>>,
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }

    /// Owned heap capacity of the sealed plan. Texture backing is fetched
    /// during execution and the lowered program is shared.
    pub fn retained_heap_bytes(&self) -> usize {
        self.hidden.capacity()
            + self.windows.capacity() * size_of::<Window>()
            + self
                .windows
                .iter()
                .map(|window| window.bytes.capacity())
                .sum::<usize>()
            + self.textures.capacity() * size_of::<Range<u64>>()
    }

    /// The checked sampled-storage bindings, empty for the verified all-hidden 7585 mode 0x41.
    pub fn textures(&self) -> impl ExactSizeIterator<Item = Range<u64>> + '_ {
        self.textures.iter().cloned()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn put_words(out: &mut [u8], data: &[u32]) {
    for (bytes, word) in out.chunks_exact_mut(4).zip(data) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(va: u64, bytes: usize, align: u64) -> Result<Range<u64>, String> {
    let end = va
        .checked_add(bytes as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("terrain skin resource exceeds 48-bit addressing")?;
    if va < PAGE as u64 || !va.is_multiple_of(align) || bytes == 0 {
        return Err("terrain skin resource is null, misaligned or empty".into());
    }
    Ok(va..end)
}

fn size(span: &Range<u64>) -> usize {
    (span.end - span.start) as usize
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn output_descriptor_offset(mode: u32) -> u64 {
    if mode & 3 == 0 { 0x260 } else { 0x270 }
}

struct View {
    allocation: Range<u64>,
    stride: usize,
    records: u32,
}

impl View {
    fn parse(raw: &[u8], stride: usize, flags: u32) -> Result<Self, String> {
        let [lo, hi, records, control] = words(raw);
        if hi >> 16 != stride as u32 || control != flags {
            return Err("terrain skin V# differs from the audited layout".into());
        }
        let bytes = (records as usize)
            .checked_mul(stride)
            .ok_or("terrain skin V# extent overflow")?;
        Ok(Self {
            allocation: range(
                address([lo, hi & 0xffff]),
                bytes,
                if stride == 2 { 2 } else { 4 },
            )?,
            stride,
            records,
        })
    }

    fn bytes(&self, offset: usize, bytes: usize) -> Result<Range<u64>, String> {
        if offset > size(&self.allocation) || bytes > size(&self.allocation) - offset {
            return Err("terrain skin read exceeds its V#".into());
        }
        range(self.allocation.start + offset as u64, bytes, 1)
    }

    fn element(&self, index: u32, within: usize, bytes: usize) -> Result<Range<u64>, String> {
        if index >= self.records || within > self.stride || bytes > self.stride - within {
            return Err("terrain skin record index or window exceeds its V#".into());
        }
        let offset = index as usize * self.stride + within;
        if offset > u32::MAX as usize {
            return Err("terrain skin record offset exceeds the shader's 32-bit operand".into());
        }
        self.bytes(offset, bytes)
    }
}

struct Reader<F> {
    read: F,
    windows: Vec<Window>,
    bytes: usize,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Reader<F> {
    fn take(&mut self, span: Range<u64>) -> Result<Vec<u8>, String> {
        let len = size(&span);
        if self.windows.len() == MAX_WINDOWS || len > MAX_SHADER_INPUT_BYTES - self.bytes {
            return Err("terrain skin exceeds its checked scalar/mesh capture budget".into());
        }
        let mut bytes = vec![0; len];
        (self.read)(span.start, &mut bytes)?;
        self.bytes += len;
        self.windows.push(Window {
            address: span.start,
            bytes: bytes.clone(),
        });
        Ok(bytes)
    }

    fn root(&mut self, root: u64, offset: u64, bytes: usize) -> Result<Vec<u8>, String> {
        let va = root
            .checked_add(offset)
            .ok_or("terrain skin pointer overflow")?;
        self.take(range(va, bytes, 4)?)
    }

    fn item(
        &mut self,
        view: &View,
        index: u32,
        at: usize,
        bytes: usize,
    ) -> Result<Vec<u8>, String> {
        self.take(view.element(index, at, bytes)?)
    }
}

struct WidePose {
    bases: [u32; 4],
    weight_bias: [u32; 4],
    views: [View; 2],
}

impl WidePose {
    fn capture_records<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
        &self,
        reader: &mut Reader<F>,
        primary_joints: &[u8],
    ) -> Result<(), String> {
        let mut transforms = BTreeSet::new();
        let mut weights = BTreeSet::new();
        for record in primary_joints.chunks_exact(16) {
            let words: [u32; 4] = words(record);
            let mode = (words[3] >> 20) & 0xf;
            if words[3] >> 24 != 0xb2 || !(1..=4).contains(&mode) {
                continue;
            }
            let mode = (mode - 1) as usize;
            // The 7585 and 8CA3 shaders use the same order for pose bases
            // and packed weight biases.
            let base = self.bases[mode];
            if base == u32::MAX {
                continue;
            }
            for word in &words[..3] {
                let index = (word >> 20)
                    .checked_sub(1)
                    .ok_or("wide terrain skin reached a zero encoded pose index")?;
                transforms.insert(
                    base.checked_add(index)
                        .ok_or("wide terrain skin pose record index overflow")?,
                );
                weights.insert(
                    self.weight_bias[mode]
                        .checked_add(index >> 4)
                        .and_then(|bias| base.checked_add(bias))
                        .ok_or("wide terrain skin packed weight record index overflow")?,
                );
            }
        }
        for index in transforms {
            reader.item(&self.views[0], index, 0, 16)?;
            reader.item(&self.views[1], index, 0, 16)?;
        }
        for index in weights {
            reader.item(&self.views[1], index, 0, 16)?;
        }
        Ok(())
    }
}

fn wide_pose<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    local: u64,
) -> Result<Option<WidePose>, String> {
    let pose = address(words(&reader.root(local, 0x68, 8)?));
    let bases = words(&reader.root(pose, 0, 16)?);
    if bases != [u32::MAX; 4] {
        let weights = reader.root(pose, 0x10, 0x20)?;
        let modes = reader.root(pose, 0x40, 12)?;
        require(
            words::<2>(&modes) == [0; 2] && finite(&modes[8..]) && finite(&weights[..16]),
            "active wide terrain pose controls differ from the measured packed-weight path",
        )?;
        let a = View::parse(&reader.root(local, 0x10, 16)?, 16, FORMATTED)?;
        let b = View::parse(&reader.root(local, 0x20, 16)?, 16, FORMATTED)?;
        require(
            [&a, &b]
                .into_iter()
                .all(|view| view.records == 0x28000 && view.allocation.start.is_multiple_of(16))
                && !overlaps(&a.allocation, &b.allocation),
            "active wide terrain pose V# differs from the measured layout",
        )?;
        return Ok(Some(WidePose {
            bases,
            weight_bias: words(&weights[16..]),
            views: [a, b],
        }));
    }

    // The original clears EXEC before the first indexed pose access.
    for offset in [0x10, 0x20] {
        let raw = reader.root(local, offset, 16)?;
        if raw == [0; 16] {
            continue;
        }
        let view = View::parse(&raw, 16, FORMATTED)?;
        require(
            view.records == 0x28000 && view.allocation.start.is_multiple_of(16),
            "wide terrain dormant pose V# differs from the measured layout",
        )?;
    }
    Ok(None)
}

fn finite(words: &[u8]) -> bool {
    words
        .chunks_exact(4)
        .all(|w| f32::from_bits(words_le(w)).is_finite())
}

fn words_le(bytes: &[u8]) -> u32 {
    words::<1>(bytes)[0]
}

fn require(condition: bool, label: &'static str) -> Result<(), String> {
    if condition { Ok(()) } else { Err(label.into()) }
}

fn shader(request: &Request, bytes: &[u8]) -> Result<(Program, &'static rdna2::Lowered), String> {
    static CODE_7585: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static CODE_A6CE: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static CODE_8CA3: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static CODE_96C2: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static CODE_412D: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    let (program, rsrc, max_groups, digest, code, shape) = match bytes.len() {
        SHADER_BYTES => (
            Program::Wide7585,
            RSRC,
            MAX_GROUPS,
            DIGEST,
            &CODE_7585,
            (6144, 65, 709, 108),
        ),
        A6CE_SHADER_BYTES => (
            Program::CompactA6ce,
            RSRC,
            A6CE_MAX_GROUPS,
            A6CE_DIGEST,
            &CODE_A6CE,
            (5128, 65, 577, 101),
        ),
        SHADER_8CA3_BYTES => (
            Program::Terrain8ca3,
            PACKED_RSRC,
            MAX_8CA3_GROUPS,
            DIGEST_8CA3,
            &CODE_8CA3,
            (6104, 89, 672, 104),
        ),
        SHADER_96C2_BYTES => (
            Program::Compact96c2,
            PACKED_RSRC,
            MAX_96C2_GROUPS,
            DIGEST_96C2,
            &CODE_96C2,
            (5064, 88, 540, 97),
        ),
        SHADER_412D_BYTES => (
            Program::Compact412d,
            PACKED_RSRC,
            MAX_412D_GROUPS,
            DIGEST_412D,
            &CODE_412D,
            (7128, 86, 860, 127),
        ),
        _ => {
            return Err(
                "terrain skin shader length differs from the authenticated programs".into(),
            );
        }
    };
    require(
        request.rsrc == rsrc
            && request.threads == [32, 1, 1]
            && request.initiator == 0x8041
            && request.groups[1..] == [1, 1]
            && (1..=max_groups).contains(&request.groups[0])
            && format!("{:x}", Sha256::digest(bytes)) == digest,
        "terrain skin requires an authenticated wave32 dispatch",
    )?;
    code.get_or_init(|| {
        let original: Vec<_> = bytes.chunks_exact(4).map(words_le).collect();
        let code = rdna2::lower(&original)?;
        rdna2::verify(&original, &code)?;
        require(
            (code.code.len(), code.vgprs, code.mads, code.branches) == shape
                && code.pc_relocs == 0
                && code.image_sample_adjustments == 0
                && code.islands.is_empty(),
            "terrain skin lowering differs from the audited ISA",
        )?;
        Ok(code)
    })
    .as_ref()
    .map(|code| (program, code))
    .map_err(Clone::clone)
}

fn texture(raw: &[u8], expected: [u32; 5], bytes: usize) -> Result<Range<u64>, String> {
    let t = TSharp(words(raw));
    let [
        _,
        hi,
        width_height,
        control,
        layers,
        mips,
        compression,
        metadata,
    ] = t.0;
    require(
        [hi & !0xff, width_height, control, layers, mips] == expected
            && compression == 0
            && metadata == 0
            && t.tile_mode() == tile::S_4KB
            && tile::same_on_every_gfx10(t.tile_mode()),
        "terrain skin T# differs from its authenticated physical profile",
    )?;
    let format = tile::format(t.format()).ok_or("unknown terrain skin T# format")?;
    let surface = t.surface(format, t.max_mip() + 1, 1)?;
    let layout = tile::Layout::new(&surface)?;
    require(
        layout.total_size == bytes as u64 && layout.base_align == PAGE as u32,
        "terrain skin computed an unexpected texture backing",
    )?;
    range(t.base_field(), bytes, PAGE as u64)
}

fn capture_mesh<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    program: Program,
    job: &[u32; 23],
    global: &View,
    palette: &View,
    joint_width: usize,
    pose: Option<WidePose>,
) -> Result<Vec<u8>, String> {
    let vertices = job[14] as usize;
    let mesh = View::parse(&reader.item(global, job[16], 0, 16)?, 1, RAW)?;
    let remap = View::parse(&reader.item(global, job[17], 0, 16)?, 2, U16_UINT)?;
    let header = reader.take(mesh.bytes(0x60, 28)?)?;
    require(
        words_le(&header[12..]) <= 2 && finite(&header[..12]) && finite(&header[16..]),
        "terrain skin mesh quantization header is invalid",
    )?;
    let mut ids = BTreeSet::new();
    let mut selectors = Vec::new();
    for (slot, width) in [
        (0, 8),
        (1, 4),
        (2, 4),
        (3, joint_width),
        (4, 4),
        (5, joint_width),
        (6, 4),
        (7, 16),
        (20, 4),
    ] {
        if slot == 2 && job[2] == 0 {
            continue;
        }
        if slot == 7 && !matches!(program, Program::Terrain8ca3 | Program::Compact96c2) {
            continue;
        }
        let offset = (job[slot] >> 8) as usize;
        require(
            job[slot] as u8 as usize == width && offset.is_multiple_of(4),
            "terrain skin mesh stream has an unexpected width or alignment",
        )?;
        let bytes = reader.take(mesh.bytes(offset, vertices * width)?)?;
        if slot == 3
            && let Some(pose) = &pose
        {
            pose.capture_records(reader, &bytes)?;
        }
        match slot {
            2 => selectors = bytes,
            3 | 5 if joint_width == 16 => {
                ids.extend(bytes.chunks_exact(4).map(|w| words_le(w) & 0xfff));
            }
            3 | 5 => ids.extend(bytes.into_iter().map(u32::from)),
            _ => {}
        }
    }
    let mut bones = BTreeSet::new();
    for id in ids {
        let index = id
            .checked_add(job[12])
            .ok_or("terrain skin remap index overflow")?;
        let bits = reader.item(&remap, index, 0, 2)?;
        bones.insert(u32::from(u16::from_le_bytes(bits.try_into().unwrap())) & 0xfff);
    }
    for base in [job[10], job[11]] {
        for &bone in &bones {
            let index = base
                .checked_add(bone)
                .ok_or("terrain skin palette index overflow")?;
            let matrix = reader.item(palette, index, 0, 48)?;
            require(finite(&matrix), "terrain skin palette matrix is nonfinite")?;
        }
    }
    Ok(selectors)
}

fn visibility<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    pass: &[u8],
    job: &[u32; 23],
    selectors: &[u8],
) -> Result<Vec<bool>, String> {
    let metadata = View::parse(&pass[0x90..], 48, FORMATTED)?;
    let entities = View::parse(pass, 0x1a0, FORMATTED)?;
    let entity = words_le(&reader.item(&metadata, job[15], 0x1c, 4)?) >> 16;
    let entity_data = reader.item(&entities, entity, 0x78, 0x24)?;
    require(
        words_le(&entity_data[4..]) == 0,
        "terrain skin requires its measured active 2D entity mode",
    )?;
    let control = words_le(&reader.item(&entities, entity, 0xa0, 4)?);
    let mut hidden = vec![false; job[14] as usize];
    if control as i32 >= 0 && !selectors.is_empty() && job[8..10] != [u32::MAX; 2] {
        let masks = View::parse(&pass[0x60..], 1280, FORMATTED)?;
        for (channel, &slot) in job[8..10].iter().enumerate() {
            if slot == u32::MAX {
                continue;
            }
            require(
                slot <= 19,
                "terrain skin visibility slot exceeds its channel",
            )?;
            let mask = reader.item(&masks, control, channel * 640 + slot as usize * 32, 32)?;
            for (i, dest) in hidden.iter_mut().enumerate() {
                if let Some(bit) = selectors[i * 4 + channel].checked_sub(1) {
                    *dest |= mask[usize::from(bit / 8)] & (1 << (bit % 8)) != 0;
                }
            }
        }
    }
    Ok(hidden)
}

fn is_hidden_7585(selectors: &[u32], hidden: &[bool]) -> bool {
    selectors == [4, 4] && !hidden.is_empty() && hidden.iter().all(|&vertex| vertex)
}

fn terrain<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reader: &mut Reader<F>,
    program: Program,
    global: u64,
    local: u64,
    pass: &[u8],
    job: &[u32; 23],
) -> Result<[Range<u64>; 7], String> {
    let mode = View::parse(&pass[0x50..], 0x800, FORMATTED)?;
    let mode = reader.take(mode.bytes(0x51c, 0x210)?)?;
    require(
        words_le(&mode) == 0x3f80_0000 && words_le(&mode[0x20c..]) == 0,
        "terrain skin requires the measured enabled terrain and disabled 3D slope branches",
    )?;
    let controls = View::parse(&pass[0x30..], 0x2a8, FORMATTED)?;
    let controls = reader.take(controls.bytes(0, 0x280)?)?;
    require(
        words_le(&controls) == 2 && words_le(&controls[0x11c..]) == 2,
        "terrain skin requires two field and material records",
    )?;
    let parameters = View::parse(&pass[0x20..], 1, RAW)?;
    let mut terrain_parameters = [0; 2];
    for (bits, offset) in terrain_parameters.iter_mut().zip([0xecc, 0xedc]) {
        let at = job[22]
            .checked_add(offset)
            .ok_or("terrain skin parameter offset overflow")?;
        let value = reader.take(parameters.bytes(at as usize, 4)?)?;
        require(finite(&value), "terrain skin parameter is nonfinite")?;
        *bits = words_le(&value);
    }
    match program {
        Program::Wide7585 => {}
        Program::CompactA6ce => require(
            matches!(terrain_parameters, [0, 0] | [0, 0x3f00_0000]),
            "A6CE terrain parameters differ from the measured pairs",
        )?,
        Program::Terrain8ca3 | Program::Compact96c2 | Program::Compact412d => {
            // The shader uses these as normalized displacement and phase controls.
            // Its packed-byte fallback supplies values in the same closed interval.
            require(
                terrain_parameters
                    .into_iter()
                    .all(|bits| (0.0..=1.0).contains(&f32::from_bits(bits))),
                "terrain displacement and phase must be normalized",
            )?;
        }
    }
    let matrix = View::parse(&reader.root(local, 0x40, 16)?, 1, RAW)?;
    let matrix = reader.take(matrix.bytes(0, 128)?)?;
    let nested = address(words(&reader.root(local, 0x60, 8)?));
    let origin = reader.root(nested, 0xc0, 16)?;
    require(
        finite(&matrix) && finite(&origin),
        "terrain skin transform is nonfinite",
    )?;
    let fields = View::parse(&pass[0x40..], 60, FORMATTED)?;
    let fields = reader.take(fields.bytes(0, 120)?)?;
    require(
        finite(&fields),
        "terrain skin field table contains nonfinite coefficients",
    )?;
    let materials = View::parse(&pass[0x80..], 144, FORMATTED)?;
    let materials = reader.take(materials.bytes(0, 288)?)?;
    let table = View::parse(&reader.root(global, 0x10, 16)?, 32, FORMATTED)?;
    let slots = [
        words_le(&materials[0x8c..]),
        words_le(&materials[144 + 0x8c..]),
    ];
    require(
        slots[0] != slots[1],
        "terrain skin material slots unexpectedly alias",
    )?;
    let bc1 = [0xca90_0000, 0x00ff_c0ff, 0x905a_0fac, 0, 0x0070_00a0];
    Ok([
        texture(
            &pass[0x140..],
            [0xc070_0000, 0x01b4_c17f, 0x9050_0204, 0, 0x0070_0000],
            5_406_720,
        )?,
        texture(
            &pass[0x160..],
            [0xca90_0000, 0x001f_c01f, 0x9055_0fac, 0, 0x0070_0050],
            12_288,
        )?,
        texture(
            &pass[0x1a0..],
            [0xc070_0000, 0x000f_c00f, 0xd050_0204, 31, 0x0070_0000],
            262_144,
        )?,
        texture(
            &pass[0x200..],
            [0xcb50_0000, 0x007f_c07f, 0x9059_0fac, 0, 0x0070_0090],
            352_256,
        )?,
        texture(
            &pass[0x220..],
            [0xcb50_0000, 0x000f_c00f, 0x9056_0fac, 0, 0x0070_0060],
            8_192,
        )?,
        texture(&reader.item(&table, slots[0], 0, 32)?, bc1, 700_416)?,
        texture(&reader.item(&table, slots[1], 0, 32)?, bc1, 700_416)?,
    ])
}

fn canonical_windows(mut windows: Vec<Window>) -> Result<Vec<Window>, String> {
    windows.sort_by_key(|w| w.address);
    let mut merged: Vec<Window> = Vec::new();
    for input in windows {
        let Some(previous) = merged.last_mut().filter(|w| input.address <= w.range().end) else {
            merged.push(input);
            continue;
        };
        let start = (input.address - previous.address) as usize;
        let overlap = (previous.bytes.len() - start).min(input.bytes.len());
        require(
            previous.bytes[start..start + overlap] == input.bytes[..overlap],
            "terrain skin snapshots disagree in overlapping windows",
        )?;
        previous.bytes.extend_from_slice(&input.bytes[overlap..]);
    }
    Ok(merged)
}

/// Freezes the small, ordered root and mesh windows. Texture payloads remain
/// with the caller and are read through the separate immutable execution callback.
pub fn prepare(
    request: &Request,
    shader_bytes: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let (program, code) = shader(request, shader_bytes)?;
    let mut reader = Reader {
        read,
        windows: Vec::new(),
        bytes: 0,
    };
    let [global_lo, global_hi, pass_lo, pass_hi, local_lo, local_hi] = request.user_data;
    let global = address([global_lo, global_hi]);
    let pass = address([pass_lo, pass_hi]);
    let local = address([local_lo, local_hi]);
    for root in [global, pass, local] {
        range(root, 8, 8)?;
    }
    let pass_bytes = reader.root(pass, 0, 0x280)?;
    let job = address(words(&reader.root(local, 0x70, 8)?));
    let job_bytes = reader.root(
        job,
        0,
        if program == Program::Compact412d {
            0x60
        } else {
            0x5c
        },
    )?;
    let launch: [u32; 23] = words(&job_bytes);
    let vertices = launch[14];
    let output_mode = launch[13] >> 24;
    require(
        vertices > 0
            && vertices.div_ceil(32) == request.groups[0]
            && matches!(output_mode, 0x40 | 0x41)
            && launch[20] != 0
            && launch[21] == 0x007f_0026
            && launch[22] != 0
            && launch[22].is_multiple_of(4),
        "terrain skin job differs from the audited 8-byte two-stream layout",
    )?;
    let output_slot = output_descriptor_offset(output_mode) as usize;
    let output = View::parse(&pass_bytes[output_slot..], 1, RAW)?.bytes(
        (launch[13] as usize & 0x00ff_ffff) * 16,
        HEADER + vertices as usize * (POSITION + PREVIOUS),
    )?;
    require(
        output.start.is_multiple_of(16),
        "terrain skin destination is misaligned",
    )?;
    let joint_width = match (program, [launch[3] as u8, launch[5] as u8]) {
        (Program::Wide7585 | Program::Terrain8ca3, [16, 16]) => 16,
        (
            Program::CompactA6ce
            | Program::Terrain8ca3
            | Program::Compact96c2
            | Program::Compact412d,
            [4, 4],
        ) => 4,
        _ => return Err("terrain skin joint record widths do not match its shader".into()),
    };
    let pose = match (program, joint_width) {
        (Program::Wide7585 | Program::Terrain8ca3, 16) => wide_pose(&mut reader, local)?,
        (Program::Terrain8ca3, 4) => {
            // The fourth compact joint is a zero-extended byte. Its upper
            // bits cannot enable either pose branch, but scalar loads at
            // +0x134c..0x136c still execute with no active vector lanes.
            let controls = address(words(&reader.root(local, 0x68, 8)?));
            reader.root(controls, 0, 16)?;
            reader.root(local, 0x20, 16)?;
            None
        }
        _ => None,
    };
    match program {
        Program::CompactA6ce => require(
            launch[7] == 0
                && matches!(
                    (launch[8], launch[9]),
                    (3 | u32::MAX, u32::MAX) | (u32::MAX, 2)
                ),
            "A6CE requires its measured compact streams and visibility selectors",
        )?,
        Program::Wide7585 | Program::Terrain8ca3 | Program::Compact96c2 => require(
            launch[8..10]
                .iter()
                .all(|&slot| slot <= 19 || slot == u32::MAX),
            "terrain visibility selectors exceed their 20-entry channels",
        )?,
        Program::Compact412d => {
            require(
                launch[7] == 0
                    && launch[8] == u32::MAX
                    && matches!((output_mode, launch[9]), (0x40, 1 | 2) | (0x41, 2..=4))
                    && words_le(&job_bytes[0x5c..]) == 0x79,
                "412D requires the measured compact joint and weight controls",
            )?;
            let controls = address(words(&reader.root(local, 0x78, 8)?));
            match words(&reader.root(controls, 0, 16)?) {
                [0, 0, 0, 0] => {
                    // The zero enable word jumps directly to the single
                    // pose descriptor at +0x50, skipping both paired V#s.
                    let pose = View::parse(&reader.root(local, 0x50, 16)?, 1, RAW)?;
                    require(
                        pose.records == 0x5c90,
                        "412D dormant compact pose V# differs from the measured layout",
                    )?;
                }
                [_, _, _, 1] => {
                    // The compact joint unpack clears the high tag byte. The
                    // B6 and 54 tests skip both indexed paired pose paths.
                    // The scalar loads at +0x82c/+0x858 still read the V#s.
                    let first = reader.root(local, 0, 16)?;
                    let second = reader.root(local, 0x30, 16)?;
                    View::parse(&first, 1, RAW)?;
                    View::parse(&second, 1, RAW)?;
                }
                _ => return Err("412D paired pose controls differ from the checked modes".into()),
            }
        }
    }
    let global_views = View::parse(&reader.root(global, 0x20, 16)?, 16, FORMATTED)?;
    let palette = View::parse(&pass_bytes[0x10..], 48, FORMATTED)?;
    let selectors = capture_mesh(
        &mut reader,
        program,
        &launch,
        &global_views,
        &palette,
        joint_width,
        pose,
    )?;
    let hidden = visibility(&mut reader, &pass_bytes, &launch, &selectors)?;
    let textures = if program == Program::Wide7585
        && output_mode == 0x41
        && is_hidden_7585(&launch[8..10], &hidden)
    {
        // With no visible lane at +0x438/+0x43c, the shader jumps to +0x404c
        // and writes the hidden records without sampling.
        Vec::new()
    } else {
        terrain(&mut reader, program, global, local, &pass_bytes, &launch)?.into()
    };
    let windows = canonical_windows(reader.windows)?;
    for (i, texture) in textures.iter().enumerate() {
        require(
            !overlaps(texture, &output)
                && textures[..i].iter().all(|t| !overlaps(t, texture))
                && windows.iter().all(|w| !overlaps(&w.range(), texture)),
            "terrain skin texture aliases another resource",
        )?;
    }
    require(
        windows.iter().all(|w| !overlaps(&w.range(), &output)),
        "terrain skin checked input aliases the guest output",
    )?;
    Ok(Plan {
        code,
        request: *request,
        output,
        output_mode,
        hidden,
        pass,
        job,
        windows,
        textures,
    })
}

fn upload_windows<'d>(
    device: &'d Device,
    windows: &[Window],
    textures: &[Range<u64>],
    mut patches: [(u64, &[u32]); 2],
) -> Result<Vec<(Buffer<'d>, Vec<u8>)>, String> {
    let mut pages: Vec<Window> = Vec::new();
    let mut bytes = 0usize;
    for input in windows {
        let start = input.address & !(PAGE as u64 - 1);
        let end = input.range().end.next_multiple_of(PAGE as u64);
        let page = if let Some(page) = pages.last_mut().filter(|p| start <= p.range().end) {
            let length = size(&(page.address..end)).max(page.bytes.len());
            bytes += length - page.bytes.len();
            require(
                bytes <= MAX_PAGE_BYTES,
                "terrain skin exceeds its mapped page budget",
            )?;
            page.bytes.resize(length, GUARD);
            page
        } else {
            bytes += size(&(start..end));
            require(
                bytes <= MAX_PAGE_BYTES,
                "terrain skin exceeds its mapped page budget",
            )?;
            pages.push(Window {
                address: start,
                bytes: vec![GUARD; size(&(start..end))],
            });
            pages.last_mut().unwrap()
        };
        let at = (input.address - page.address) as usize;
        page.bytes[at..at + input.bytes.len()].copy_from_slice(&input.bytes);
        for (va, data) in &mut patches {
            let end = *va + data.len() as u64 * 4;
            if *va >= input.address && end <= input.range().end && !data.is_empty() {
                let start = (*va - page.address) as usize;
                put_words(&mut page.bytes[start..start + data.len() * 4], data);
                *data = &[];
            }
        }
    }
    require(
        patches.iter().all(|(_, data)| data.is_empty()),
        "terrain skin write rebasing has no captured root",
    )?;
    pages
        .into_iter()
        .map(|p| {
            require(
                textures.iter().all(|t| !overlaps(t, &p.range())),
                "terrain skin mapped pages alias a texture",
            )?;
            let mut buffer = device.alloc_at(p.bytes.len() as u64, DOMAIN_GTT, Some(p.address))?;
            buffer.try_bytes()?.copy_from_slice(&p.bytes);
            Ok((buffer, p.bytes))
        })
        .collect()
}

/// Executes one sealed dispatch on Raphael and returns only the exact output.
/// Texture reads use current immutable, ordered backing and are not retained by
/// the plan. The caller serializes execution and supplies the ordered preimage.
pub fn execute(
    device: &Device,
    plan: &Plan,
    mut read_texture: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    output_before: &[u8],
) -> Result<Vec<u8>, String> {
    let length = size(&plan.output);
    require(
        output_before.len() == length,
        "terrain skin needs its exact ordered preimage",
    )?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut images = Vec::new();
    for tex in plan.textures() {
        let mut buffer = device.alloc_at(size(&tex) as u64, DOMAIN_GTT, Some(tex.start))?;
        let bytes = buffer.try_bytes()?;
        read_texture(tex.start, bytes)?;
        let digest = Sha256::digest(bytes);
        images.push((buffer, digest));
    }
    let mut output = device.alloc((length + 2 * PAGE) as u64, DOMAIN_GTT)?;
    range(output.va, output.size as usize, PAGE as u64)?;
    let end = PAGE + length;
    let dst = output.try_bytes()?;
    dst.fill(GUARD);
    dst[PAGE..end].copy_from_slice(output_before);
    let [lo, hi] = address_words(output.va);
    let desc = [lo, hi | (1 << 16), output.size as u32, RAW];
    let mode = [(plan.output_mode << 24) | (PAGE / 16) as u32];
    let mut inputs = upload_windows(
        device,
        &plan.windows,
        &plan.textures,
        [
            (
                plan.pass + output_descriptor_offset(plan.output_mode),
                &desc,
            ),
            (plan.job + 0x34, &mode),
        ],
    )?;

    let code = device.alloc_shader(&plan.code.code)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: plan.request.rsrc[0] & !0x3ff | (pm4::rsrc1(plan.code.vgprs, true) & 0x3f),
        rsrc2: plan.request.rsrc[1],
        rsrc3: plan.request.rsrc[2],
        threads: plan.request.threads,
        groups: plan.request.groups,
        user_data: plan.request.user_data.to_vec(),
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let references: Vec<_> = [&ib, &code, &output]
        .into_iter()
        .chain(inputs.iter().map(|(buffer, _)| buffer))
        .chain(images.iter().map(|(buffer, _)| buffer))
        .collect();
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &references,
        Duration::from_secs(3),
    );
    let reset = context.query_reset_flags()?;
    require(
        reset == 0 && !matches!(completion?, Wait::TimedOut),
        "native terrain skin dispatch did not retire cleanly",
    )?;
    for (buffer, before) in &mut inputs {
        require(
            buffer.try_bytes()? == before,
            "native terrain skin modified a read-only input page",
        )?;
    }
    for (buffer, before) in &mut images {
        require(
            Sha256::digest(buffer.try_bytes()?) == *before,
            "native terrain skin modified a sampled image",
        )?;
    }
    let bytes = output.try_bytes()?;
    require(
        bytes[..PAGE]
            .iter()
            .chain(&bytes[end..])
            .all(|&b| b == GUARD),
        "native terrain skin changed its output guards",
    )?;
    let after = &bytes[PAGE..end];
    require(
        words::<8>(after) == [plan.hidden.len() as u32, 0xdead_beef, 0, 0, 0, 0, 0, 0],
        "native terrain skin returned an unexpected output header",
    )?;
    let secondary = HEADER + plan.hidden.len() * POSITION;
    for (i, &hidden) in plan.hidden.iter().enumerate() {
        let position = HEADER + i * POSITION;
        let previous = secondary + i * PREVIOUS;
        require(
            after[position..position + POSITION]
                .iter()
                .all(|&b| b == 0xff)
                == hidden
                && (!hidden
                    || after[previous..previous + PREVIOUS]
                        == output_before[previous..previous + PREVIOUS]),
            "native terrain skin changed a hidden vertex record",
        )?;
    }
    Ok(after.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dormant_wide_pose_keeps_populated_descriptors_without_reading_their_tables() {
        let mut reader = Reader {
            read: |address, bytes: &mut [u8]| {
                let words: &[u32] = match address {
                    0x1000_0068 => &[0x1000_1000, 0],
                    0x1000_1000 => &[u32::MAX; 4],
                    0x1000_0010 => &[0x2000_0000, 0x0010_0000, 0x28000, FORMATTED],
                    0x1000_0020 => &[0x2028_0000, 0x0010_0000, 0x28000, FORMATTED],
                    _ => return Err(format!("unexpected dormant pose read at {address:#x}")),
                };
                assert_eq!(bytes.len(), std::mem::size_of_val(words));
                put_words(bytes, words);
                Ok(())
            },
            bytes: 0,
            windows: Vec::new(),
        };
        assert!(wide_pose(&mut reader, 0x1000_0000).unwrap().is_none());
        assert_eq!(reader.windows.len(), 4);
    }

    #[test]
    fn wide_active_pose_captures_only_the_enabled_modes_and_weight_blocks() {
        let view = |base| View {
            allocation: base..base + 0x280000,
            stride: 16,
            records: 0x28000,
        };
        let pose = WidePose {
            bases: [940, u32::MAX, u32::MAX, u32::MAX],
            weight_bias: [192, 112, 0, 0],
            views: [view(0x1000_0000), view(0x2000_0000)],
        };
        let mut captured = Vec::new();
        let mut reader = Reader {
            read: |address, bytes: &mut [u8]| {
                assert_eq!(bytes.len(), 16);
                captured.push(address);
                Ok(())
            },
            bytes: 0,
            windows: Vec::new(),
        };
        let mut records = [0; 32];
        put_words(
            &mut records,
            &[
                1 << 20,
                15 << 20,
                18 << 20,
                0xb210_0000,
                0,
                0,
                0,
                0xb220_0000,
            ],
        );
        pose.capture_records(&mut reader, &records).unwrap();
        assert_eq!(
            captured,
            [
                0x1000_3ac0,
                0x2000_3ac0,
                0x1000_3ba0,
                0x2000_3ba0,
                0x1000_3bd0,
                0x2000_3bd0,
                0x2000_46c0,
                0x2000_46d0,
            ]
        );
    }

    #[test]
    fn wide_mode_41_omits_textures_only_for_checked_hidden_vertices() {
        assert!(is_hidden_7585(&[4, 4], &[true, true]));
        assert!(!is_hidden_7585(&[4, 4], &[true, false]));
        assert!(!is_hidden_7585(&[4, 3], &[true, true]));
        assert!(!is_hidden_7585(&[4, 4], &[]));
    }
}
