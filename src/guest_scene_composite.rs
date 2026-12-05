//! Native replay of D24C into the selected mip-zero scene allocation.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 908;
pub const SHADER_BYTES: usize = SHADER_DWORDS * size_of::<u32>();
pub const OUTPUT_BYTES: usize = 0x10000;
const MIP0_OFFSET: usize = 0x5500;
const ALLOCATION_BYTES: usize = MIP0_OFFSET + OUTPUT_BYTES;
const SHA256: [u8; 32] = [
    0xc0, 0x0d, 0x35, 0xc5, 0x63, 0xba, 0x00, 0x6e, 0xde, 0x43, 0x1c, 0x00, 0xb3, 0xbe, 0xa7, 0xcc,
    0x2b, 0xe0, 0xdd, 0xe5, 0x37, 0x14, 0x3a, 0x17, 0xf5, 0xb9, 0xc5, 0x10, 0x74, 0x56, 0x39, 0x2b,
];
const GROUPS: [u32; 3] = [16, 16, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const GUEST_RSRC: [u32; 3] = [0x402c_030d, 0x98c, 0];
const INITIATOR: u32 = 0x41;
const ROOT_BYTES: [usize; 2] = [0xb78, 0xc8];
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xb5;
const VA_LIMIT: u64 = 1 << 48;

/// Required guest backing provenance for each checked read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    Fp16Reduce = 1,
    Reciprocal = 2,
    SceneLight = 4,
    IndirectLighting = 7,
    Procedural = 8,
}

struct Slot(usize, usize);

const fn shared(offset: usize) -> Slot {
    Slot(0, offset)
}

const fn local(offset: usize) -> Slot {
    Slot(1, offset)
}

impl Slot {
    fn bytes<'a>(&self, roots: &'a [Vec<u8>; 2]) -> &'a [u8] {
        &roots[self.0][self.1..]
    }
}

struct ImageSpec {
    slot: Slot,
    kind: ReadKind,
    words: [u32; 5],
    bytes: usize,
}

const fn image(slot: Slot, kind: ReadKind, words: [u32; 5], bytes: usize) -> ImageSpec {
    ImageSpec {
        slot,
        kind,
        words,
        bytes,
    }
}

const BC7: [u32; 5] = [0xcb50_0000, 0x001f_c01f, 0x9057_0fac, 0, 0x0070_0070];
const BC6: [u32; 5] = [0xcb30_0000, 0x0107_c07f, 0x9050_03ac, 0, 0x0070_0000];
const IMAGES: [ImageSpec; 10] = [
    image(
        local(0x10),
        ReadKind::IndirectLighting,
        [0xc470_0000, 0x0007_c007, 0xd010_0fac, 6, 0x0070_0000],
        0xe000,
    ),
    image(local(0x30), ReadKind::Ordinary, BC7, 0x6000),
    image(local(0x50), ReadKind::Ordinary, BC7, 0x6000),
    image(local(0x70), ReadKind::Ordinary, BC7, 0x6000),
    image(shared(0x190), ReadKind::Ordinary, BC6, 0x88000),
    image(shared(0x250), ReadKind::Ordinary, BC6, 0x88000),
    image(
        shared(0x610),
        ReadKind::Procedural,
        [0x8170_0000, 0x001f_c01f, 0x91b0_022c, 0, 0x0070_0000],
        0x10000,
    ),
    image(
        shared(0x6f0),
        ReadKind::Ordinary,
        [0xc470_0000, 0x005f_c05f, 0x9014_0fac, 0, 0x0070_0040],
        1_571_328,
    ),
    image(
        shared(0x730),
        ReadKind::Ordinary,
        [0xcb30_0000, 0x01ff_c0ff, 0x905b_03ac, 0, 0x0070_00b0],
        2_797_568,
    ),
    image(
        shared(0xa10),
        ReadKind::Ordinary,
        [0xc320_0000, 3, 0x8000_0fac, 0, 0x0070_0000],
        0x100,
    ),
];
const OUTPUT: ImageSpec = image(
    local(0x90),
    ReadKind::SceneLight,
    [0xc240_0000, 0x001f_c01f, 0x9010_03ac, 0, 0x0070_0040],
    ALLOCATION_BYTES,
);

struct ScalarSpec {
    slot: Slot,
    kind: ReadKind,
    view: Option<[u32; 3]>,
    offset: usize,
    end: usize,
}

const fn buffer(
    slot: Slot,
    kind: ReadKind,
    view: [u32; 3],
    offset: usize,
    end: usize,
) -> ScalarSpec {
    ScalarSpec {
        slot,
        kind,
        view: Some(view),
        offset,
        end,
    }
}

const fn pointer(slot: Slot, offset: usize, end: usize) -> ScalarSpec {
    ScalarSpec {
        slot,
        kind: ReadKind::Ordinary,
        view: None,
        offset,
        end,
    }
}

const SCALARS: [ScalarSpec; 10] = [
    buffer(
        local(0),
        ReadKind::Ordinary,
        [1, 0x154, 0x3000_5004],
        0x110,
        0x148,
    ),
    buffer(
        shared(0x60),
        ReadKind::Reciprocal,
        [0x10, 1, 0x5204],
        8,
        0x10,
    ),
    buffer(
        shared(0x80),
        ReadKind::Ordinary,
        [0x7fc, 1, 0x5204],
        0xec,
        0x7d8,
    ),
    buffer(
        shared(0x90),
        ReadKind::Ordinary,
        [0x800, 1, 0x5204],
        0x4fc,
        0x6e0,
    ),
    buffer(
        shared(0xb0),
        ReadKind::Fp16Reduce,
        [0xc, 0x20, 0x5204],
        0xb4,
        0xb8,
    ),
    pointer(local(0xb0), 0x210, 0x240),
    pointer(local(0xb8), 0xc0, 0xd0),
    pointer(local(0xc0), 0x10, 0x118),
    pointer(shared(0xb60), 0x700, 0xb50),
    pointer(shared(0xb70), 0, 0x10),
];

struct Image {
    view: TSharp,
    alignment: u64,
    bytes: Vec<u8>,
}

pub struct Plan {
    roots: [Vec<u8>; 2],
    images: Vec<Image>,
    scalars: Vec<Vec<u8>>,
    destination: Image,
    output: Range<u64>,
    code: &'static rdna2::Lowered,
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn write_va(bytes: &mut [u8], address: u64) {
    bytes[..8].copy_from_slice(&address.to_le_bytes());
}

fn range(va: u64, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = va
        .checked_add(size as u64)
        .filter(|&end| va >= 4096 && end <= VA_LIMIT && va.is_multiple_of(alignment))
        .ok_or_else(|| format!("invalid D24C backing at {va:#x}+{size:#x}"))?;
    Ok(va..end)
}

fn authenticate(request: &Request, shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != GUEST_RSRC
        || shader.len() != SHADER_BYTES
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("D24C shader identity or launch differs from the verified capture".into());
    }
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    LOWERED
        .get_or_init(|| {
            let original: Vec<_> = shader
                .chunks_exact(4)
                .map(|chunk| words::<1>(chunk)[0])
                .collect();
            let code = rdna2::lower(&original)?;
            rdna2::verify(&original, &code)?;
            if (
                code.code.len(),
                code.vgprs,
                code.pc_relocs,
                code.islands.len(),
            ) != (1372, 57, 0, 0)
            {
                return Err("D24C native lowering differs from the verified dispatch".into());
            }
            Ok(code)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn decode_image(
    roots: &[Vec<u8>; 2],
    spec: &ImageSpec,
) -> Result<(TSharp, tile::Layout, Range<u64>), String> {
    let view = TSharp(words(spec.slot.bytes(roots)));
    let [_, high, extent, control, depth, mips, meta, meta_high] = view.0;
    if [high & !0xff, extent, control, depth, mips] != spec.words || meta != 0 || meta_high != 0 {
        return Err(format!(
            "D24C image at {:#x} differs from the measured T#",
            spec.slot.1
        ));
    }
    let format = tile::format(view.format()).ok_or("invalid D24C image format")?;
    let layout = tile::Layout::new(&view.surface(format, view.max_mip() + 1, 1)?)?;
    let span = range(view.base_field(), spec.bytes, u64::from(layout.base_align))?;
    if layout.total_size != spec.bytes as u64 {
        return Err(format!(
            "D24C physical image size differs at {:#x}",
            spec.slot.1
        ));
    }
    Ok((view, layout, span))
}

pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let code = authenticate(request, shader)?;
    let roots_va = [
        address(words_pair(request, 2)),
        address(words_pair(request, 4)),
    ];
    let root_ranges = [
        range(roots_va[0], ROOT_BYTES[0], 8)?,
        range(roots_va[1], ROOT_BYTES[1], 8)?,
    ];
    let mut roots = ROOT_BYTES.map(|length| vec![0; length]);
    read(ReadKind::Ordinary, roots_va[1], &mut roots[1])?;
    for (slot, bytes) in IMAGES
        .iter()
        .map(|spec| (&spec.slot, 32))
        .chain(
            SCALARS
                .iter()
                .map(|spec| (&spec.slot, if spec.view.is_some() { 16 } else { 8 })),
        )
        .filter(|(slot, _)| slot.0 == 0)
    {
        read(
            ReadKind::Ordinary,
            roots_va[0] + slot.1 as u64,
            &mut roots[0][slot.1..][..bytes],
        )?;
    }
    let (out_view, out_layout, destination_range) = decode_image(&roots, &OUTPUT)?;
    if out_layout.mips[0].offset != MIP0_OFFSET as u64
        || out_layout.mips[0].size != OUTPUT_BYTES as u64
    {
        return Err("D24C mip-zero range differs from the verified guest layout".into());
    }
    let not_output = |candidate: &Range<u64>| -> Result<(), String> {
        if destination_range.start < candidate.end && candidate.start < destination_range.end {
            return Err("D24C writable allocation aliases an input".into());
        }
        Ok(())
    };
    for root in &root_ranges {
        not_output(root)?;
    }
    let mut scalars = Vec::with_capacity(SCALARS.len());
    for spec in &SCALARS {
        let at = spec.slot.bytes(&roots);
        let base = if let Some(expected) = spec.view {
            let [lo, hi, count, control] = words(at);
            if [hi >> 16, count, control] != expected {
                return Err(format!("D24C scalar view differs at {:#x}", spec.slot.1));
            }
            address([lo, hi & 0xffff])
        } else {
            address(words(at))
        };
        let window = range(base, spec.end, 4)?;
        let source = window.start + spec.offset as u64..window.end;
        not_output(&source)?;
        let mut data = vec![0; spec.end];
        read(spec.kind, source.start, &mut data[spec.offset..])?;
        if spec.slot.0 == 1 && spec.slot.1 == 0xc0 && words::<1>(&data[0xfc..]) != [128] {
            return Err("D24C input frame extent differs from the 128-pixel profile".into());
        }
        scalars.push(data);
    }
    let mut images = Vec::with_capacity(IMAGES.len());
    for spec in &IMAGES {
        let (view, layout, source) = decode_image(&roots, spec)?;
        not_output(&source)?;
        let mut bytes = vec![0; spec.bytes];
        read(spec.kind, source.start, &mut bytes)?;
        images.push(Image {
            view,
            alignment: u64::from(layout.base_align),
            bytes,
        });
    }
    let mut before = vec![0; ALLOCATION_BYTES];
    read(OUTPUT.kind, destination_range.start, &mut before)?;
    let output = destination_range.start + MIP0_OFFSET as u64..destination_range.end;
    Ok(Plan {
        roots,
        images,
        scalars,
        output,
        code,
        destination: Image {
            view: out_view,
            alignment: u64::from(out_layout.base_align),
            bytes: before,
        },
    })
}

fn words_pair(request: &Request, low: usize) -> [u32; 2] {
    [request.user_data[low], request.user_data[low + 1]]
}

fn append(bytes: &mut Vec<u8>, part: &[u8]) -> usize {
    let offset = bytes.len().next_multiple_of(16);
    bytes.resize(offset, 0);
    bytes.extend_from_slice(part);
    offset
}

struct ImageMapping<'d> {
    bo: Buffer<'d>,
    start: usize,
}

impl ImageMapping<'_> {
    fn address(&self) -> u64 {
        self.bo.va + self.start as u64
    }
}

fn stage_image<'d>(device: &'d Device, image: &Image) -> Result<ImageMapping<'d>, String> {
    let bytes = image.bytes.len() + 2 * GUARD_BYTES + image.alignment as usize;
    let mut bo = device.alloc(bytes as u64, DOMAIN_GTT)?;
    let start = (bo.va + GUARD_BYTES as u64).next_multiple_of(image.alignment) - bo.va;
    let start = start as usize;
    range(bo.va + start as u64, image.bytes.len(), image.alignment)?;
    let data = bo.try_bytes()?;
    data.fill(GUARD);
    data[start..start + image.bytes.len()].copy_from_slice(&image.bytes);
    Ok(ImageMapping { bo, start })
}

fn put_texture(bytes: &mut [u8], image: &Image, mapping: &ImageMapping<'_>) {
    let view = image
        .view
        .retargeted(mapping.address(), image.view.tile_mode());
    for (out, value) in bytes.chunks_exact_mut(4).zip(view.0) {
        out.copy_from_slice(&value.to_le_bytes());
    }
}

pub fn execute(device: &Device, plan: &Plan) -> Result<Vec<u8>, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut images = plan
        .images
        .iter()
        .map(|image| stage_image(device, image))
        .collect::<Result<Vec<_>, _>>()?;
    let mut output = stage_image(device, &plan.destination)?;
    let mut staging = Vec::new();
    let roots = plan
        .roots
        .each_ref()
        .map(|bytes| append(&mut staging, bytes));
    let scalars: Vec<_> = plan
        .scalars
        .iter()
        .map(|bytes| append(&mut staging, bytes))
        .collect();
    let mut constants = device.alloc((staging.len() + GUARD_BYTES) as u64, DOMAIN_GTT)?;
    range(constants.va, constants.size as usize, 16)?;
    let slot = |slot: &Slot| roots[slot.0] + slot.1;
    for (spec, offset) in SCALARS.iter().zip(scalars) {
        let at = &mut staging[slot(&spec.slot)..];
        let va = constants.va + offset as u64;
        if spec.view.is_some() {
            let high = words::<2>(at)[1] & !0xffff;
            write_va(at, va | (u64::from(high) << 32));
        } else {
            write_va(at, va);
        }
    }
    for ((spec, image), mapping) in IMAGES.iter().zip(&plan.images).zip(&images) {
        put_texture(&mut staging[slot(&spec.slot)..], image, mapping);
    }
    put_texture(
        &mut staging[slot(&OUTPUT.slot)..],
        &plan.destination,
        &output,
    );
    let storage = constants.try_bytes()?;
    storage.fill(GUARD);
    storage[..staging.len()].copy_from_slice(&staging);

    let mut code = device.alloc((plan.code.code.len() * 4) as u64, DOMAIN_GTT)?;
    code.try_dwords()?[..plan.code.code.len()].copy_from_slice(&plan.code.code);
    let user_data = [
        0,
        constants.va + roots[0] as u64,
        constants.va + roots[1] as u64,
    ]
    .into_iter()
    .flat_map(|va| [va as u32, (va >> 32) as u32])
    .collect();
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (GUEST_RSRC[0] & !0x3f) | (pm4::rsrc1(plan.code.vgprs, false) & 0x3f),
        rsrc2: GUEST_RSRC[1],
        rsrc3: GUEST_RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data,
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let refs: Vec<_> = [&code, &constants, &output.bo, &ib]
        .into_iter()
        .chain(images.iter().map(|image| &image.bo))
        .collect();
    let wait =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &refs, Duration::from_secs(2))?;
    if matches!(wait, Wait::TimedOut) || context.query_reset_flags()? != 0 {
        return Err("native D24C dispatch did not complete cleanly".into());
    }
    let storage = constants.try_bytes()?;
    if storage[..staging.len()] != staging
        || storage[staging.len()..].iter().any(|&byte| byte != GUARD)
    {
        return Err("D24C modified its immutable root or scalar backing".into());
    }
    for (image, mapping) in plan.images.iter().zip(&mut images) {
        let end = mapping.start + image.bytes.len();
        let data = mapping.bo.try_bytes()?;
        if data[mapping.start..end] != image.bytes
            || data[..mapping.start]
                .iter()
                .chain(&data[end..])
                .any(|&byte| byte != GUARD)
        {
            return Err("D24C modified a sampled image or its guards".into());
        }
    }
    let first = output.start + MIP0_OFFSET;
    let end = output.start + ALLOCATION_BYTES;
    let bytes = output.bo.try_bytes()?;
    if bytes[output.start..first] != plan.destination.bytes[..MIP0_OFFSET]
        || bytes[..output.start]
            .iter()
            .chain(&bytes[end..])
            .any(|&byte| byte != GUARD)
    {
        return Err("D24C modified the guest image tail or destination guards".into());
    }
    Ok(bytes[first..end].to_vec())
}
