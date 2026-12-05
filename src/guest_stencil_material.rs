//! Authenticated 0115 image updates against ordered depth, stencil and material planes.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 208;
pub const WIDTH: u32 = 2560;
pub const HEIGHT: u32 = 1440;
pub const STENCIL_BYTES: usize = WIDTH as usize * HEIGHT as usize;
pub const COLOR_BYTES: usize = STENCIL_BYTES * 4;
pub const DEPTH_BYTES: usize = COLOR_BYTES;
const SHADER_DIGEST: &str = "92950eec48fbe8863248602321213d9d9325b25b090302eff3d3779041355e7a";
const NATIVE_DIGEST: &str = "566aec28fbbd97d1edc9a8853d9a211027d70c21ed7408dacc998e216ee66884";
const GROUPS: [u32; 3] = [320, 180, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c_0205, 0x98a, 0];
const INITIATOR: u32 = 0x41;
const SCALAR: u32 = 0x3c8b_4396;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xe3;
const COLOR_OFFSETS: [usize; 4] = [0x50, 0x70, 0x90, 0xb0];
const SCENE_SCALARS: [usize; 4] = [0x160, 0x1f8, 0x218, 0x224];
const DEPTH: [u32; 6] = [
    0xc160_0000,
    0x0167_c27f,
    0x9180_0204,
    0,
    0x0070_0000,
    0x0028_0000,
];
const STENCIL: [u32; 6] = [0xc050_0000, 0x0167_c27f, 0x9180_0204, 0, 0x0070_0000, 0];
const COLOR: [u32; 6] = [
    0xc380_0000,
    0x0167_c27f,
    0x91b0_0fac,
    0,
    0x0070_0000,
    0x007b_0000,
];
const NOISE: [u32; 6] = [0xc170_0000, 0x001f_c01f, 0x9010_022c, 0, 0x0070_0000, 0];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageView {
    pub data: Range<u64>,
    pub metadata: Option<Range<u64>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Views {
    pub depth: ImageView,
    pub stencil: ImageView,
    /// Original local descriptors at +0x50, +0x70, +0x90 and +0xb0.
    pub colors: [ImageView; 4],
}

pub struct Plan {
    views: Views,
    code: Vec<u32>,
    local: [u8; 0xd8],
    local_constants: [u8; 0x120],
    scene_constants: [u8; 0x7fc],
    child: [u8; 0xc8],
    noise: TSharp,
    noise_bytes: Vec<u8>,
}

impl Plan {
    pub fn views(&self) -> &Views {
        &self.views
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()))
}

fn write_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (field, value) in bytes[offset..][..words.len() * 4]
        .chunks_exact_mut(4)
        .zip(words)
    {
        field.copy_from_slice(&value.to_le_bytes());
    }
}

fn range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if address == 0
        || !address.is_multiple_of(alignment)
        || address >= VA_LIMIT
        || bytes == 0
        || bytes > VA_LIMIT - address
    {
        return Err(format!("invalid 0115 range {address:#x}+{bytes:#x}"));
    }
    Ok(address..address + bytes)
}

fn pointer(words: [u32; 2]) -> Result<u64, String> {
    if words[1] > 0xffff {
        return Err("0115 pointer exceeds its 48-bit field".into());
    }
    let address = u64::from(words[0]) | u64::from(words[1]) << 32;
    range(address, 8, 8)?;
    Ok(address)
}

fn simple_view(descriptor: TSharp, controls: [u32; 6]) -> Result<(), String> {
    let raw = descriptor.0;
    if [
        raw[1] & !0xff,
        raw[2],
        raw[3],
        raw[4],
        raw[5],
        raw[6] & 0x00ff_ffff,
    ] != controls
    {
        return Err("0115 T# format, extent, tiling or metadata controls differ".into());
    }
    Ok(())
}

fn image_view(
    descriptor: TSharp,
    controls: [u32; 6],
    data_bytes: u64,
    metadata_bytes: u64,
) -> Result<ImageView, String> {
    simple_view(descriptor, controls)?;
    let raw = descriptor.0;
    let metadata_address = (u64::from(raw[7]) << 16) | (u64::from(raw[6] >> 24) << 8);
    let metadata = if metadata_bytes != 0 {
        Some(range(metadata_address, metadata_bytes, 4096)?)
    } else if metadata_address == 0 {
        None
    } else {
        return Err("0115 stencil descriptor has unexpected metadata".into());
    };
    Ok(ImageView {
        data: range(descriptor.base_field(), data_bytes, 65536)?,
        metadata,
    })
}

fn buffer_base(descriptor: [u32; 4], stride: u32, count: u32, flags: u32) -> Result<u64, String> {
    if [descriptor[1] >> 16, descriptor[2], descriptor[3]] != [stride, count, flags] {
        return Err("0115 scalar V# differs from the measured layout".into());
    }
    pointer([descriptor[0], descriptor[1] & 0xffff])
}

struct Snapshot<F> {
    read: F,
    ranges: Vec<Range<u64>>,
}

impl<F: FnMut(u64, &mut [u8]) -> Result<(), String>> Snapshot<F> {
    fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<(), String> {
        let input = range(address, bytes.len() as u64, 4)?;
        (self.read)(address, bytes)?;
        self.ranges.push(input);
        Ok(())
    }
}

fn lower(shader: &[u8]) -> Result<Vec<u32>, String> {
    if shader.len() != SHADER_DWORDS * 4 || format!("{:x}", Sha256::digest(shader)) != SHADER_DIGEST
    {
        return Err("0115 original shader digest mismatch".into());
    }
    let original = words::<SHADER_DWORDS>(shader);
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    let native_bytes: Vec<_> = native
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
        native.pc_relocs,
        native.image_sample_adjustments,
    ) != (288, 25, 20, 1, 0, 0)
        || !native.islands.is_empty()
        || format!("{:x}", Sha256::digest(native_bytes)) != NATIVE_DIGEST
    {
        return Err("0115 native instruction stream differs from the verified lowering".into());
    }
    Ok(native.code)
}

/// Seal shader inputs and declare physical attachment ranges. The ordered caller
/// must resolve the declared depth/HTILE, stencil and color/DCC before execution.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || request.user_data[4] != SCALAR
    {
        return Err("0115 launch differs from its authenticated wave64 dispatch".into());
    }
    let code = lower(shader)?;
    let scene_root = pointer([request.user_data[0], request.user_data[1]])?;
    let local_root = pointer([request.user_data[2], request.user_data[3]])?;
    let mut snapshot = Snapshot {
        read,
        ranges: Vec::new(),
    };
    let mut local = [0; 0xd8];
    snapshot.read(local_root, &mut local)?;
    let depth = image_view(TSharp(words(&local[0x10..])), DEPTH, 0xf0_0000, 0x4_8000)?;
    let stencil = image_view(TSharp(words(&local[0x30..])), STENCIL, 0x3c_0000, 0)?;
    let [a, b, c, d] = COLOR_OFFSETS
        .map(|offset| image_view(TSharp(words(&local[offset..])), COLOR, 0xf0_0000, 0xf000));
    let views = Views {
        depth,
        stencil,
        colors: [a?, b?, c?, d?],
    };
    let local_va = buffer_base(words(&local), 1, 0x120, 0x3000_5004)?;
    let child_va = pointer(words(&local[0xd0..]))?;
    let mut local_constants = [0; 0x120];
    snapshot.read(local_va, &mut local_constants[..0x28])?;
    snapshot.read(local_va + 0x4c, &mut local_constants[0x4c..0x54])?;
    let mut child = [0; 0xc8];
    snapshot.read(child_va + 0xc0, &mut child[0xc0..])?;
    let mut scene_view = [0; 16];
    snapshot.read(scene_root + 0x320, &mut scene_view)?;
    let scene_va = buffer_base(words(&scene_view), 0x7fc, 1, 0x5204)?;
    let mut scene_constants = [0; 0x7fc];
    for offset in SCENE_SCALARS {
        snapshot.read(
            scene_va + offset as u64,
            &mut scene_constants[offset..][..4],
        )?;
    }
    let mut descriptor = [0; 32];
    snapshot.read(scene_root + 0x670, &mut descriptor)?;
    let noise = TSharp(words(&descriptor));
    simple_view(noise, NOISE)?;
    if noise.0[6] != 0 || noise.0[7] != 0 {
        return Err("0115 sampled texture has unexpected metadata".into());
    }
    range(noise.base_field(), 0x10000, 256)?;
    let mut noise_bytes = vec![0; 0x10000];
    snapshot.read(noise.base_field(), &mut noise_bytes)?;
    if words::<2>(&local_constants[0x4c..]) != [0x39cc_cccd, 0x3a36_0b61]
        || local_constants[..0x28]
            .chunks_exact(4)
            .chain(child[0xc0..].chunks_exact(4))
            .any(|raw| !f32::from_bits(words::<1>(raw)[0]).is_finite())
    {
        return Err("0115 scalar inputs do not describe the measured viewport".into());
    }
    for view in std::iter::once(&views.depth)
        .chain([&views.stencil])
        .chain(&views.colors)
    {
        snapshot.ranges.push(view.data.clone());
        snapshot.ranges.extend(view.metadata.clone());
    }
    snapshot.ranges.sort_unstable_by_key(|window| window.start);
    if snapshot
        .ranges
        .windows(2)
        .any(|pair| pair[0].end > pair[1].start)
    {
        return Err("0115 attachment or immutable input ranges overlap".into());
    }
    Ok(Plan {
        views,
        code,
        local,
        local_constants,
        scene_constants,
        child,
        noise,
        noise_bytes,
    })
}

struct Guarded<'d> {
    bo: Buffer<'d>,
    bytes: usize,
}

impl<'d> Guarded<'d> {
    fn stage(device: &'d Device, before: &[u8]) -> Result<Self, String> {
        let mut bo = device.alloc((before.len() + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
        range(bo.va, bo.size, GUARD_BYTES as u64)?;
        let mapping = bo.try_bytes()?;
        mapping.fill(GUARD);
        mapping[GUARD_BYTES..][..before.len()].copy_from_slice(before);
        Ok(Self {
            bo,
            bytes: before.len(),
        })
    }

    fn address(&self) -> u64 {
        self.bo.va + GUARD_BYTES as u64
    }

    fn readback(&mut self) -> Result<&[u8], String> {
        let mapping = self.bo.try_bytes()?;
        let end = GUARD_BYTES + self.bytes;
        if mapping[..GUARD_BYTES]
            .iter()
            .chain(&mapping[end..])
            .any(|byte| *byte != GUARD)
        {
            return Err("0115 GPU work changed guard storage".into());
        }
        Ok(&mapping[GUARD_BYTES..end])
    }

    fn verify_immutable(&mut self, before: &[u8]) -> Result<(), String> {
        if self.readback()? != before {
            return Err("0115 GPU work modified an immutable input".into());
        }
        Ok(())
    }
}

fn layout(format: u32) -> Result<tile::Layout, String> {
    let format = tile::format(format).ok_or("0115 color/depth plane format is unavailable")?;
    tile::Layout::new(&tile::Surface::new_2d(
        tile::S_4KB,
        format,
        WIDTH,
        HEIGHT,
        1,
        1,
    ))
}

fn tiled(layout: &tile::Layout, source: &[u8], element_bytes: usize) -> Vec<u8> {
    let mut result = vec![GUARD; layout.total_size as usize];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let input = (y * WIDTH + x) as usize * element_bytes;
            let output = layout.offset(0, x, y, 0) as usize;
            result[output..][..element_bytes].copy_from_slice(&source[input..][..element_bytes]);
        }
    }
    result
}

fn relocated(address: u64, descriptor: TSharp, mode: u32) -> [u32; 8] {
    let mut native = descriptor.retargeted(address, mode).0;
    native[2] |= 1 << 31;
    native[6] = 0;
    native[7] = 0;
    native
}

fn relocated_buffer(address: u64, stride: u32, count: u32, flags: u32) -> [u32; 4] {
    [
        address as u32,
        (address >> 32) as u32 | stride << 16,
        count,
        flags,
    ]
}

fn dispatch(code: u64, scene: u64, local: u64) -> pm4::Stream {
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code,
        rsrc1: 0x402c_0206,
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        wave32: false,
        user_data: vec![
            scene as u32,
            (scene >> 32) as u32,
            local as u32,
            (local >> 32) as u32,
            SCALAR,
        ],
    }
    .emit(&mut stream);
    *stream.dw.last_mut().unwrap() = INITIATOR;
    stream.pad();
    stream
}

fn selected(mask: u8) -> bool {
    mask & 0x17 == 3
}

fn validate_color(
    slot: usize,
    old: [&[u8]; 4],
    stencil: &[u8],
    layout: &tile::Layout,
    before: &[u8],
    after: &[u8],
) -> Result<Vec<u8>, String> {
    let mut output = old[slot].to_vec();
    let mut writable = vec![false; before.len() / 4];
    for (pixel, &mask) in stencil.iter().enumerate() {
        if !selected(mask) {
            continue;
        }
        let at = pixel * 4;
        let native = layout.offset(0, pixel as u32 % WIDTH, pixel as u32 / WIDTH, 0) as usize;
        writable[native / 4] = true;
        let rgba = &after[native..][..4];
        let old_alpha = old[0][at + 3];
        let old_blue = old[2][at + 2];
        let valid = match slot {
            0 => rgba[..3] == old[0][at..][..3] && rgba[3] == if old_blue == 0 { 0 } else { 5 },
            1 => (127..=128).contains(&rgba[0]) && rgba[2..] == [255, 255],
            2 => rgba[0] == old_alpha,
            3 => rgba[0] == rgba[1] && rgba[1] == rgba[2] && rgba[3] == old_blue,
            _ => unreachable!(),
        };
        if !valid {
            return Err(format!(
                "0115 output {slot} pixel {pixel} differs from its native store"
            ));
        }
        output[at..][..4].copy_from_slice(rgba);
    }
    if before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .zip(writable)
        .any(|((old, new), written)| !written && old != new)
    {
        return Err(format!(
            "0115 output {slot} changed an inactive texel or physical padding"
        ));
    }
    Ok(output)
}

/// Execute only on private Radeon allocations, returning logical RGBA8 planes
/// after a successful fence and preservation checks. The caller owns any guest
/// retile, metadata and queue publication.
pub fn execute(
    device: &Device,
    plan: &Plan,
    depth: &[u8],
    stencil: &[u8],
    previous: [&[u8]; 4],
) -> Result<[Vec<u8>; 4], String> {
    if depth.len() != DEPTH_BYTES
        || stencil.len() != STENCIL_BYTES
        || previous.each_ref().map(|data| data.len()) != [COLOR_BYTES; 4]
    {
        return Err("0115 requires complete logical D32, S8 and RGBA8 ordered preimages".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    if context.query_reset_flags()? != 0 {
        return Err("0115 native context was reset before dispatch".into());
    }
    let code = device.alloc_shader(&plan.code)?;
    let depth_bytes = tiled(&layout(22)?, depth, 4);
    let stencil_bytes = tiled(&layout(5)?, stencil, 1);
    let color_layout = layout(56)?;
    let color_before = previous.map(|color| tiled(&color_layout, color, 4));
    let mut depth = Guarded::stage(device, &depth_bytes)?;
    let mut stencil_bo = Guarded::stage(device, &stencil_bytes)?;
    let mut colors = color_before
        .iter()
        .map(|plane| Guarded::stage(device, plane))
        .collect::<Result<Vec<_>, _>>()?;
    let mut local_constants = Guarded::stage(device, &plan.local_constants)?;
    let mut scene_constants = Guarded::stage(device, &plan.scene_constants)?;
    let mut child = Guarded::stage(device, &plan.child)?;
    let mut noise = Guarded::stage(device, &plan.noise_bytes)?;
    let mut local = plan.local;
    write_words(
        &mut local,
        0,
        &relocated_buffer(local_constants.address(), 1, 0x120, 0x3000_5004),
    );
    for (offset, address) in [0x10, 0x30]
        .into_iter()
        .zip([depth.address(), stencil_bo.address()])
        .chain(
            COLOR_OFFSETS
                .into_iter()
                .zip(colors.iter().map(Guarded::address)),
        )
    {
        let raw = TSharp(words(&local[offset..]));
        write_words(&mut local, offset, &relocated(address, raw, tile::S_4KB));
    }
    write_words(
        &mut local,
        0xd0,
        &[child.address() as u32, (child.address() >> 32) as u32],
    );
    let mut scene = [0; 0x690];
    write_words(
        &mut scene,
        0x320,
        &relocated_buffer(scene_constants.address(), 0x7fc, 1, 0x5204),
    );
    write_words(
        &mut scene,
        0x670,
        &relocated(noise.address(), plan.noise, tile::S_256B),
    );
    let mut local_bo = Guarded::stage(device, &local)?;
    let mut scene_bo = Guarded::stage(device, &scene)?;
    let stream = dispatch(code.va, scene_bo.address(), local_bo.address());
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let references = [
        &ib,
        &code,
        &local_bo.bo,
        &scene_bo.bo,
        &depth.bo,
        &stencil_bo.bo,
        &local_constants.bo,
        &scene_constants.bo,
        &child.bo,
        &noise.bo,
    ]
    .into_iter()
    .chain(colors.iter().map(|output| &output.bo))
    .collect::<Vec<_>>();
    let result = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &references,
        Duration::from_secs(3),
    );
    let reset = context.query_reset_flags()?;
    let wait = result?;
    if reset != 0 || matches!(wait, Wait::TimedOut) {
        return Err(format!(
            "0115 native dispatch did not complete: {wait:?}, reset={reset:#x}"
        ));
    }
    for (bo, before) in [
        (&mut depth, depth_bytes.as_slice()),
        (&mut stencil_bo, stencil_bytes.as_slice()),
        (&mut local_constants, &plan.local_constants),
        (&mut scene_constants, &plan.scene_constants),
        (&mut child, &plan.child),
        (&mut noise, &plan.noise_bytes),
        (&mut local_bo, &local),
        (&mut scene_bo, &scene),
    ] {
        bo.verify_immutable(before)?;
    }
    let mut outputs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (slot, bo) in colors.iter_mut().enumerate() {
        outputs[slot] = validate_color(
            slot,
            previous,
            stencil,
            &color_layout,
            &color_before[slot],
            bo.readback()?,
        )?;
    }
    Ok(outputs)
}
