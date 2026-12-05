//! Native execution of the two digest-checked scene light reductions. The
//! caller supplies the ordered indirect arguments and proven prior producers.

mod wave;

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: [usize; 2] = [1800, 1548];
pub const SOURCE_BYTES: usize = 512 * 512 * 4;
pub const OUTPUT_BYTES: usize = 32 * 32 * 7 * 8;
pub const LIST_BYTES: usize = 512 * 4;
const THREADS: [[u32; 3]; 2] = [[32, 2, 1], [16, 4, 1]];
const INITIATOR: u32 = 0x41;
const GUEST_RSRC: [u32; 3] = [0x402c0109, 0x00038888, 0];
const NATIVE_RSRC1: u32 = 0x402c010a;
const GUARD: usize = 4096;
const CANARY: u8 = 0xdd;
const IMAGE_WIDTH: usize = 32;
const BUCKET: usize = 256;
const SHA256: [&str; 2] = [
    "ee39effc5eef04ae8cd9f3261b7429ed07440667914d2343ba9150aa4928fcc9",
    "7ef017dd286816f241ef2db460fc3b915c4729f09f8f3eec919878069395c8fe",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    D559Image = 1,
    Worklist = 2,
    Reciprocal = 3,
}

pub struct Plan {
    code: [&'static [u32]; 2],
    groups: [u32; 2],
    source: Range<u64>,
    output: Range<u64>,
    list: [u8; LIST_BYTES],
    masks: [Vec<bool>; 2],
    source_desc: TSharp,
    output_desc: TSharp,
    source_bytes: Vec<u8>,
    bounds: [u8; 0xc8],
    frame: [u8; 0x110],
    factors: [u8; 16],
    light: [u8; 0x7fc],
    projection: [u8; 0xb14],
}

impl Plan {
    pub fn source(&self) -> Range<u64> {
        self.source.clone()
    }
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn put(dst: &mut [u8], offset: usize, words: &[u32]) {
    for (to, word) in dst[offset..].chunks_exact_mut(4).zip(words) {
        to.copy_from_slice(&word.to_le_bytes());
    }
}

fn words<const N: usize>(data: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}
fn addr(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(base: u64, offset: usize, len: usize, align: u64) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(align) {
        return Err("scene-light resource address is invalid or misaligned".into());
    }
    let start = base
        .checked_add(offset as u64)
        .ok_or("scene-light resource address overflow")?;
    let end = start
        .checked_add(len as u64)
        .filter(|&end| end <= 1 << 48)
        .ok_or("scene-light resource exceeds 48-bit addressing")?;
    Ok(start..end)
}

fn capture(
    read: &mut impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
    reads: &mut Vec<Range<u64>>,
    kind: ReadKind,
    base: u64,
    offset: usize,
    align: u64,
    dst: &mut [u8],
) -> Result<(), String> {
    let span = range(base, offset, dst.len(), align)?;
    read(kind, span.start, dst)?;
    reads.push(span);
    Ok(())
}

fn code(pass: usize, shader: &[u8]) -> Result<&'static [u32], String> {
    static CODE: [OnceLock<Result<Vec<u32>, String>>; 2] = [OnceLock::new(), OnceLock::new()];
    if shader.len() != SHADER_DWORDS[pass] * 4
        || format!("{:x}", Sha256::digest(shader)) != SHA256[pass]
    {
        return Err(format!("unrecognized scene-light shader {pass}"));
    }
    CODE[pass]
        .get_or_init(|| {
            let guest: Vec<_> = shader
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            let lowered = rdna2::lower(&guest)?;
            rdna2::verify(&guest, &lowered)?;
            wave::replace(pass, lowered)
        })
        .as_ref()
        .map(Vec::as_slice)
        .map_err(Clone::clone)
}

fn buffer([lo, hi, count, flags]: [u32; 4], shape: [u32; 3]) -> Result<u64, String> {
    if [hi >> 16, count, flags] != shape {
        return Err("unsupported scene-light buffer descriptor".into());
    }
    Ok(address([lo, hi & 0xffff]))
}

fn image(raw: [u32; 8], output: bool) -> Result<(TSharp, Range<u64>), String> {
    let expected = if output {
        [0xc4700000, 0x0007c007, 0xd0100fac, 6, 0x00700000, 0, 0]
    } else {
        [0xc2400000, 0x007fc07f, 0x901003ac, 0, 0x00700000, 0, 0]
    };
    let [_, hi, extent, controls, array, perf, metadata0, metadata1] = raw;
    if [
        hi & !0xff,
        extent,
        controls,
        array,
        perf,
        metadata0,
        metadata1,
    ] != expected
    {
        return Err("unsupported scene-light image descriptor".into());
    }
    let desc = TSharp(raw);
    let bytes = if output { OUTPUT_BYTES } else { SOURCE_BYTES };
    Ok((desc, range(desc.base_field(), 0, bytes, 256)?))
}

fn partition(groups: [u32; 2], list: &[u8; LIST_BYTES]) -> Result<[Vec<bool>; 2], String> {
    if groups[0] > 512 || groups[1] > 256 || groups[0] % 2 != 0 || groups[0] / 2 + groups[1] != 256
    {
        return Err("scene-light indirect counts do not partition the 16x16 tile grid".into());
    }
    let mut masks = std::array::from_fn(|_| vec![false; IMAGE_WIDTH * IMAGE_WIDTH]);
    let mut tiles = [false; BUCKET];
    for pass in 0..2 {
        let count = (groups[pass] / [2, 1][pass]) as usize;
        for index in 0..count {
            let [packed] = words(&list[(pass * BUCKET + index) * 4..]);
            let x = (packed >> 17) as usize;
            let y = (packed >> 1 & 0xffff) as usize;
            if x >= 16
                || y >= 16
                || packed & 1 != 0
                || std::mem::replace(&mut tiles[y * 16 + x], true)
            {
                return Err("scene-light worklist has an invalid or duplicate tile".into());
            }
            for (xx, yy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                masks[pass][(2 * y + yy) * IMAGE_WIDTH + 2 * x + xx] = true;
            }
        }
    }
    Ok(masks)
}

pub fn prepare(
    requests: &[Request; 2],
    shaders: [&[u8]; 2],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    for (pass, request) in requests.iter().enumerate() {
        if request.groups[1..] != [1, 1]
            || request.threads != THREADS[pass]
            || request.initiator != INITIATOR
            || [request.rsrc1, request.rsrc2, request.rsrc3] != GUEST_RSRC
        {
            return Err(format!("unsupported scene-light launch {pass}"));
        }
    }
    let code = [code(0, shaders[0])?, code(1, shaders[1])?];
    let groups = requests.map(|request| request.groups[0]);
    let shared = address(requests[0].user_data[..2].try_into().unwrap());
    if shared != address(requests[1].user_data[..2].try_into().unwrap()) {
        return Err("scene-light pair has different shared roots".into());
    }
    let mut reads = Vec::new();
    let mut roots = [[0; 0x40]; 2];
    for (root, req) in roots.iter_mut().zip(requests) {
        let local = address(req.user_data[2..4].try_into().unwrap());
        capture(&mut read, &mut reads, ReadKind::Ordinary, local, 0, 8, root)?;
    }
    if roots[0] != roots[1] {
        return Err("scene-light pair has different local bindings".into());
    }
    let root = &roots[0];
    let list_base = buffer(words(&root[..]), [4, 512, 0x14204])?;
    let (output_desc, output) = image(words(&root[0x10..]), true)?;
    let bounds_base = address(words(&root[0x30..]));
    let frame_base = address(words(&root[0x38..]));

    let mut factor_desc = [0; 16];
    let mut light_desc = [0; 16];
    let mut source_desc = [0; 32];
    let mut projection_ptr = [0; 8];
    for (offset, target) in [
        (0x60, &mut factor_desc[..]),
        (0x80, &mut light_desc[..]),
        (0x710, &mut source_desc[..]),
        (0xb60, &mut projection_ptr[..]),
    ] {
        capture(
            &mut read,
            &mut reads,
            ReadKind::Ordinary,
            shared,
            offset,
            8,
            target,
        )?;
    }
    let factors_base = buffer(words(&factor_desc), [16, 1, 0x5204])?;
    let light_base = buffer(words(&light_desc), [0x7fc, 1, 0x5204])?;
    let (source_desc, source) = image(words(&source_desc), false)?;
    let projection_base = address(words(&projection_ptr));

    let mut list = [0; LIST_BYTES];
    let mut source_bytes = vec![0; SOURCE_BYTES];
    let mut bounds = [0; 0xc8];
    let mut frame = [0; 0x110];
    let mut factors = [0; 16];
    let mut light = [0; 0x7fc];
    let mut projection = [0; 0xb14];
    for (kind, base, offset, align, dst) in [
        (ReadKind::Worklist, list_base, 0, 4, &mut list[..]),
        (
            ReadKind::D559Image,
            source.start,
            0,
            256,
            &mut source_bytes[..],
        ),
        (
            ReadKind::Ordinary,
            bounds_base,
            0xc0,
            8,
            &mut bounds[0xc0..],
        ),
        (ReadKind::Ordinary, frame_base, 0xc, 4, &mut frame[0xc..]),
        (ReadKind::Reciprocal, factors_base, 8, 4, &mut factors[8..]),
        (
            ReadKind::Ordinary,
            light_base,
            0x728,
            4,
            &mut light[0x728..0x72c],
        ),
        (
            ReadKind::Ordinary,
            projection_base,
            0xadc,
            4,
            &mut projection[0xadc..],
        ),
    ] {
        capture(&mut read, &mut reads, kind, base, offset, align, dst)?;
    }
    if reads
        .iter()
        .any(|read| read.start < output.end && output.start < read.end)
    {
        return Err("scene-light target overlaps a captured input".into());
    }
    let finite = |v: u32| f32::from_bits(v).is_finite();
    if words::<1>(&frame[0xc..]) != [32]
        || words::<2>(&projection[0xadc..]) != [32, 20000f32.to_bits()]
        || words::<1>(&projection[0xb10..]) != [16]
        || words::<2>(&factors[8..]) != [8f32.to_bits(), 0.125f32.to_bits()]
        || words::<1>(&light[0x728..]) != [1f32.to_bits()]
        || !words::<2>(&bounds[0xc0..]).into_iter().all(finite)
        || !words::<4>(&frame[0x100..]).into_iter().all(finite)
    {
        return Err("unsupported scene-light projection or scalar inputs".into());
    }
    let masks = partition(groups, &list)?;
    Ok(Plan {
        code,
        groups,
        source,
        output,
        list,
        masks,
        source_desc,
        output_desc,
        source_bytes,
        bounds,
        frame,
        factors,
        light,
        projection,
    })
}

fn native_image(desc: TSharp, va: u64) -> [u32; 8] {
    let mut words = desc.retargeted(va, tile::S_256B).0;
    words[2] |= 1 << 31;
    words
}

fn native_buffer(va: u64, stride: u32, count: u32, flags: u32) -> [u32; 4] {
    let [lo, hi] = addr(va);
    [lo, hi | stride << 16, count, flags]
}

fn layout() -> Result<tile::Layout, String> {
    let layout = tile::Layout::new(&tile::Surface::new_2d(
        tile::S_256B,
        tile::format(71).unwrap(),
        32,
        32,
        7,
        1,
    ))?;
    if layout.total_size != OUTPUT_BYTES as u64 || GUARD % layout.base_align as usize != 0 {
        return Err("scene-light output tile layout changed".into());
    }
    Ok(layout)
}

pub fn execute(device: &Device, plan: &Plan, output_before: &[u8]) -> Result<Vec<u8>, String> {
    if output_before.len() != OUTPUT_BYTES {
        return Err("scene-light target preimage has the wrong footprint".into());
    }
    let layout = layout()?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut output = device.alloc((OUTPUT_BYTES + 2 * GUARD) as u64, DOMAIN_GTT)?;
    let output_va = output.va + GUARD as u64;
    let initial = output.try_bytes()?;
    initial.fill(CANARY);
    initial[GUARD..GUARD + OUTPUT_BYTES].copy_from_slice(output_before);

    let list = device.alloc_initialized(&plan.list, DOMAIN_GTT)?;
    let source = device.alloc_initialized(&plan.source_bytes, DOMAIN_GTT)?;
    let bounds = device.alloc_initialized(&plan.bounds, DOMAIN_GTT)?;
    let frame = device.alloc_initialized(&plan.frame, DOMAIN_GTT)?;
    let factors = device.alloc_initialized(&plan.factors, DOMAIN_GTT)?;
    let light = device.alloc_initialized(&plan.light, DOMAIN_GTT)?;
    let projection = device.alloc_initialized(&plan.projection, DOMAIN_GTT)?;
    let mut root = [0; 0xba8];
    put(&mut root, 0x60, &native_buffer(factors.va, 16, 1, 0x5204));
    put(&mut root, 0x80, &native_buffer(light.va, 0x7fc, 1, 0x5204));
    put(&mut root, 0x710, &native_image(plan.source_desc, source.va));
    put(&mut root, 0xb60, &addr(projection.va));
    put(&mut root, 0xb68, &native_buffer(list.va, 4, 512, 0x14204));
    put(&mut root, 0xb78, &native_image(plan.output_desc, output_va));
    put(&mut root, 0xb98, &addr(bounds.va));
    put(&mut root, 0xba0, &addr(frame.va));
    let roots = device.alloc_initialized(&root, DOMAIN_GTT)?;
    let context = device.context()?;
    let mut result = output_before.to_vec();

    for (pass, (groups, threads)) in plan.groups.into_iter().zip(THREADS).enumerate() {
        if groups == 0 {
            continue;
        }
        let code = device.alloc_initialized(&bytes(plan.code[pass]), DOMAIN_GTT)?;
        let mut pm4 = pm4::Stream::default();
        pm4::Dispatch {
            code_va: code.va,
            rsrc1: NATIVE_RSRC1,
            rsrc2: GUEST_RSRC[1],
            rsrc3: 0,
            threads,
            groups: [groups, 1, 1],
            user_data: [addr(roots.va), addr(roots.va + 0xb68)].concat(),
            wave32: false,
        }
        .emit(&mut pm4);
        *pm4.dw.last_mut().ok_or("empty scene-light dispatch")? = INITIATOR;
        pm4.pad();
        let ib = device.alloc_initialized(&bytes(&pm4.dw), DOMAIN_GTT)?;
        let retained = [
            &ib,
            &code,
            &output,
            &roots,
            &list,
            &source,
            &bounds,
            &frame,
            &factors,
            &light,
            &projection,
        ];
        let wait =
            context.submit_on_and_wait(&ring, &ib, pm4.dw.len(), &retained, Duration::from_secs(3));
        let reset = context.query_reset_flags()?;
        let wait = wait?;
        if reset != 0 || matches!(wait, Wait::TimedOut) {
            return Err(format!(
                "scene-light pass {pass} did not complete ({wait:?}, reset {reset:#x})"
            ));
        }
        let raw = output.try_bytes()?;
        let end = GUARD + OUTPUT_BYTES;
        if raw[..GUARD]
            .iter()
            .chain(&raw[end..])
            .any(|&byte| byte != CANARY)
        {
            return Err("scene-light target guard changed".into());
        }
        let after = &raw[GUARD..end];
        for z in 0..7 {
            for y in 0..32 {
                for x in 0..32 {
                    let offset = layout.offset(0, x, y, z) as usize;
                    let texel = &after[offset..offset + 8];
                    if plan.masks[pass][(y * 32 + x) as usize] {
                        if texel.chunks_exact(2).any(|word| {
                            u16::from_le_bytes(word.try_into().unwrap()) & 0x7c00 == 0x7c00
                        }) {
                            return Err(format!(
                                "scene-light pass {pass} produced nonfinite output"
                            ));
                        }
                    } else if texel != &result[offset..offset + 8] {
                        return Err(format!("scene-light pass {pass} modified another tile"));
                    }
                }
            }
        }
        result.copy_from_slice(after);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_checks_tiles_and_physical_coverage() {
        let mut list = [0xff; LIST_BYTES];
        for i in 0..BUCKET {
            let word = ((i as u32 % 16) << 17) | ((i as u32 / 16) << 1);
            let pos = if i < 100 { i } else { BUCKET + i - 100 };
            put(&mut list, pos * 4, &[word]);
        }
        let masks = partition([200, 156], &list).unwrap();
        assert_eq!(masks[0].iter().filter(|&&p| p).count(), 400);
        assert!(masks[0].iter().zip(&masks[1]).all(|(a, b)| a != b));
        put(&mut list, BUCKET * 4, &[0]);
        assert!(partition([200, 156], &list).is_err());
        assert!(partition([201, 156], &list).is_err());
        assert_eq!(layout().unwrap().total_size, OUTPUT_BYTES as u64);
    }
}
