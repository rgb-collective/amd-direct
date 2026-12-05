//! Replays the captured 8766 four-mip filter on a private native image.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 208;
pub const SHADER_BYTES: usize = SHADER_DWORDS * size_of::<u32>();
pub const SOURCE_BYTES: usize = 0x10000;
pub const OUTPUT_BYTES: usize = 0x5500;
const IMAGE_BYTES: usize = SOURCE_BYTES + OUTPUT_BYTES;
const SHA256: [u8; 32] = [
    0xfe, 0x3a, 0x6c, 0xfc, 0x8e, 0xaa, 0x0d, 0x0f, 0xae, 0x1c, 0xe6, 0xdf, 0x7e, 0xed, 0x6b, 0xd8,
    0xfe, 0x52, 0xb1, 0x30, 0xa3, 0x53, 0xad, 0x1b, 0xa1, 0x67, 0xbc, 0xf5, 0x39, 0xc3, 0x1d, 0xdb,
];
const GROUPS: [u32; 3] = [16, 16, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c_00c4, 0x0001_0988, 0];
const INITIATOR: u32 = 0x41;
const ROOT_BYTES: usize = 0xa8;
const SCALAR_OFFSET: usize = 0xfc;
const SIDE: usize = 128;
const FORMAT: u32 = 36;
const MIP_SLOTS: [usize; 5] = [0, 0x60, 0x40, 0x80, 0x20];
const MIP_SPANS: [(u64, u64); 5] = [
    (0x5500, 0x10000),
    (0x1500, 0x4000),
    (0x500, 0x1000),
    (0x100, 0x400),
    (0, 0x100),
];
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD_BYTE: u8 = 0x6c;
const TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    CompositeMip0 = 6,
}

pub struct Plan {
    source: Range<u64>,
    output: Range<u64>,
    root: [u8; ROOT_BYTES],
    source_bytes: Vec<u8>,
    mips: Vec<Vec<[f32; 3]>>,
    code: &'static rdna2::Lowered,
}

impl Plan {
    pub fn source(&self) -> Range<u64> {
        self.source.clone()
    }

    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn put_words(bytes: &mut [u8], words: &[u32]) {
    for (at, word) in bytes.chunks_exact_mut(4).zip(words) {
        at.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

fn guest_range(address: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(bytes)
        .filter(|&end| address != 0 && address.is_multiple_of(alignment) && end <= VA_LIMIT)
        .ok_or("8766 guest range is invalid or misaligned")?;
    Ok(address..end)
}

fn surface() -> tile::Surface {
    tile::Surface::new_2d(
        tile::S_256B,
        tile::format(FORMAT).unwrap(),
        SIDE as u32,
        SIDE as u32,
        1,
        MIP_SLOTS.len() as u32,
    )
}

fn validate_bindings(
    root: &[u8; ROOT_BYTES],
    root_range: &Range<u64>,
) -> Result<(Range<u64>, Range<u64>), String> {
    let image = TSharp(words(root));
    let allocation = guest_range(image.base_field(), IMAGE_BYTES as u64, 256)?;
    for (level, &slot) in MIP_SLOTS.iter().enumerate() {
        let desc = TSharp(words(&root[slot..]));
        let select = (level as u32) * 0x11000;
        let [_, high, extent, control, depth, mips, meta_lo, meta_hi] = desc.0;
        if desc.base_field() != allocation.start
            || [high & !0xff, extent, control, depth, mips, meta_lo, meta_hi]
                != [
                    0xc240_0000,
                    0x001f_c01f,
                    0x9010_03ac | select,
                    0,
                    0x0070_0040,
                    0,
                    0,
                ]
        {
            return Err(format!(
                "8766 mip {level} differs from the captured R11G11B10 view"
            ));
        }
    }
    let frame = address(words(&root[0xa0..]));
    let frame_window = guest_range(frame, (SCALAR_OFFSET + 4) as u64, 4)?;
    let scalar = frame_window.start + SCALAR_OFFSET as u64..frame_window.end;
    let overlaps = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
    if overlaps(root_range, &scalar)
        || overlaps(root_range, &allocation)
        || overlaps(&scalar, &allocation)
    {
        return Err("8766 immutable roots overlap the image or each other".into());
    }
    let layout = tile::Layout::new(&surface())?;
    if layout.total_size != IMAGE_BYTES as u64
        || layout.mips.len() != MIP_SPANS.len()
        || layout
            .mips
            .iter()
            .zip(MIP_SPANS)
            .any(|(mip, (offset, size))| mip.in_tail || mip.offset != offset || mip.size != size)
    {
        return Err("8766 guest layout differs from the five verified physical spans".into());
    }
    Ok((allocation, scalar))
}

fn authenticate(request: &Request, shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || shader.len() != SHADER_BYTES
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("8766 requires the captured shader and exact wave64 launch".into());
    }
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    LOWERED
        .get_or_init(|| {
            let original = shader
                .chunks_exact(4)
                .map(|bytes| words::<1>(bytes)[0])
                .collect::<Vec<_>>();
            let code = rdna2::lower(&original)?;
            rdna2::verify(&original, &code)?;
            if (code.code.len(), code.vgprs, code.mads, code.branches) != (224, 20, 0, 3)
                || code.pc_relocs != 0
                || code.image_sample_adjustments != 0
                || !code.islands.is_empty()
            {
                return Err("8766 shader lowering differs from the verified native code".into());
            }
            Ok(code)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Seals the exact four-mip job. The caller checks START=0 and permits a
/// CompositeMip0 read only for the current fenced D24C mip-zero generation.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let code = authenticate(request, shader)?;
    let [_, _, lo, hi, ..] = request.user_data;
    let root_range = guest_range(address([lo, hi]), ROOT_BYTES as u64, 8)?;
    let mut root = [0; ROOT_BYTES];
    read(ReadKind::Ordinary, root_range.start, &mut root)?;
    let (allocation, scalar) = validate_bindings(&root, &root_range)?;
    let mut width = [0; 4];
    read(ReadKind::Ordinary, scalar.start, &mut width)?;
    if u32::from_le_bytes(width) != SIDE as u32 {
        return Err("8766 requires the captured 128-wide sample window".into());
    }
    let split = allocation.start + OUTPUT_BYTES as u64;
    let source = split..allocation.end;
    let mut source_bytes = vec![0; SOURCE_BYTES];
    read(ReadKind::CompositeMip0, source.start, &mut source_bytes)?;
    let mips = reference_mips(&source_bytes)?;
    Ok(Plan {
        source,
        output: allocation.start..split,
        root,
        source_bytes,
        mips,
        code,
    })
}

fn reference_mips(source: &[u8]) -> Result<Vec<Vec<[f32; 3]>>, String> {
    let mut combined = vec![0; IMAGE_BYTES];
    combined[OUTPUT_BYTES..].copy_from_slice(source);
    let levels = tile::detile(&surface(), &combined)?;
    let format = tile::format(FORMAT).unwrap();
    let channels: Vec<_> = levels[0]
        .data
        .chunks_exact(4)
        .map(|bytes| format.decode(bytes).unwrap())
        .collect();
    if channels.iter().flatten().any(|value| !value.is_finite()) {
        return Err("8766 input includes a non-finite packed source texel".into());
    }
    // Bilinear samples at half-resolution pixel centers average each 2x2
    // source block. The shader combines the unquantized LDS values in later mips.
    Ok((1..MIP_SPANS.len())
        .map(|level| {
            let samples = 1 << level;
            let side = SIDE / samples;
            let mut result = Vec::with_capacity(side * side);
            for y in 0..side {
                for x in 0..side {
                    let mut sum = [0.0f64; 3];
                    for sy in y * samples..(y + 1) * samples {
                        for sx in x * samples..(x + 1) * samples {
                            for (total, &channel) in sum.iter_mut().zip(&channels[sy * SIDE + sx]) {
                                *total += f64::from(channel);
                            }
                        }
                    }
                    result.push(sum.map(|value| (value / (samples * samples) as f64) as f32));
                }
            }
            result
        })
        .collect())
}

fn verify_output(source: &[u8], expected: &[Vec<[f32; 3]>], after: &[u8]) -> Result<(), String> {
    if after.len() != IMAGE_BYTES || after[OUTPUT_BYTES..] != *source {
        return Err("8766 modified its read-only mip-zero source".into());
    }
    let levels = tile::detile(&surface(), after)?;
    let format = tile::format(FORMAT).unwrap();
    for (mip, (level, expected)) in levels.iter().skip(1).zip(expected).enumerate() {
        for (index, (texel, expected)) in level.data.chunks_exact(4).zip(expected).enumerate() {
            let observed = format.decode(texel).unwrap();
            for (channel, (&observed, &expected)) in observed.iter().zip(expected).enumerate() {
                let exponent = if expected == 0.0 {
                    -14
                } else {
                    (expected.log2().floor() as i32).max(-14)
                };
                let fraction = if channel == 2 { 5 } else { 6 };
                let quantum = 2.0f32.powi(exponent - fraction);
                if !observed.is_finite() || (observed - expected).abs() > 1.01 * quantum {
                    return Err(format!(
                        "8766 mip {} texel {index} channel {channel} fails its packed-float reference",
                        mip + 1
                    ));
                }
            }
        }
    }
    Ok(())
}

struct Guarded<'a> {
    buffer: Buffer<'a>,
    size: usize,
}

impl<'a> Guarded<'a> {
    fn new(device: &'a Device, bytes: &[u8]) -> Result<Self, String> {
        let mut buffer = device.alloc((2 * GUARD_BYTES + bytes.len()) as u64, DOMAIN_GTT)?;
        guest_range(buffer.va + GUARD_BYTES as u64, bytes.len() as u64, 256)?;
        let mapped = buffer.try_bytes()?;
        mapped.fill(GUARD_BYTE);
        mapped[GUARD_BYTES..][..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            buffer,
            size: bytes.len(),
        })
    }

    fn va(&self) -> u64 {
        self.buffer.va + GUARD_BYTES as u64
    }

    fn checked(&mut self) -> Result<&[u8], String> {
        let mapped = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.size;
        if mapped[..GUARD_BYTES]
            .iter()
            .chain(&mapped[end..])
            .any(|&byte| byte != GUARD_BYTE)
        {
            return Err("8766 modified a native allocation guard".into());
        }
        Ok(&mapped[GUARD_BYTES..end])
    }
}

/// Executes the verified shader on Raphael and returns only the guest bytes
/// for mips 1–4, after the compute fence and immutable/resource checks.
pub fn execute(device: &Device, plan: &Plan, output_before: &[u8]) -> Result<Vec<u8>, String> {
    if output_before.len() != OUTPUT_BYTES {
        return Err("8766 output preimage must contain exactly the four small mip spans".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut image_bytes = Vec::with_capacity(IMAGE_BYTES);
    image_bytes.extend_from_slice(output_before);
    image_bytes.extend_from_slice(&plan.source_bytes);
    let mut image = Guarded::new(device, &image_bytes)?;
    let mut frame_bytes = [0; SCALAR_OFFSET + 4];
    put_words(&mut frame_bytes[SCALAR_OFFSET..], &[SIDE as u32]);
    let mut frame = Guarded::new(device, &frame_bytes)?;
    let mut root_bytes = plan.root;
    for slot in MIP_SLOTS {
        let view = TSharp(words(&root_bytes[slot..]));
        put_words(
            &mut root_bytes[slot..],
            &view.retargeted(image.va(), tile::S_256B).0,
        );
    }
    put_words(&mut root_bytes[0xa0..], &address_words(frame.va()));
    let mut root = Guarded::new(device, &root_bytes)?;
    let code_bytes = plan
        .code
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut code = Guarded::new(device, &code_bytes)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va(),
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: [0, root.va()].into_iter().flat_map(address_words).collect(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream
        .dw
        .last_mut()
        .ok_or("8766 dispatch packet is empty")? = INITIATOR;
    stream.pad();
    let commands = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let ib = device.alloc_initialized(&commands, DOMAIN_GTT)?;
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[
            &ib,
            &code.buffer,
            &root.buffer,
            &frame.buffer,
            &image.buffer,
        ],
        TIMEOUT,
    )?;
    let reset = context.query_reset_flags()?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "8766 did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    if code.checked()? != code_bytes
        || root.checked()? != root_bytes
        || frame.checked()? != frame_bytes
    {
        return Err("8766 modified staged immutable data".into());
    }
    let output = image.checked()?;
    verify_output(&plan.source_bytes, &plan.mips, output)?;
    Ok(output[..OUTPUT_BYTES].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_shared_mip_views_and_spans() {
        let base = 0x10dc7b0800;
        let mut root = [0; ROOT_BYTES];
        for (level, slot) in MIP_SLOTS.into_iter().enumerate() {
            put_words(
                &mut root[slot..],
                &[
                    (base >> 8) as u32,
                    0xc240_0000,
                    0x001f_c01f,
                    0x9010_03ac | (level as u32) * 0x11000,
                    0,
                    0x0070_0040,
                    0,
                    0,
                ],
            );
        }
        put_words(&mut root[0xa0..], &address_words(0x10dc69ea80));
        let range = 0x104c6be868..0x104c6be910;
        let (image, scalar) = validate_bindings(&root, &range).unwrap();
        assert_eq!(image, base..base + IMAGE_BYTES as u64);
        assert_eq!(scalar, 0x10dc69eb7c..0x10dc69eb80);
        root[0x40] ^= 1;
        assert!(validate_bindings(&root, &range).is_err());
        root[0x40] ^= 1;
        put_words(&mut root[0xa0..], &address_words(base));
        assert!(validate_bindings(&root, &range).is_err());
    }

    #[test]
    fn checked_mip_output_is_neither_stale_nor_a_source_replacement() {
        let packed = (0x1c0u32 << 22 | 0x400u32 << 11 | 0x3c0u32).to_le_bytes();
        let output = packed.repeat(IMAGE_BYTES / 4);
        let source = &output[OUTPUT_BYTES..];
        let mips = reference_mips(source).unwrap();
        assert_eq!(
            mips.iter().map(Vec::len).collect::<Vec<_>>(),
            [4096, 1024, 256, 64]
        );
        assert!(mips.iter().flatten().all(|&texel| texel == [1.0, 2.0, 0.5]));
        verify_output(source, &mips, &output).unwrap();
        let mut stale = output.clone();
        stale[..4].fill(0);
        assert!(verify_output(source, &mips, &stale).is_err());
        stale.copy_from_slice(&output);
        stale[OUTPUT_BYTES] ^= 1;
        assert!(verify_output(source, &mips, &stale).is_err());
    }
}
