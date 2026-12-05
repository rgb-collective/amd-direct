//! Native replay of the captured 192-lane RGBA16F reduction. The original
//! shader reads one seven-mip texture and writes sparse float3 records.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_BYTES: usize = 832 * 4;
const SHA256: [u8; 32] = [
    0xe2, 0xee, 0x1c, 0xd8, 0x82, 0x61, 0xa4, 0xb6, 0x66, 0x17, 0x6d, 0x37, 0x82, 0x62, 0xa3, 0xcc,
    0x90, 0xb2, 0x49, 0xaf, 0x8a, 0x93, 0xfa, 0xd6, 0x83, 0x81, 0x39, 0x30, 0x85, 0x39, 0x1c, 0x77,
];
const GROUPS: [u32; 3] = [1; 3];
const THREADS: [u32; 3] = [192, 1, 1];
const INITIATOR: u32 = 0x41;
const RSRC: [u32; 3] = [0x402c_014a, 0x0006_8088, 0];
const MIPS: u32 = 7;
const IMAGE_BYTES: usize = 0x30000;
const GLOBAL_BYTES: usize = 0x40;
const LOCAL_BYTES: usize = 0x38;
const SCALAR_BYTES: usize = 0x80;
const SCALE_OFFSET: u64 = 8;
const DIRECTION_OFFSET: u64 = 0xec;
const DIRECTION_BYTES: usize = 0x1c;
const DIRECTION_STRIDE: usize = 0x7fc;
const STRIDE: usize = 12;
const DESCRIPTOR_RECORDS: usize = 32;
const OUTPUT_BYTES: usize = 21 * STRIDE;
const STORES: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 15, 17, 18, 19, 20];
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const VA_LIMIT: u64 = 1 << 48;
const TIMEOUT: Duration = Duration::from_secs(2);

pub struct Plan {
    shader: &'static rdna2::Lowered,
    source: Range<u64>,
    output: Range<u64>,
    native_image: Vec<u8>,
    native_alignment: u64,
    global: [u8; GLOBAL_BYTES],
    local: [u8; LOCAL_BYTES],
    scalars: [u8; SCALAR_BYTES],
    scale: [u8; 16],
    direction: [u8; DIRECTION_STRIDE],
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

fn put_words(bytes: &mut [u8], values: &[u32]) {
    for (slot, word) in bytes.chunks_exact_mut(4).zip(values) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn address_words(va: u64) -> [u32; 2] {
    [va as u32, (va >> 32) as u32]
}

fn range(base: u64, length: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(length as u64)
        .filter(|&end| end <= VA_LIMIT)
        .ok_or("FP16 reduction range exceeds 48-bit GPU addresses")?;
    if base == 0 || !base.is_multiple_of(alignment) {
        return Err("FP16 reduction range has an invalid address or alignment".into());
    }
    Ok(base..end)
}

fn buffer_base(
    [lo, hi, records, control]: [u32; 4],
    stride: usize,
    count: usize,
) -> Result<u64, String> {
    if hi >> 16 != stride as u32 || records != count as u32 || control != 0x5204 {
        return Err("FP16 reduction V# differs from the captured format, stride, or count".into());
    }
    Ok(address([lo, hi & 0xffff]))
}

fn image_surface(raw: [u32; 8]) -> Result<(Range<u64>, tile::Surface), String> {
    let [lo, hi, width_height, view, depth, resource, dcc, metadata] = raw;
    if lo & 0xff != 0
        || hi & !0xff != 0xc470_0000
        || [width_height, view, depth, resource, dcc, metadata]
            != [0x001f_c01f, 0x91b6_0fac, 0, 0x0070_0060, 0, 0]
    {
        return Err(
            "FP16 reduction T# differs from the uncompressed 128² seven-mip capture".into(),
        );
    }
    let desc = TSharp(raw);
    let format = tile::format(desc.format()).ok_or("missing FP16 reduction texture format")?;
    let surface = desc.surface(format, MIPS, 1)?;
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != IMAGE_BYTES as u64 {
        return Err("FP16 reduction guest image footprint differs from the capture".into());
    }
    let range = range(desc.base_field(), IMAGE_BYTES, u64::from(layout.base_align))?;
    Ok((range, surface))
}

fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("FP16 reduction shader differs from the captured digest".into());
    }
    LOWERED
        .get_or_init(|| {
            let words: Vec<_> = shader
                .chunks_exact(4)
                .map(|word| words::<1>(word)[0])
                .collect();
            let lower = rdna2::lower(&words)?;
            rdna2::verify(&words, &lower)?;
            if (
                lower.code.len(),
                lower.vgprs,
                lower.pc_relocs,
                lower.image_sample_adjustments,
            ) != (1040, 44, 0, 0)
            {
                return Err("FP16 reduction lowering differs from the verified shader".into());
            }
            Ok(lower)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Captures all six exact shader input ranges. The reader must supply immutable
/// bytes as of this dispatch, including the completed source texture mips.
pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("FP16 reduction launch differs from the captured wave64 dispatch".into());
    }
    let shader = lower(shader)?;
    let [glo, ghi, llo, lhi, _, _] = request.user_data;
    let global_range = range(address([glo, ghi]), GLOBAL_BYTES, 8)?;
    let local_range = range(address([llo, lhi]), LOCAL_BYTES, 8)?;
    let mut global = [0; GLOBAL_BYTES];
    let mut local = [0; LOCAL_BYTES];
    read(global_range.start, &mut global)?;
    read(local_range.start, &mut local)?;

    let scalars_range = range(address(words(&local[0x30..])), SCALAR_BYTES, 4)?;
    let scale_va = buffer_base(words(&global[0x20..]), 16, 1)?;
    let direction_va = buffer_base(words(&global[0x30..]), DIRECTION_STRIDE, 1)?;
    range(scale_va, 16, 4)?;
    range(direction_va, DIRECTION_STRIDE, 4)?;
    let scale_range = range(scale_va + SCALE_OFFSET, 4, 4)?;
    let direction_range = range(direction_va + DIRECTION_OFFSET, DIRECTION_BYTES, 4)?;
    let output_va = buffer_base(words(&local[0x20..]), STRIDE, DESCRIPTOR_RECORDS)?;
    range(output_va, DESCRIPTOR_RECORDS * STRIDE, 4)?;
    let output = range(output_va, OUTPUT_BYTES, 4)?;
    let (source, surface) = image_surface(words(&local))?;
    if [
        &global_range,
        &local_range,
        &scalars_range,
        &scale_range,
        &direction_range,
        &source,
    ]
    .into_iter()
    .any(|input| output.start < input.end && input.start < output.end)
    {
        return Err("FP16 reduction destination aliases a shader input".into());
    }
    let mut scalars = [0; SCALAR_BYTES];
    let mut scale = [0; 16];
    let mut direction = [0; DIRECTION_STRIDE];
    let mut image = vec![0; IMAGE_BYTES];
    read(scalars_range.start, &mut scalars)?;
    read(scale_range.start, &mut scale[SCALE_OFFSET as usize..][..4])?;
    read(
        direction_range.start,
        &mut direction[DIRECTION_OFFSET as usize..][..DIRECTION_BYTES],
    )?;
    read(source.start, &mut image)?;
    let (native_surface, native_image) = tile::retile(&surface, &image, tile::S_64KB)?;
    let native_layout = tile::Layout::new(&native_surface)?;
    if native_image.len() as u64 != native_layout.total_size {
        return Err("FP16 reduction retiled image does not cover the native mip chain".into());
    }
    Ok(Plan {
        shader,
        source,
        output,
        native_image,
        native_alignment: u64::from(native_layout.base_align),
        global,
        local,
        scalars,
        scale,
        direction,
    })
}

fn set_address(words: &mut [u8], va: u64) {
    let [lo, hi] = address_words(va);
    let old = u32::from_le_bytes(words[4..8].try_into().unwrap());
    put_words(words, &[lo, old & !0xffff | hi]);
}

fn native_image_descriptor(va: u64) -> [u32; 8] {
    [
        (va >> 8) as u32,
        (va >> 40) as u32 | 0xc470_0000,
        0x801f_c01f,
        9 << 28 | tile::S_64KB << 20 | 6 << 16 | 0xfac,
        0,
        0x0040_0060,
        0,
        0,
    ]
}

fn checked_output(memory: &[u8], preimage: &[u8]) -> Result<Vec<u8>, String> {
    let end = GUARD_BYTES + OUTPUT_BYTES;
    if memory[..GUARD_BYTES]
        .iter()
        .chain(&memory[end..])
        .any(|&byte| byte != GUARD)
    {
        return Err("FP16 reduction changed the native destination guard".into());
    }
    let output = &memory[GUARD_BYTES..end];
    for (record, (new, old)) in output
        .chunks_exact(STRIDE)
        .zip(preimage.chunks_exact(STRIDE))
        .enumerate()
    {
        if !STORES.contains(&record) && new != old {
            return Err(format!("FP16 reduction changed untouched record {record}"));
        }
    }
    Ok(output.to_vec())
}

/// Runs the original reduction on Raphael, returning only the fenced guest envelope.
pub fn execute(device: &Device, plan: &Plan, output_preimage: &[u8]) -> Result<Vec<u8>, String> {
    if output_preimage.len() != OUTPUT_BYTES {
        return Err("FP16 reduction output preimage must cover exactly 252 bytes".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let alloc = |bytes: &[u8]| -> Result<Buffer<'_>, String> {
        let buffer = device.alloc_initialized(bytes, DOMAIN_GTT)?;
        range(buffer.va, bytes.len(), 4)?;
        Ok(buffer)
    };
    let mut image = device.alloc(
        plan.native_image.len() as u64 + plan.native_alignment - 1,
        DOMAIN_GTT,
    )?;
    let image_va = image.va.next_multiple_of(plan.native_alignment);
    range(image_va, plan.native_image.len(), plan.native_alignment)?;
    let image_start = (image_va - image.va) as usize;
    image.try_bytes()?[image_start..][..plan.native_image.len()]
        .copy_from_slice(&plan.native_image);
    let scalars = alloc(&plan.scalars)?;
    let scale = alloc(&plan.scale)?;
    let direction = alloc(&plan.direction)?;
    let mut output = device.alloc(
        (2 * GUARD_BYTES + DESCRIPTOR_RECORDS * STRIDE) as u64,
        DOMAIN_GTT,
    )?;
    range(output.va, output.size as usize, 4)?;
    let memory = output.try_bytes()?;
    memory.fill(GUARD);
    memory[GUARD_BYTES..][..OUTPUT_BYTES].copy_from_slice(output_preimage);

    let mut global = plan.global;
    let mut local = plan.local;
    set_address(&mut global[0x20..], scale.va);
    set_address(&mut global[0x30..], direction.va);
    put_words(&mut local, &native_image_descriptor(image_va));
    set_address(&mut local[0x20..], output.va + GUARD_BYTES as u64);
    put_words(&mut local[0x30..], &address_words(scalars.va));
    let global = alloc(&global)?;
    let local = alloc(&local)?;
    let code_bytes: Vec<_> = plan
        .shader
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = alloc(&code_bytes)?;

    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: [global.va, local.va]
            .into_iter()
            .flat_map(address_words)
            .collect(),
        wave32: false,
    }
    .emit(&mut stream);
    // START was just set to zero. Use the same initiator as the captured and tested launch.
    *stream
        .dw
        .last_mut()
        .ok_or("FP16 reduction dispatch packet is empty")? = INITIATOR;
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = alloc(&commands)?;
    let resources = [
        &ib, &code, &global, &local, &image, &scale, &direction, &scalars, &output,
    ];
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &resources, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "FP16 reduction did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    checked_output(output.try_bytes()?, output_preimage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retargets_the_complete_capture_view() {
        let guest = [
            0xfb59_d700,
            0xc470_0000,
            0x001f_c01f,
            0x91b6_0fac,
            0,
            0x0070_0060,
            0,
            0,
        ];
        let (source, surface) = image_surface(guest).unwrap();
        assert_eq!(source, 0xfb59_d70000..0xfb59_da0000);
        let (native, memory) = tile::retile(&surface, &vec![0; IMAGE_BYTES], tile::S_64KB).unwrap();
        let view = TSharp(native_image_descriptor(0x10_0000_0000));
        let native_view = view
            .surface(tile::format(view.format()).unwrap(), MIPS, 1)
            .unwrap();
        assert_eq!(native_view.mode, native.mode);
        assert_eq!(
            tile::detile(&native_view, &memory).unwrap().len(),
            MIPS as usize
        );
        let mut compressed = guest;
        compressed[6] = 1 << 21;
        assert!(image_surface(compressed).is_err());
    }

    #[test]
    fn checks_sparse_holes_and_guard_after_the_guest_envelope() {
        let before = [0x32; OUTPUT_BYTES];
        let mut memory = [GUARD; 2 * GUARD_BYTES + DESCRIPTOR_RECORDS * STRIDE];
        memory[GUARD_BYTES..][..OUTPUT_BYTES].copy_from_slice(&before);
        for record in STORES {
            memory[GUARD_BYTES + record * STRIDE..][..STRIDE].fill(0x64);
        }
        assert!(checked_output(&memory, &before).is_ok());
        let hole = GUARD_BYTES + 8 * STRIDE;
        memory[hole] ^= 1;
        assert!(checked_output(&memory, &before).is_err());
        memory[hole] ^= 1;
        memory[GUARD_BYTES + OUTPUT_BYTES] ^= 1;
        assert!(checked_output(&memory, &before).is_err());
    }
}
