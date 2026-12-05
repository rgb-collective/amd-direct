//! Native replay of the captured 69B1 scene LUT shader. Both inputs and
//! the destination use the GFX10-standard single-mip S_256B layout.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::TSharp;
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_BYTES: usize = 260 * 4;
const SHA256: [u8; 32] = [
    0x30, 0xa4, 0x59, 0x75, 0x93, 0x0f, 0x25, 0x50, 0x1f, 0x2f, 0x9a, 0x9d, 0x59, 0x2f, 0x80, 0xad,
    0x4d, 0xb0, 0xa2, 0x8b, 0xd4, 0xfe, 0xc5, 0x95, 0x38, 0xfc, 0x25, 0x1e, 0x7c, 0x57, 0xcb, 0x21,
];
const GROUPS: [u32; 3] = [1; 3];
const THREADS: [u32; 3] = [32, 1, 1];
const INITIATOR: u32 = 0x8041;
const RSRC: [u32; 3] = [0x402c_0142, 0x88, 0];
const GUEST_LIMIT: u64 = 1 << 48;
const SHARED_BYTES: usize = 0xb68;
const SCALAR_1_SKIP: usize = 0x45c;
const SCALAR_1_END: usize = 0xa2c;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);
const OUTPUT_BYTES: usize = 1024;

// Descriptor controls after the base in each exact captured view. The two inputs
// are RGB10A2_UNORM and RGB9E5_FLOAT. Output is R11G11B10_FLOAT, with no alpha bits.
const INPUTS: [(usize, [u32; 3], usize); 2] = [
    (0x410, [0xc320_0000, 0x000f_c03f, 0x9010_0fac], 65536),
    (0x5f0, [0xc840_0000, 0x0007_c007, 0x9010_03ac], 4096),
];
const OUTPUT: [u32; 3] = [0xc240_0000, 0x0000_c007, 0x9010_03ac];

pub struct Plan {
    lowered: &'static rdna2::Lowered,
    shared: Vec<u8>,
    local: TSharp,
    scalars_0: [u8; 0x90],
    scalars_1: Vec<u8>,
    inputs: [Vec<u8>; 2],
    output: Range<u64>,
    output_layout: tile::Layout,
}

impl Plan {
    pub fn output(&self) -> Range<u64> {
        self.output.clone()
    }
}

fn range(base: u64, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = base
        .checked_add(bytes as u64)
        .filter(|&end| end <= GUEST_LIMIT)
        .ok_or("scene LUT range exceeds 48-bit GPU addresses")?;
    if base == 0 || !base.is_multiple_of(alignment) {
        return Err("scene LUT range has an invalid address or alignment".into());
    }
    Ok(base..end)
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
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

fn checked_view(
    raw: [u32; 8],
    controls: [u32; 3],
    bytes: usize,
) -> Result<(Range<u64>, tile::Layout), String> {
    if [raw[1] & !0xff, raw[2], raw[3]] != controls || raw[4..] != [0, 0x0070_0000, 0, 0] {
        return Err("scene LUT texture descriptor differs from the measured packed view".into());
    }
    let desc = TSharp(raw);
    let format = tile::format(desc.format()).ok_or("unavailable scene LUT texture format")?;
    let layout = tile::Layout::new(&desc.surface(format, 1, 1)?)?;
    if layout.surface.mode != tile::S_256B || layout.total_size != bytes as u64 {
        return Err("scene LUT texture footprint differs from the measured standard layout".into());
    }
    let span = range(desc.base_field(), bytes, u64::from(layout.base_align))?;
    Ok((span, layout))
}

fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("scene LUT shader differs from the captured digest".into());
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
            ) != (404, 24, 0, 0)
            {
                return Err("scene LUT lowering differs from the audited native shader".into());
            }
            Ok(lower)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Captures the nine immutable ranges used by the exact 69B1 dispatch.
/// The reader must supply authoritative bytes in guest submission order.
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
        return Err("scene LUT launch differs from the captured wave32 dispatch".into());
    }
    let lowered = lower(shader)?;
    let [glo, ghi, llo, lhi, _, _] = request.user_data;
    let shared = range(address([glo, ghi]), SHARED_BYTES, 8)?;
    let local_range = range(address([llo, lhi]), 32, 8)?;
    let mut local = [0; 32];
    read(local_range.start, &mut local)?;
    let local = TSharp(words(&local));
    let (output, output_layout) = checked_view(local.0, OUTPUT, OUTPUT_BYTES)?;
    let mut shared_root = vec![0; SHARED_BYTES];
    let mut read_ranges = vec![local_range];
    for (offset, size) in [(0x410, 32), (0x5f0, 32), (0xb50, 8), (0xb60, 8)] {
        let va = shared.start + offset as u64;
        read(va, &mut shared_root[offset..][..size])?;
        read_ranges.push(va..va + size as u64);
    }
    let mut scalars_0 = [0; 0x90];
    let mut scalars_1 = vec![0; SCALAR_1_END];
    let scalar_0_range = range(address(words(&shared_root[0xb50..])), scalars_0.len(), 4)?;
    let scalar_1_base = range(address(words(&shared_root[0xb60..])), SCALAR_1_END, 4)?;
    let scalar_1_va = scalar_1_base.start + SCALAR_1_SKIP as u64;
    read_ranges.extend([scalar_0_range.clone(), scalar_1_va..scalar_1_base.end]);
    for (offset, controls, size) in INPUTS {
        let (span, _) = checked_view(words(&shared_root[offset..]), controls, size)?;
        read_ranges.push(span);
    }
    if read_ranges
        .iter()
        .any(|span| output.start < span.end && span.start < output.end)
    {
        return Err("scene LUT output overlaps an immutable shader input".into());
    }
    read(scalar_0_range.start, &mut scalars_0)?;
    read(scalar_1_va, &mut scalars_1[SCALAR_1_SKIP..])?;
    let mut inputs = INPUTS.map(|(_, _, size)| vec![0; size]);
    for (input, span) in inputs.iter_mut().zip(&read_ranges[read_ranges.len() - 2..]) {
        read(span.start, input)?;
    }
    Ok(Plan {
        lowered,
        shared: shared_root,
        local,
        scalars_0,
        scalars_1,
        inputs,
        output,
        output_layout,
    })
}

fn native_descriptor(desc: TSharp, va: u64) -> [u32; 8] {
    let mut raw = desc.retargeted(va, tile::S_256B).0;
    raw[2] |= 1 << 31;
    raw[5] = 4 << 20;
    raw
}

fn check_result(memory: &[u8], before: &[u8], layout: &tile::Layout) -> Result<Vec<u8>, String> {
    let end = GUARD_BYTES + OUTPUT_BYTES;
    if memory[..GUARD_BYTES]
        .iter()
        .chain(&memory[end..])
        .any(|&b| b != GUARD)
    {
        return Err("scene LUT changed a native destination guard".into());
    }
    let after = &memory[GUARD_BYTES..end];
    let mut writes = [false; OUTPUT_BYTES];
    for y in 0..3 {
        for x in 0..32 {
            let offset = layout.offset(0, x, y, 0) as usize;
            writes[offset..offset + 4].fill(true);
        }
    }
    if writes
        .iter()
        .zip(after.iter().zip(before))
        .any(|(&write, (a, b))| !write && a != b)
    {
        return Err("scene LUT changed the fourth row or guest padding".into());
    }
    Ok(after.to_vec())
}

/// Runs the original shader on Raphael and validates its physical write footprint.
pub fn execute(device: &Device, plan: &Plan, output_preimage: &[u8]) -> Result<Vec<u8>, String> {
    if output_preimage.len() != OUTPUT_BYTES {
        return Err("scene LUT output preimage must cover exactly 1024 bytes".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let alloc = |bytes: &[u8]| -> Result<Buffer<'_>, String> {
        let buffer = device.alloc_initialized(bytes, DOMAIN_GTT)?;
        range(buffer.va, bytes.len(), 256)?;
        Ok(buffer)
    };
    let [input_0, input_1] = [alloc(&plan.inputs[0])?, alloc(&plan.inputs[1])?];
    let scalars_0 = alloc(&plan.scalars_0)?;
    let scalars_1 = alloc(&plan.scalars_1)?;
    let mut output = device.alloc((2 * GUARD_BYTES + OUTPUT_BYTES) as u64, DOMAIN_GTT)?;
    range(output.va, output.size as usize, 256)?;
    let output_va = output.va + GUARD_BYTES as u64;
    let memory = output.try_bytes()?;
    memory.fill(GUARD);
    memory[GUARD_BYTES..][..OUTPUT_BYTES].copy_from_slice(output_preimage);
    let mut shared = plan.shared.clone();
    for ((offset, _, _), view) in INPUTS.into_iter().zip([&input_0, &input_1]) {
        let desc = TSharp(words(&shared[offset..]));
        put_words(&mut shared[offset..], &native_descriptor(desc, view.va));
    }
    put_words(&mut shared[0xb50..], &address_words(scalars_0.va));
    put_words(&mut shared[0xb60..], &address_words(scalars_1.va));
    let shared = alloc(&shared)?;
    let local_bytes: Vec<_> = native_descriptor(plan.local, output_va)
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let local = alloc(&local_bytes)?;
    let code_bytes: Vec<_> = plan
        .lowered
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
        user_data: [shared.va, local.va]
            .into_iter()
            .flat_map(address_words)
            .collect(),
        wave32: true,
    }
    .emit(&mut stream);
    stream.pad();
    let commands: Vec<_> = stream
        .dw
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let ib = alloc(&commands)?;
    let refs = [
        &ib, &code, &shared, &local, &input_0, &input_1, &scalars_0, &scalars_1, &output,
    ];
    let wait = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &refs, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = wait?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "scene LUT dispatch did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    check_result(output.try_bytes()?, output_preimage, &plan.output_layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(controls: [u32; 3]) -> [u32; 8] {
        [
            0x10e0_4510,
            controls[0],
            controls[1],
            controls[2],
            0,
            0x0070_0000,
            0,
            0,
        ]
    }

    #[test]
    fn packed_views_have_exact_sizes_and_native_selectors() {
        for (controls, size) in INPUTS
            .map(|(_, controls, size)| (controls, size))
            .into_iter()
            .chain([(OUTPUT, OUTPUT_BYTES)])
        {
            let raw = view(controls);
            let (source, layout) = checked_view(raw, controls, size).unwrap();
            assert_eq!(source, 0x10e0_451000..0x10e0_451000 + size as u64);
            let native = TSharp(native_descriptor(TSharp(raw), 0x10_0000_0000));
            assert_eq!(native.base_field(), 0x10_0000_0000);
            let native_layout = tile::Layout::new(
                &native
                    .surface(tile::format(native.format()).unwrap(), 1, 1)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(native_layout.total_size, layout.total_size);
            assert_eq!(native.dst_sel(), TSharp(raw).dst_sel());
            let mut bad = raw;
            bad[6] = 1 << 21;
            assert!(checked_view(bad, controls, size).is_err());
        }
    }

    #[test]
    fn checks_unwritten_row_padding_and_outside_guard() {
        let (_, layout) = checked_view(view(OUTPUT), OUTPUT, OUTPUT_BYTES).unwrap();
        let before = [0x3e; OUTPUT_BYTES];
        let mut memory = [GUARD; OUTPUT_BYTES + 2 * GUARD_BYTES];
        memory[GUARD_BYTES..][..OUTPUT_BYTES].copy_from_slice(&before);
        for y in 0..3 {
            for x in 0..32 {
                let start = GUARD_BYTES + layout.offset(0, x, y, 0) as usize;
                memory[start..start + 4].fill(0);
            }
        }
        assert!(check_result(&memory, &before, &layout).is_ok());
        let fourth_row = GUARD_BYTES + layout.offset(0, 0, 3, 0) as usize;
        memory[fourth_row] ^= 1;
        assert!(check_result(&memory, &before, &layout).is_err());
        memory[fourth_row] ^= 1;
        let padding = GUARD_BYTES + layout.offset(0, 0, 4, 0) as usize;
        memory[padding] ^= 1;
        assert!(check_result(&memory, &before, &layout).is_err());
        memory[padding] ^= 1;
        memory[GUARD_BYTES + OUTPUT_BYTES] ^= 1;
        assert!(check_result(&memory, &before, &layout).is_err());
    }
}
