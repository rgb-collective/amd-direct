//! Verified 8F40 color atlas encode into a single S_256B level of raw BC1 blocks.

use super::{
    Codec, Context, DOMAIN_GTT, Device, GUARD_BYTE, GUARD_BYTES, INITIATOR, Inputs, IpType, Output,
    RG32_UINT, RGBA8_UNORM, Request, THREADS, TIMEOUT, Views, Wait, gfx, native_descriptor,
    native_layout, offsets, pm4, range, rdna2, read_blocks, read_descriptor, span, tile,
    tiled_write, verify_guard, verify_padding,
};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const SHADER_BYTES: usize = 2144 * 4;
pub const SRT_BYTES: usize = 0x68;
pub const GROUPS: [u32; 3] = [42, 42, 1];
pub const RSRC: [u32; 3] = [0x402c_0094, 0x8984, 0];
pub const SOURCE_SIDE: u32 = 1320;
pub const OUTPUT_SIDE: u32 = SOURCE_SIDE / 4;
pub const SOURCE_PACKED_BYTES: usize = SOURCE_SIDE as usize * SOURCE_SIDE as usize * 4;
pub const OUTPUT_PACKED_BYTES: usize = OUTPUT_SIDE as usize * OUTPUT_SIDE as usize * 8;

const SHADER_SHA256: [u8; 32] = [
    0x09, 0x67, 0x30, 0x5e, 0x3e, 0x81, 0x10, 0xc4, 0xf2, 0x1c, 0x62, 0x15, 0x54, 0xac, 0x24, 0x8e,
    0x1e, 0xdd, 0xa7, 0xf2, 0x90, 0x5e, 0xd9, 0xa0, 0x5c, 0xc8, 0x6c, 0x3f, 0x63, 0x4f, 0xd3, 0x47,
];
const SOURCE_ALLOCATION_BYTES: usize = 0x79_0000;
const RECIPROCAL_SIDE: [u8; 4] = 0x3a46_980cu32.to_le_bytes();
const LINEAR_TO_SRGB: [u8; 4] = 1.0_f32.to_le_bytes();
const SCALAR_POINTER_OFFSET: usize = 0x60;

struct Plan {
    views: Views,
    output: tile::Layout,
}

fn check_launch(request: &Request, shader: &[u8]) -> Result<(), String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || request.rsrc != RSRC
        || shader.len() != SHADER_BYTES
        || Sha256::digest(shader).as_slice() != SHADER_SHA256
    {
        return Err("atlas BC1 shader or wave64/LDS launch differs from capture".into());
    }
    Ok(())
}

fn view(
    descriptor: TSharp,
    side: u32,
    format: u32,
    mode: u32,
    selectors: u32,
) -> Result<(tile::Layout, Range<u64>), String> {
    let [_, w1, w2, w3, w4, w5, w6, w7] = descriptor.0;
    let last = side - 1;
    if w1 & !0xff != (last & 3) << 30 | format << 20
        || w2 != last << 14 | last >> 2
        || w3 != 9 << 28 | mode << 20 | selectors
        || [w4, w5, w6, w7] != [0, 0x0070_0000, 0, 0]
    {
        return Err("atlas BC1 needs a non-array, uncompressed single-mip descriptor".into());
    }
    let surface = descriptor.surface(
        tile::format(format).ok_or("missing atlas image format")?,
        1,
        1,
    )?;
    if surface.pipe_bank_xor != 0 {
        return Err("atlas BC1 descriptor differs from the zero-XOR color producer".into());
    }
    let layout = tile::Layout::new(&surface)?;
    let physical = range(
        descriptor.base_field(),
        layout.total_size as usize,
        u64::from(layout.base_align),
    )?;
    Ok((layout, physical))
}

fn plan(
    request: &Request,
    srt: GuestSpan<'_>,
    constants: [GuestSpan<'_>; 2],
) -> Result<Plan, String> {
    let [lo, hi] = request.user_data;
    let root = span(srt, u64::from(lo) | u64::from(hi) << 32, SRT_BYTES, 8)?;
    let pointer = u64::from_le_bytes(srt.bytes[SCALAR_POINTER_OFFSET..].try_into().unwrap());
    let constant0 = span(constants[0], pointer, 4, 8)?;
    let constant8 = span(constants[1], pointer + 8, 4, 4)?;
    // The authenticated shader uses this scalar only to select endpoint conversion.
    if constants[0].bytes != RECIPROCAL_SIDE
        || (constants[1].bytes != [0; 4] && constants[1].bytes != LINEAR_TO_SRGB)
    {
        return Err(
            "atlas BC1 scalar reciprocal or color conversion selector is unsupported".into(),
        );
    }

    let (_, source) = view(
        read_descriptor(srt.bytes),
        SOURCE_SIDE,
        RGBA8_UNORM,
        tile::R_X_64KB,
        0xfac,
    )?;
    if source.end - source.start != SOURCE_ALLOCATION_BYTES as u64 {
        return Err("atlas BC1 source does not match the ordered 1320-square RGBA8 target".into());
    }
    let (output, destination) = view(
        read_descriptor(&srt.bytes[0x20..]),
        OUTPUT_SIDE,
        RG32_UINT,
        tile::S_256B,
        0x22c,
    )?;
    let ranges = [&root, &constant0, &constant8, &source, &destination];
    for (i, lhs) in ranges.iter().enumerate() {
        if ranges[i + 1..]
            .iter()
            .any(|rhs| lhs.start < rhs.end && rhs.start < lhs.end)
        {
            return Err("atlas BC1 table, scalars, source or destination overlap".into());
        }
    }
    Ok(Plan {
        views: Views {
            source_mip: source.clone(),
            source,
            source_metadata: 0..0,
            source_level: 0,
            source_side: SOURCE_SIDE,
            output_mip: destination.clone(),
            output: destination,
            output_level: 0,
            output_side: OUTPUT_SIDE,
        },
        output,
    })
}

/// Validate launch and original descriptors prior to ordered producer completion.
pub fn validate_layout(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: [GuestSpan<'_>; 2],
) -> Result<Views, String> {
    check_launch(request, shader)?;
    Ok(plan(request, srt, constants)?.views)
}

fn lower(shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = shader
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let native = rdna2::lower(&words)?;
    rdna2::verify(&words, &native)?;
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
    ) != (2736, 85, 210, 9)
        || native.pc_relocs != 0
        || native.image_sample_adjustments != 0
    {
        return Err("atlas BC1 lowering differs from the audited GFX1036 stream".into());
    }
    Ok(native)
}

/// Execute the authenticated encoder using the ordered tight RGBA8 source and original
/// destination backing. The caller checks the producer and zero effective compute starts.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    request: &Request,
    shader: &[u8],
    inputs: &Inputs<'_>,
) -> Result<Output, String> {
    check_launch(request, shader)?;
    let Plan { views, output } = plan(request, inputs.srt, inputs.constants)?;
    span(
        inputs.resolved_source_mip,
        views.source_mip.start,
        SOURCE_PACKED_BYTES,
        0x10000,
    )?;
    span(
        inputs.output_before,
        views.output.start,
        output.total_size as usize,
        u64::from(output.base_align),
    )?;
    let native = lower(shader)?;
    let input_layout = native_layout(SOURCE_SIDE, RGBA8_UNORM)?;
    let input_bytes = input_layout.total_size as usize;
    let output_bytes = output.total_size as usize;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut source = device.alloc((input_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let mut destination = device.alloc((output_bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    let mut code = device.alloc((native.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;

    let native_input = native_descriptor(source.va, SOURCE_SIDE, RGBA8_UNORM, input_bytes)?;
    let mut native_output =
        native_descriptor(destination.va, OUTPUT_SIDE, RG32_UINT, output_bytes)?;
    native_output[3] = native_output[3] & !(0x1f << 20) | tile::S_256B << 20;
    let native_constants = root.va + SRT_BYTES as u64;
    range(root.va, SRT_BYTES + 12, 8)?;

    let pixels = inputs.resolved_source_mip.bytes;
    let source_memory = source.try_bytes()?;
    source_memory.fill(GUARD_BYTE);
    tiled_write(&input_layout, 0, pixels, &mut source_memory[GUARD_BYTES..]);
    destination.try_bytes()?.fill(GUARD_BYTE);
    let root_words = root.try_dwords()?;
    root_words[..8].copy_from_slice(&native_input);
    root_words[8..16].copy_from_slice(&native_output);
    root_words[24..26].copy_from_slice(&[native_constants as u32, (native_constants >> 32) as u32]);
    for (i, value) in inputs.constants.iter().enumerate() {
        root_words[26 + 2 * i] = u32::from_le_bytes(value.bytes.try_into().unwrap());
    }
    let code_words = code.try_dwords()?;
    code_words[..native.code.len()].copy_from_slice(&native.code);
    code_words[native.code.len()..].fill(0xbf9f_0000);

    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: (request.rsrc[0] & !0x3ff) | (pm4::rsrc1(native.vgprs, false) & 0x3f),
        rsrc2: request.rsrc[1],
        rsrc3: request.rsrc[2],
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let completion = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &source, &destination],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "atlas BC1 dispatch did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }

    let source_memory = verify_guard(source.try_bytes()?)?;
    verify_padding(&input_layout, source_memory)?;
    if offsets(&input_layout, 0)
        .zip(pixels.chunks_exact(4))
        .any(|(at, texel)| source_memory[at..at + 4] != *texel)
    {
        return Err("atlas BC1 modified the read-only source".into());
    }
    let output_memory = verify_guard(destination.try_bytes()?)?;
    verify_padding(&output, output_memory)?;
    let blocks = read_blocks(&output, 0, OUTPUT_SIDE, output_memory, Codec::Bc1)?;
    if blocks.len() != OUTPUT_PACKED_BYTES {
        return Err("atlas BC1 native output has the wrong dimensions".into());
    }
    let mut guest_bytes = inputs.output_before.bytes.to_vec();
    tiled_write(&output, 0, &blocks, &mut guest_bytes);
    Ok(Output {
        views,
        blocks,
        guest_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_resources::Access;

    fn make_tsharp(address: u64, side: u32, format: u32, mode: u32, swizzle: u32) -> [u32; 8] {
        let last = side - 1;
        [
            (address >> 8) as u32,
            (address >> 40) as u32 | (last & 3) << 30 | format << 20,
            last << 14 | last >> 2,
            9 << 28 | mode << 20 | swizzle,
            0,
            0x0070_0000,
            0,
            0,
        ]
    }

    #[test]
    fn exact_atlas_view_admits_corner_blocks_and_preserves_padding() {
        let root = 0x10_4b89_fdf8u64;
        let scalar = 0x10_4b89_fde0u64;
        let source = 0xfb_3e5b_0000u64;
        let destination = 0xfb_3d00_0000u64;
        let guest = |guest_va, bytes| GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        };
        let mut srt = [0; SRT_BYTES];
        for (offset, words) in [
            (
                0,
                make_tsharp(source, SOURCE_SIDE, RGBA8_UNORM, tile::R_X_64KB, 0xfac),
            ),
            (
                0x20,
                make_tsharp(destination, OUTPUT_SIDE, RG32_UINT, tile::S_256B, 0x22c),
            ),
        ] {
            for (i, word) in words.into_iter().enumerate() {
                srt[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        srt[0x60..].copy_from_slice(&scalar.to_le_bytes());
        let request = Request {
            groups: GROUPS,
            threads: THREADS,
            initiator: INITIATOR,
            rsrc: RSRC,
            user_data: [root as u32, (root >> 32) as u32],
        };
        let constant = [guest(scalar, &RECIPROCAL_SIDE), guest(scalar + 8, &[0; 4])];
        for (selector, supported) in [(LINEAR_TO_SRGB, true), (2.0_f32.to_le_bytes(), false)] {
            let constants = [
                constant[0],
                GuestSpan {
                    bytes: &selector,
                    ..constant[1]
                },
            ];
            assert_eq!(
                plan(&request, guest(root, &srt), constants).is_ok(),
                supported
            );
        }
        let plan = plan(&request, guest(root, &srt), constant).unwrap();
        assert_eq!(plan.views.source, source..source + 0x79_0000);
        assert_eq!(plan.views.output_side, 330);
        assert_eq!(plan.views.source_metadata, 0..0);
        let bytes = plan.output.total_size as usize;
        let mut padding = vec![GUARD_BYTE; bytes];
        let last = plan.output.offset(0, 329, 329, 0) as usize;
        assert!(last < bytes - 8);
        let blocks = vec![0x6b; OUTPUT_PACKED_BYTES];
        tiled_write(&plan.output, 0, &blocks, &mut padding);
        assert_eq!(&padding[last..last + 8], &[0x6b; 8]);
        verify_padding(&plan.output, &padding).unwrap();
        assert_eq!(
            read_blocks(&plan.output, 0, 330, &padding, Codec::Bc1).unwrap(),
            blocks
        );
        assert_eq!(
            padding.iter().filter(|&&b| b == 0x6b).count(),
            OUTPUT_PACKED_BYTES
        );
    }
}
