//! Native 0DAD atlas tail clear over a private 240×135 R32_UINT attachment.

use crate::amdgpu::{Context, DOMAIN_GTT, Device, IpType, Wait};
pub use crate::guest_dcc::Output;
pub use crate::guest_multi_image_clear::Request;
use crate::guest_resources::{Access, GuestSpan};
use crate::guest_texture::TSharp;
use crate::{gfx, guest_buffer_dispatch, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_BYTES: usize = 64;
pub const SRT_BYTES: usize = 32;
pub const OUTPUT_BYTES: usize = 0x1fe00;
pub const EXTENT: [u32; 2] = [240, 135];

const GROUPS: [u32; 3] = [31, 17, 1];
const THREADS: [u32; 3] = [8, 8, 1];
const INITIATOR: u32 = 0x41;
const RSRC: [u32; 3] = [0x402c_0040, 0x984, 0];
const SHA: [u8; 32] = [
    0xf2, 0xed, 0xa6, 0x42, 0x65, 0x33, 0x53, 0x6e, 0xdc, 0xa1, 0x1b, 0x73, 0xee, 0x1b, 0xdd, 0x59,
    0x83, 0xba, 0xa0, 0x42, 0x73, 0x2a, 0xb7, 0xf9, 0x8a, 0xa0, 0x9a, 0xf7, 0xe1, 0x84, 0x4f, 0x63,
];
const R32_UINT: u32 = 20;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 0x10000;
const GUARD: u32 = 0x7983_b51a;
const TIMEOUT: Duration = Duration::from_secs(2);

struct Plan {
    target: Range<u64>,
    layout: tile::Layout,
    descriptor: TSharp,
}

fn range(address: u64, size: usize, alignment: u64) -> Result<Range<u64>, String> {
    let end = address
        .checked_add(size as u64)
        .filter(|&end| address != 0 && end <= VA_LIMIT && address.is_multiple_of(alignment))
        .ok_or("atlas tail clear requires a nonzero aligned 48-bit range")?;
    Ok(address..end)
}

fn check_snapshot(span: GuestSpan<'_>, expected: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected.start
        || span.bytes.len() as u64 != expected.end - expected.start
    {
        return Err("atlas tail clear needs an exact ordered read-only snapshot".into());
    }
    Ok(())
}

fn plan(request: &Request, srt: GuestSpan<'_>) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("atlas tail clear requires the captured 31×17 wave64 launch".into());
    }
    let [lo, hi] = request.user_data;
    let root = range(u64::from(lo) | u64::from(hi) << 32, SRT_BYTES, 8)?;
    check_snapshot(srt, &root)?;
    let words = std::array::from_fn(|i| {
        u32::from_le_bytes(srt.bytes[4 * i..4 * i + 4].try_into().unwrap())
    });
    let [_, hi, extent, controls, depth, mip, extra, meta] = words;
    if [hi & !0xff, extent, controls, depth, mip, extra, meta]
        != [0xc140_0000, 0x0021_803b, 0x9010_0204, 0, 0x0070_0000, 0, 0]
    {
        return Err(
            "atlas tail clear T# differs from the captured single-mip R32_UINT image".into(),
        );
    }
    let descriptor = TSharp(words);
    let format = tile::format(R32_UINT).ok_or("missing R32_UINT layout")?;
    let layout = tile::Layout::new(&descriptor.surface(format, 1, 1)?)?;
    if layout.total_size != OUTPUT_BYTES as u64 || layout.base_align != 256 {
        return Err(
            "atlas tail clear output layout differs from the captured S_256B footprint".into(),
        );
    }
    let target = range(descriptor.base_field(), OUTPUT_BYTES, 256)?;
    if root.start < target.end && target.start < root.end {
        return Err("atlas tail clear target overlaps its descriptor".into());
    }
    Ok(Plan {
        target,
        layout,
        descriptor,
    })
}

fn validate_plan(request: &Request, shader: &[u8], srt: GuestSpan<'_>) -> Result<Plan, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA {
        return Err("atlas tail clear shader differs from the audited capture".into());
    }
    plan(request, srt)
}

/// Returns the complete destination storage, including padding to preserve.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
) -> Result<Range<u64>, String> {
    Ok(validate_plan(request, shader, srt)?.target)
}

fn verify_and_merge(plan: &Plan, native: &[u32], before: &[u8]) -> Result<Vec<u8>, String> {
    if before.len() != OUTPUT_BYTES || size_of_val(native) < OUTPUT_BYTES + 2 * GUARD_BYTES {
        return Err("atlas tail clear requires complete output and guard storage".into());
    }
    let [width, height] = EXTENT;
    let mut expected = vec![GUARD; native.len()];
    let mut output = before.to_vec();
    for y in 0..height {
        for x in 0..width {
            let offset = plan.layout.offset(0, x, y, 0) as usize;
            expected[(GUARD_BYTES + offset) / 4] = 0;
            output[offset..offset + 4].fill(0);
        }
    }
    if let Some(i) = native
        .iter()
        .zip(expected)
        .position(|(&actual, expected)| actual != expected)
    {
        return Err(format!(
            "atlas tail clear changed the wrong bytes at native dword {i:#x}"
        ));
    }
    Ok(output)
}

/// Replays the original D16 image store. Publication requires every covered 32-bit word to
/// read back zero and every inactive word and guard to retain its poison value.
/// The caller verifies zero effective dispatch starts and the ordered destination snapshot.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    before: GuestSpan<'_>,
) -> Result<Output, String> {
    let plan = validate_plan(request, shader, srt)?;
    check_snapshot(before, &plan.target)?;
    let lowered = guest_buffer_dispatch::lower_exact(shader, 3)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut image = device.alloc((OUTPUT_BYTES + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
    range(image.va, image.size as usize, GUARD_BYTES as u64)?;
    let mut descriptor = plan
        .descriptor
        .retargeted(image.va + GUARD_BYTES as u64, tile::S_256B)
        .0;
    descriptor[2] |= 1 << 31;
    descriptor[5] = 4 << 20;
    image.try_dwords()?.fill(GUARD);

    let mut root = device.alloc(SRT_BYTES as u64, DOMAIN_GTT)?;
    range(root.va, root.size as usize, 8)?;
    root.try_dwords()?[..8].copy_from_slice(&descriptor);
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    let code_words = code.try_dwords()?;
    code_words[..lowered.code.len()].copy_from_slice(&lowered.code);
    code_words[lowered.code.len()..].fill(0xbf9f_0000);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: THREADS,
        groups: GROUPS,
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
        &[&ib, &code, &root, &image],
        TIMEOUT,
    );
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "atlas tail clear did not complete cleanly ({completion:?}, reset flags {reset:#x})"
        ));
    }
    Ok(Output {
        guest_va: plan.target.start,
        guest_bytes: verify_and_merge(&plan, image.try_dwords()?, before.bytes)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: [u32; 8] = [
        0x10d7_91e0,
        0xc140_0000,
        0x0021_803b,
        0x9010_0204,
        0,
        0x0070_0000,
        0,
        0,
    ];
    const ROOT: u64 = 0x10_4bbb_8458;
    const REQUEST: Request = Request {
        groups: GROUPS,
        threads: THREADS,
        initiator: INITIATOR,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        user_data: [ROOT as u32, (ROOT >> 32) as u32],
    };

    fn srt_span(data: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: ROOT,
            bytes: data,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn checks_exact_tail_launch_and_descriptor() {
        let mut raw: Vec<_> = SRT.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(
            plan(&REQUEST, srt_span(&raw)).unwrap().target,
            0x10d7_91e000..0x10d7_93de00
        );
        let smaller = Request {
            groups: [30, 17, 1],
            ..REQUEST
        };
        assert!(plan(&smaller, srt_span(&raw)).is_err());
        assert!(validate(&REQUEST, &[0; SHADER_BYTES], srt_span(&raw)).is_err());
        raw[0x1c] = 1;
        assert!(plan(&REQUEST, srt_span(&raw)).is_err());
    }

    #[test]
    fn checks_every_active_word_and_preserves_the_guest_pad() {
        let raw: Vec<_> = SRT.into_iter().flat_map(u32::to_le_bytes).collect();
        let plan = plan(&REQUEST, srt_span(&raw)).unwrap();
        let mut native =
            vec![GUARD; (OUTPUT_BYTES + 2 * GUARD_BYTES).div_ceil(0x1000) * 0x1000 / 4];
        let before = vec![0x37; OUTPUT_BYTES];
        for y in 0..135 {
            for x in 0..240 {
                native[(GUARD_BYTES + plan.layout.offset(0, x, y, 0) as usize) / 4] = 0;
            }
        }
        let output = verify_and_merge(&plan, &native, &before).unwrap();
        assert_eq!(output.iter().filter(|&&b| b == 0).count(), 240 * 135 * 4);
        assert_eq!(output.iter().filter(|&&b| b == 0x37).count(), 960);
        native[GUARD_BYTES / 4] = 0x7983_0000;
        assert!(verify_and_merge(&plan, &native, &before).is_err());
        native[GUARD_BYTES / 4] = 0;
        let pad = native
            .iter()
            .enumerate()
            .skip(GUARD_BYTES / 4)
            .take(OUTPUT_BYTES / 4)
            .find_map(|(i, &word)| (word == GUARD).then_some(i))
            .unwrap();
        native[pad] = 0;
        assert!(verify_and_merge(&plan, &native, &before).is_err());
    }
}
