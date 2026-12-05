//! Original 6296 depth projection from the verified expanded D32/HTILE attachment.

use super::{
    DEPTH_EXTENT, GROUPS, LOCAL_SRT_BYTES, MipOutput, NativeImage, OUTPUT_SLOTS, Plan, Request,
    THREADS, USER_SCALES, Views, depth_view, finish_base_mips, normalized_depth, output_layout,
    pointer, range, read_words, span, submit_depth_dispatch,
};
use crate::{
    amdgpu::{DOMAIN_GTT, Device, IpType},
    gfx,
    guest_resources::GuestSpan,
    isa::rdna2,
};
use sha2::{Digest, Sha256};

pub const PROJECTION_SHADER_BYTES: usize = 148 * size_of::<u32>();
const SHA256: [u8; 32] = [
    0xa3, 0xf7, 0xe4, 0x96, 0x84, 0x76, 0xfb, 0x43, 0x78, 0xc0, 0xca, 0x70, 0x05, 0x9d, 0xf3, 0xfd,
    0xae, 0x27, 0x63, 0xe6, 0x4c, 0x11, 0xd3, 0xdd, 0xae, 0x99, 0xf8, 0xbb, 0x14, 0x5b, 0x09, 0xb4,
];

fn plan(request: &Request, shader: &[u8], local_srt: GuestSpan<'_>) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00c3, 0x990, 0]
        || request.user_data[4..] != USER_SCALES
        || shader.len() != PROJECTION_SHADER_BYTES
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("depth projection requires the verified wave64 6296 launch and shader".into());
    }
    let srt = span(
        local_srt,
        pointer(&request.user_data[2..]),
        LOCAL_SRT_BYTES,
        8,
    )?;
    let (depth, depth_metadata) = depth_view(read_words(&local_srt.bytes[0x10..]))?;
    let (output, mips, output_layout) = output_layout(local_srt.bytes)?;
    let ranges = [&srt, &depth, &depth_metadata, &output];
    for (index, left) in ranges.iter().enumerate() {
        if ranges[index + 1..]
            .iter()
            .any(|right| left.start < right.end && right.start < left.end)
        {
            return Err("depth projection descriptor storage, Z, HTILE, or outputs overlap".into());
        }
    }
    let code: Vec<_> = shader
        .chunks_exact(size_of::<u32>())
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let lowered = rdna2::lower(&code)?;
    rdna2::verify(&code, &lowered)?;
    if lowered.vgprs != 16 || lowered.code.len() != 228 {
        return Err("depth projection lowering differs from the verified GFX1036 program".into());
    }
    Ok(Plan {
        views: Views {
            global_image: 0..0,
            global_mip: 0..0,
            depth,
            depth_metadata,
            output,
            mips,
        },
        output_layout,
        lowered,
    })
}

/// Verify the exact launch, including the captured local SRT and its Z, HTILE and mip views.
/// The caller must independently verify zero start and the ordered D32 producer.
pub fn validate_projection(
    request: &Request,
    shader: &[u8],
    local_srt: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(plan(request, shader, local_srt)?.views)
}

/// Run 6296 with the caller's ordered, tightly packed and HTILE-resolved D32 snapshot at the
/// original depth VA. The returned four complete mips are ready for guest publication.
pub fn execute_projection(
    device: &Device,
    request: &Request,
    shader: &[u8],
    local_srt: GuestSpan<'_>,
    logical_d32: GuestSpan<'_>,
) -> Result<Vec<MipOutput>, String> {
    let plan = plan(request, shader, local_srt)?;
    let bytes = (DEPTH_EXTENT[0] * DEPTH_EXTENT[1] * 4) as usize;
    span(logical_d32, plan.views.depth.start, bytes, 0x10000)?;
    if !normalized_depth(logical_d32.bytes) {
        return Err("depth projection requires finite normalized D32 source texels".into());
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut depth = NativeImage::new(device, DEPTH_EXTENT, Some(logical_d32.bytes))?;
    let mut outputs = Vec::with_capacity(4);
    for view in &plan.views.mips {
        outputs.push(NativeImage::new(device, view.extent, None)?);
    }
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, root.size, 16)?;
    let words = root.try_dwords()?;
    words[..LOCAL_SRT_BYTES / 4].fill(0);
    words[4..12].copy_from_slice(&depth.descriptor);
    for (&slot, output) in OUTPUT_SLOTS.iter().zip(&outputs) {
        words[slot / 4..slot / 4 + 8].copy_from_slice(&output.descriptor);
    }
    let mut resident = request.user_data;
    // SGPR0:1 and SRT+0 have no input use in this shader.
    resident[..4].copy_from_slice(&[0, 0, root.va as u32, (root.va >> 32) as u32]);
    let mut buffers = vec![&root, &depth.buffer];
    buffers.extend(outputs.iter().map(|image| &image.buffer));
    submit_depth_dispatch(
        device,
        &ring,
        request,
        &plan.lowered,
        resident.to_vec(),
        &buffers,
    )?;
    if depth.checked_rows()? != logical_d32.bytes {
        return Err("native depth projection changed the staged read-only D32 source".into());
    }
    finish_base_mips(&mut outputs, plan.views.mips, &plan.output_layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_resources::Access;

    #[test]
    #[ignore = "requires the existing private 6296 shader and local SRT capture"]
    fn validates_live_projection_and_exact_mip_ranges() {
        let folder = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_6296_CAPTURE").expect("AMD_DIRECT_6296_CAPTURE"),
        );
        let mut shader = std::fs::read(folder.join("CS_6296111c48427be7.bin")).unwrap();
        let mut srt = std::fs::read(folder.join("depth-reduce-local-srt.bin")).unwrap();
        let mut request = Request {
            groups: GROUPS,
            threads: THREADS,
            initiator: 0x41,
            rsrc1: 0x402c_00c3,
            rsrc2: 0x990,
            rsrc3: 0,
            user_data: [
                0x0e72_8110,
                0x10,
                0x4bef_ff40,
                0x10,
                USER_SCALES[0],
                USER_SCALES[1],
                USER_SCALES[2],
                USER_SCALES[3],
            ],
        };
        let check = |request: &Request, shader: &[u8], srt: &[u8]| {
            validate_projection(
                request,
                shader,
                GuestSpan {
                    guest_va: 0x10_4bef_ff40,
                    access: Access::ReadOnly,
                    bytes: srt,
                },
            )
        };
        let view = check(&request, &shader, &srt).unwrap();
        assert_eq!(view.global_image, 0..0);
        assert_eq!(view.global_mip, 0..0);
        assert_eq!(view.depth, 0x10_5ef6_0000..0x10_5fe6_0000);
        assert_eq!(view.depth_metadata, 0x10_6022_0000..0x10_6026_8000);
        assert_eq!(view.output, 0x10_7d23_0400..0x10_7d4d_b100);
        for (level, (offset, bytes)) in [
            (0xaad00, 0x200000),
            (0x2ad00, 0x80000),
            (0xad00, 0x20000),
            (0x2d00, 0x8000),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(view.mips[level].level as usize, level);
            let start = view.output.start + offset;
            assert_eq!(view.mips[level].data, start..start + bytes);
        }
        srt[0x10 + 24] ^= 1;
        assert!(check(&request, &shader, &srt).is_err());
        srt[0x10 + 24] ^= 1;
        srt[OUTPUT_SLOTS[2]] ^= 1;
        assert!(check(&request, &shader, &srt).is_err());
        srt[OUTPUT_SLOTS[2]] ^= 1;
        request.user_data[7] ^= 1;
        assert!(check(&request, &shader, &srt).is_err());
        request.user_data[7] ^= 1;
        shader[0] ^= 1;
        assert!(check(&request, &shader, &srt).is_err());
    }
}
