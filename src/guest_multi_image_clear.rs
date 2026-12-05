//! Native execution of the captured 0d5b four-image compute clear.
//!
//! The measured launches select four levels of one uncompressed R_X mip chain.
//! Four private native images keep the shader's write rectangles isolated, and
//! only verified texels are published into their measured guest storage.

use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::ops::Range;

mod execute;
pub use execute::{Output, Views, execute, validate};

pub const SHADER_BYTES: usize = 64 * size_of::<u32>();
pub const ROOT_BYTES: usize = 0x88;
pub const SCALAR_POINTER_OFFSET: usize = 0x80;
pub const SCALAR_BYTE_OFFSET: usize = 0x18;
pub const SCALAR_BYTES: usize = 8;
pub const THREADS: [u32; 3] = [8, 8, 1];
pub const INITIATOR: u32 = 0x41;
pub const RSRC: [u32; 3] = [0x402c_0183, 0x984, 0];

const NATIVE_VGPRS: u32 = 16;
const GROUP_COUNTS: [u32; 3] = [8, 128, 256];
const VA_LIMIT: u64 = 1 << 48;
const SHA256: [u8; 32] = [
    0xbb, 0x6d, 0x43, 0x64, 0xc0, 0xd8, 0x36, 0x0a, 0x1c, 0x3d, 0xd9, 0xd8, 0x77, 0xb7, 0xb2, 0x8f,
    0x7e, 0x02, 0x0c, 0xb0, 0x3f, 0x57, 0x14, 0x94, 0x2c, 0x63, 0xc8, 0x7c, 0xbd, 0x68, 0x58, 0x6d,
];

#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Exact guest workgroup dimensions. The caller verifies effective zero starts.
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    /// Root GPU address in the two shader-visible user SGPRs.
    pub user_data: [u32; 2],
}

/// A dispatched origin-anchored rectangle, before any image-descriptor bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    pub descriptor_offset: usize,
    pub extent: [u32; 2],
    /// Shared by lanes writing the same texel. Their scalar-derived values are identical.
    pub writes_per_texel: u32,
}

pub struct LoweredClear {
    pub shader: rdna2::Lowered,
    pub root: Range<u64>,
    pub stores: [Store; 4],
}

fn checked_launch(request: &Request) -> Result<(Range<u64>, [Store; 4]), String> {
    let [x, y, z] = request.groups;
    if x != y
        || z != 1
        || !GROUP_COUNTS.contains(&x)
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("four-image clear launch differs from the captured wave64 dispatches".into());
    }
    let [lo, hi] = request.user_data;
    let start = u64::from(lo) | u64::from(hi) << 32;
    let end = start
        .checked_add(ROOT_BYTES as u64)
        .filter(|&end| end <= VA_LIMIT);
    let root = match end {
        Some(end) if start >= 4096 && start.is_multiple_of(8) => start..end,
        _ => return Err("four-image clear requires a complete aligned 48-bit SRT".into()),
    };
    let side = x * THREADS[0];
    let stores = [
        // Four stores per lane at 2*(x,y) plus disjoint (0/1, 0/1) offsets.
        Store {
            descriptor_offset: 0x00,
            extent: [side * 2; 2],
            writes_per_texel: 1,
        },
        // Right-shifting both coordinates groups 4×4 or 2×2 equal writes.
        Store {
            descriptor_offset: 0x20,
            extent: [side / 4; 2],
            writes_per_texel: 16,
        },
        Store {
            descriptor_offset: 0x40,
            extent: [side / 2; 2],
            writes_per_texel: 4,
        },
        Store {
            descriptor_offset: 0x60,
            extent: [side; 2],
            writes_per_texel: 1,
        },
    ];
    Ok((root, stores))
}

/// Lower the exact captured binary and prove its launch and shader coordinate rectangles.
/// Descriptors of the four stores, and the constant pair reached through the SRT pointer,
/// must be verified by the caller before any native GPU submission.
pub fn lower(request: &Request, shader: &[u8]) -> Result<LoweredClear, String> {
    let (root, stores) = checked_launch(request)?;
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("four-image clear shader differs from the audited capture".into());
    }
    let words: Vec<_> = shader
        .chunks_exact(size_of::<u32>())
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let shader = rdna2::lower(&words)?;
    rdna2::verify(&words, &shader)?;
    if !shader.code.starts_with(&words) || shader.vgprs > NATIVE_VGPRS {
        return Err(
            "four-image clear requires its unchanged native instructions and 16 VGPR allocation"
                .into(),
        );
    }
    Ok(LoweredClear {
        shader,
        root,
        stores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(groups: u32, root: u64) -> Request {
        Request {
            groups: [groups, groups, 1],
            threads: THREADS,
            initiator: INITIATOR,
            rsrc1: RSRC[0],
            rsrc2: RSRC[1],
            rsrc3: RSRC[2],
            user_data: [root as u32, (root >> 32) as u32],
        }
    }

    #[test]
    fn every_measured_dispatch_has_the_expected_store_bounds() {
        for (groups, expected) in [
            (8, [128, 16, 32, 64]),
            (128, [2048, 256, 512, 1024]),
            (256, [4096, 512, 1024, 2048]),
        ] {
            let (root, stores) = checked_launch(&request(groups, 0x100_0128)).unwrap();
            assert_eq!(root, 0x100_0128..0x100_01b0);
            for (index, store) in stores.iter().enumerate() {
                assert_eq!(store.descriptor_offset, index * 0x20);
                assert_eq!(store.extent, [expected[index]; 2]);
                assert_eq!(store.writes_per_texel, [1, 16, 4, 1][index]);
            }
        }
    }

    #[test]
    fn rejects_other_dispatches_and_wrapping_or_misaligned_roots() {
        let good = request(128, 0x10_4bd3_ea28);
        for malformed in [
            Request {
                groups: [128, 8, 1],
                ..good
            },
            Request {
                groups: [64, 64, 1],
                ..good
            },
            Request {
                threads: [8, 4, 1],
                ..good
            },
            Request {
                initiator: 0x61,
                ..good
            },
            Request {
                rsrc2: RSRC[1] | 1,
                ..good
            },
            request(128, 0x10_4bd3_ea24),
            request(128, VA_LIMIT - 0x80),
        ] {
            assert!(checked_launch(&malformed).is_err());
        }
        assert!(lower(&good, &[0; SHADER_BYTES]).is_err());
    }

    #[test]
    #[ignore = "requires the existing private captured 0d5b shader bytes"]
    fn actual_program_lowers_for_all_three_launches() {
        let path = std::env::var_os("AMD_DIRECT_0D5B_SHADER").expect("AMD_DIRECT_0D5B_SHADER");
        let mut code = std::fs::read(path).unwrap();
        for (groups, root) in [(128, 0x104bd3ea28), (8, 0x104bd3e968), (256, 0x104bd3e788)] {
            let result = lower(&request(groups, root), &code).unwrap();
            assert_eq!(result.shader.vgprs, 15);
            assert_eq!(result.shader.mads, 0);
            assert_eq!(result.shader.image_sample_adjustments, 0);
            assert_eq!(result.shader.branches, 0);
        }
        code[8] ^= 1;
        assert!(lower(&request(8, 0x104bd3e968), &code).is_err());
    }
}
