//! Authenticates the additional captured packed skinning shaders.

use super::{
    DISPLACEMENT_RSRC, DISPLACEMENT_SHADER_BYTES, INITIATOR, POSITION_ONLY_RSRC,
    POSITION_ONLY_SHADER_BYTES, Reads, Request, THREADS, address, checked_range, dwords,
};
use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

pub(super) const PACKED_WEIGHTS_RSRC1: u32 = 0x402c_0149;
pub(super) const MORPH_RSRC1: u32 = 0x402c_0147;
pub(super) const MORPH_WEIGHTS_RSRC1: u32 = 0x402c_018a;
pub(super) const SHARED_INFLUENCES_RSRC1: u32 = 0x402c_0145;

pub(super) const DORMANT_MORPH_SHARED_BYTES: usize = 1868 * 4;
const POSITION_DELTA_BYTES: usize = 1200 * 4;
pub(super) const POSITION_DELTA_RSRC1: u32 = 0x402c0185;
const DORMANT_MORPH_SHARED_SHA: [u8; 32] = [
    0x00, 0x65, 0x74, 0x65, 0xdb, 0x86, 0x36, 0xf3, 0x47, 0x89, 0xf0, 0xd1, 0x33, 0xc2, 0x39, 0xd4,
    0xaa, 0x3f, 0x63, 0x25, 0x1a, 0xd4, 0xd9, 0x95, 0xee, 0x2f, 0xd6, 0xee, 0x31, 0xab, 0x03, 0xaa,
];
const POSITION_DELTA_SHA: [u8; 32] = [
    0x81, 0xcb, 0x45, 0xb0, 0xbc, 0x3d, 0x23, 0x42, 0xbc, 0x62, 0x94, 0xa4, 0x2e, 0xe9, 0x37, 0x5e,
    0xe1, 0xa0, 0xd3, 0x1a, 0x1b, 0x3e, 0xf2, 0x49, 0xb2, 0x9f, 0xb6, 0x25, 0xcb, 0xb5, 0x7a, 0x15,
];
const PACKED_WEIGHTS_SHADER_BYTES: usize = 1756 * 4;
const MORPH_SHADER_BYTES: usize = 2424 * 4;
const MORPH_WEIGHTS_SHADER_BYTES: usize = 2488 * 4;
const SHARED_INFLUENCES_SHADER_BYTES: usize = 1136 * 4;
const SHARED_INFLUENCES_SHA: [u8; 32] = [
    0x98, 0xcb, 0x6a, 0x7d, 0x18, 0xa0, 0x35, 0x5c, 0xaf, 0xd4, 0x82, 0x3c, 0x32, 0xb1, 0xb2, 0x90,
    0xa2, 0x97, 0x1f, 0xa7, 0x4b, 0x1b, 0x71, 0x16, 0xf2, 0x84, 0xc3, 0xc8, 0xdc, 0x9c, 0x16, 0x0d,
];
const PACKED_WEIGHTS_SHA: [u8; 32] = [
    0x1d, 0x26, 0xfe, 0xbe, 0x2d, 0x77, 0x6a, 0x91, 0xce, 0x18, 0x49, 0x49, 0x76, 0x73, 0x36, 0x8b,
    0xb8, 0x90, 0xee, 0x2b, 0x61, 0xb9, 0x22, 0xd8, 0xbd, 0x65, 0x1b, 0x9f, 0x7f, 0x3e, 0x1e, 0x76,
];
const MORPH_SHA: [u8; 32] = [
    0x84, 0xc6, 0x1c, 0xe8, 0xf7, 0x54, 0x74, 0xc2, 0x1b, 0x48, 0x54, 0x8b, 0x61, 0x9e, 0x99, 0x1c,
    0xc5, 0xa5, 0x4b, 0xc8, 0x19, 0x1b, 0x5b, 0x9d, 0xad, 0xa1, 0x53, 0xe4, 0x00, 0x9f, 0x96, 0x5e,
];
const MORPH_WEIGHTS_SHA: [u8; 32] = [
    0xfd, 0xec, 0x4c, 0xfc, 0x21, 0x7b, 0xb7, 0x71, 0x6b, 0x2f, 0xd9, 0x1a, 0x58, 0xda, 0x88, 0xb8,
    0x23, 0x0c, 0x25, 0x8f, 0x67, 0xb1, 0x45, 0x51, 0xfc, 0xb1, 0x8a, 0x27, 0x74, 0x7d, 0xa2, 0x52,
];
const DISPLACEMENT_SHA: [u8; 32] = [
    0xab, 0x40, 0xaa, 0x52, 0xc1, 0x77, 0xd7, 0xef, 0x44, 0x24, 0xf8, 0x24, 0xa0, 0x23, 0xb5, 0xf8,
    0x6e, 0xde, 0x2a, 0x49, 0x5b, 0xec, 0xa3, 0x50, 0xd5, 0x1a, 0x65, 0xa9, 0xa3, 0x72, 0x1a, 0x87,
];
const POSITION_ONLY_SHA: [u8; 32] = [
    0x91, 0x30, 0x62, 0xf5, 0x42, 0x23, 0x6f, 0x7e, 0x46, 0xb1, 0xf1, 0x33, 0xd1, 0x9c, 0xf7, 0xb3,
    0xf6, 0xfa, 0xdc, 0xb4, 0x3f, 0x25, 0x82, 0xfe, 0xb2, 0x5a, 0x38, 0xb9, 0x68, 0x46, 0x4a, 0x19,
];

pub(super) const DISABLED_CONTROLS: [u8; 0x4c] = {
    let mut bytes = [0; 0x4c];
    let mut index = 0;
    while index < 16 {
        bytes[index] = 0xff;
        index += 1;
    }
    bytes[0x4a] = 0x80;
    bytes[0x4b] = 0x3f;
    bytes
};

pub(super) fn lower(
    request: &Request,
    shader: &[u8],
) -> Option<Result<&'static rdna2::Lowered, String>> {
    static PACKED_WEIGHTS: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static MORPH: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static MORPH_WEIGHTS: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static DISPLACEMENT: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static POSITION_ONLY: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static SHARED_INFLUENCES: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();

    static DORMANT_MORPH_SHARED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    static POSITION_DELTA: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    let (digest, rsrc1, shape, cache) = match shader.len() {
        DORMANT_MORPH_SHARED_BYTES => (
            DORMANT_MORPH_SHARED_SHA,
            MORPH_RSRC1,
            (2716, 65, 299, 62),
            &DORMANT_MORPH_SHARED,
        ),
        POSITION_DELTA_BYTES => (
            POSITION_DELTA_SHA,
            POSITION_DELTA_RSRC1,
            (1664, 48, 160, 59),
            &POSITION_DELTA,
        ),
        SHARED_INFLUENCES_SHADER_BYTES => (
            SHARED_INFLUENCES_SHA,
            SHARED_INFLUENCES_RSRC1,
            (1600, 48, 157, 55),
            &SHARED_INFLUENCES,
        ),
        POSITION_ONLY_SHADER_BYTES => (
            POSITION_ONLY_SHA,
            POSITION_ONLY_RSRC[0],
            (656, 33, 60, 21),
            &POSITION_ONLY,
        ),
        PACKED_WEIGHTS_SHADER_BYTES => (
            PACKED_WEIGHTS_SHA,
            PACKED_WEIGHTS_RSRC1,
            (2540, 81, 266, 61),
            &PACKED_WEIGHTS,
        ),
        MORPH_SHADER_BYTES => (MORPH_SHA, MORPH_RSRC1, (3656, 65, 445, 72), &MORPH),
        MORPH_WEIGHTS_SHADER_BYTES => (
            MORPH_WEIGHTS_SHA,
            MORPH_WEIGHTS_RSRC1,
            (3656, 85, 411, 68),
            &MORPH_WEIGHTS,
        ),
        DISPLACEMENT_SHADER_BYTES => (
            DISPLACEMENT_SHA,
            DISPLACEMENT_RSRC[0],
            (4620, 81, 578, 91),
            &DISPLACEMENT,
        ),
        _ => return None,
    };
    if Sha256::digest(shader).as_slice() != digest {
        return None;
    }
    if request.threads != THREADS
        || request.initiator != INITIATOR
        || request.rsrc != [rsrc1, 0x8c, 0]
    {
        return Some(Err(
            "skin variant launch differs from its audited wave32 profile".into(),
        ));
    }

    Some(
        cache
            .get_or_init(|| {
                let words: Vec<_> = shader
                    .chunks_exact(4)
                    .map(|word| dwords::<1>(word)[0])
                    .collect();
                let lowered = rdna2::lower(&words)?;
                rdna2::verify(&words, &lowered)?;
                if (
                    lowered.code.len(),
                    lowered.vgprs,
                    lowered.mads,
                    lowered.branches,
                ) != shape
                    || lowered.pc_relocs != 0
                    || lowered.image_sample_adjustments != 0
                    || !lowered.islands.is_empty()
                {
                    return Err("skin variant lowering differs from its audited shape".into());
                }
                Ok(lowered)
            })
            .as_ref()
            .map_err(Clone::clone),
    )
}

/// 3E63's compact joint decode at +0x664 leaves only an eight-bit index in v17.
/// Its tag and mode at +0x11c0 are zero, so +0x1258 and +0x1518 both skip the
/// indexed pose loads. The scalar reads before +0x1258 are still reached, but
/// their values have no surviving uses. Native staging can bind the defaults.
pub(super) fn validate_compact_pose_reads<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    local_va: u64,
) -> Result<(), String> {
    checked_range(local_va, 0x70, 8)?;
    let [lo, hi] = dwords(&reads.array::<8>(checked_range(local_va + 0x68, 8, 8)?)?);
    reads.array::<16>(checked_range(address(lo, hi), 16, 16)?)?;
    reads.array::<16>(checked_range(local_va + 0x20, 16, 8)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_pose_reads_only_reached_scalars() {
        let validate = |controls_va: u64, destination| {
            let read = |va, output: &mut [u8]| {
                match (va, output.len()) {
                    (0x1068, 8) => output.copy_from_slice(&controls_va.to_le_bytes()),
                    (0x1020 | 0x2000, 16) => output.fill(0xa5),
                    _ => return Err("unexpected compact pose read".into()),
                }
                Ok(())
            };
            let mut reads = Reads {
                read,
                ranges: Vec::new(),
                destination,
            };
            validate_compact_pose_reads(&mut reads, 0x1000).map(|()| reads.ranges)
        };
        assert_eq!(
            validate(0x2000, None).unwrap(),
            [0x1068..0x1070, 0x2000..0x2010, 0x1020..0x1030]
        );
        assert!(validate(0x2004, None).is_err());
        assert!(validate(0x2000, Some(0x2004..0x200c)).is_err());
    }
}
