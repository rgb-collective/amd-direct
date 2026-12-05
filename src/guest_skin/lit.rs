//! The A6CE path with its optional texture and material stage disabled.

use super::{Reads, checked_range, dwords};
use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

pub(super) const RSRC: [u32; 3] = [0x402c_0307, 0x8c, 0];
pub(super) const MAX_GROUPS: u32 = 38;
const SHADER_BYTES: usize = 3512 * 4;
const AUX_STREAM: u64 = 0x50;
const SHA256: [u8; 32] = [
    0xbe, 0xe1, 0x52, 0xf0, 0x01, 0x02, 0x52, 0xa2, 0x9f, 0xb7, 0xdf, 0xff, 0xa3, 0x99, 0x47, 0xe0,
    0x31, 0xad, 0xea, 0xd7, 0x4a, 0x32, 0xb4, 0x28, 0x56, 0x7d, 0x6e, 0xa6, 0x1d, 0xa3, 0x4b, 0xdb,
];

pub(super) fn lower(shader: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static LOWERED: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("lit skin shader differs from the authenticated A6CE program".into());
    }
    LOWERED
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
            ) != (5128, 65, 577, 101)
                || lowered.image_sample_adjustments != 0
                || lowered.pc_relocs != 0
                || !lowered.islands.is_empty()
            {
                return Err("lit skin lowering differs from the audited wave32 program".into());
            }
            Ok(lowered)
        })
        .as_ref()
        .map_err(Clone::clone)
}

pub(super) fn validate_controls<F>(reads: &mut Reads<F>, job_va: u64) -> Result<(), String>
where
    F: FnMut(u64, &mut [u8]) -> Result<(), String>,
{
    let address = job_va
        .checked_add(AUX_STREAM)
        .ok_or("lit skin job address overflow")?;
    let [stream] = dwords(&reads.array::<4>(checked_range(address, 4, 4)?)?);
    // 0x1140 loads the stream, then 0x115c–0x11c0 intersect the lane
    // condition with a uniform zero mask. Only the original two output
    // streams and their visibility handling remain reachable.
    if stream != 0 {
        return Err("lit skin job enables the unaudited material sampling path".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lit_skin_requires_the_captured_zero_auxiliary_stream() {
        for value in [0_u32, 1, u32::MAX] {
            let mut reads = Reads {
                read: |address, dst: &mut [u8]| {
                    assert_eq!((address, dst.len()), (0x1050, 4));
                    dst.copy_from_slice(&value.to_le_bytes());
                    Ok(())
                },
                ranges: Vec::new(),
                destination: None,
            };
            assert_eq!(validate_controls(&mut reads, 0x1000).is_ok(), value == 0);
            assert_eq!(reads.ranges, [0x1050..0x1054]);
        }
    }
}
