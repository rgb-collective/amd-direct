//! Observed alternate primary-only skinning paths.

use super::{RAW, Reads, View, address, checked_range, dwords, variants};
use std::collections::BTreeSet;

pub(super) fn validate_dormant_pose<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    local: u64,
) -> Result<(), String> {
    // The packed selector compare with -1 extinguishes every lane before
    // accessing pose data. With v7 still zero, the second pose stage exits too.
    // Only the local+0x20 descriptor is scalar-loaded even on the dormant path.
    let descriptors = reads.array::<32>(checked_range(local + 0x10, 32, 8)?)?;
    if descriptors != [0; 32] {
        for each in descriptors.chunks_exact(16) {
            let view = View::new(dwords(each), 16, super::FORMATTED, "dormant pose")?;
            if view.count != 0x28000 || !view.range.start.is_multiple_of(16) {
                return Err("37D2 dormant pose descriptor differs from the observed layout".into());
            }
        }
    }
    let [lo, hi] = dwords(&reads.array::<8>(checked_range(local + 0x68, 8, 8)?)?);
    let controls = reads.array::<0x4c>(checked_range(address(lo, hi), 0x4c, 16)?)?;
    if controls != variants::DISABLED_CONTROLS {
        return Err("37D2 dynamic pose controls have no proof for active pose input".into());
    }
    Ok(())
}

pub(super) fn capture_delta<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    local: u64,
    joint_width: usize,
    primary: &[u8],
) -> Result<Vec<u8>, String> {
    let descriptor = dwords(&reads.array::<16>(checked_range(local + 0x50, 16, 8)?)?);
    let view = View::new(descriptor, 1, RAW, "position delta")?;
    if joint_width == 4 {
        const COMPACT_DELTA_BYTES: u32 = 0x12d8;
        if view.count != COMPACT_DELTA_BYTES {
            return Err(
                "4099 compact joint delta descriptor differs from the observed extent".into(),
            );
        }
        // The four U8 indices at +0x710..0x728 are all zero-extended. Thus
        // byte 3 of v3 cannot be 0xb6 at +0x76c and no delta data is read.
        // Keep the nonzero descriptor count so the shader still adds +0.
        return Ok(vec![0; COMPACT_DELTA_BYTES as usize]);
    }
    if joint_width != 16 || !primary.len().is_multiple_of(16) {
        return Err("4099 expected the audited packed 16-byte joint format".into());
    }
    let indices = primary
        .chunks_exact(16)
        .map(dwords::<4>)
        .filter_map(|j| (j[3] >> 24 == 0xb6).then_some(j[2] >> 16))
        .filter_map(|id| id.checked_sub(1))
        .collect::<BTreeSet<_>>();
    let maximum = *indices
        .last()
        .ok_or("4099 has no selected packed delta record")?;
    let header = reads.array::<32>(view.window(0, 32)?)?;
    let h = dwords::<8>(&header);
    if h[0] != 1
        || h[7] != 0
        || h[1..7]
            .iter()
            .any(|&bits| !f32::from_bits(bits).is_finite())
    {
        return Err("4099 delta header differs from the archived finite packed mode".into());
    }
    let mut delta = vec![0; 32 + 8 * (1 + maximum as usize)];
    delta[..32].copy_from_slice(&header);
    for at in indices {
        let offset = 32 + 8 * at as usize;
        reads.fetch(view.window(offset, 8)?, &mut delta[offset..offset + 8])?;
    }
    Ok(delta)
}
