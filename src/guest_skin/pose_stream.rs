//! Bounded pose records read by the captured F462 and 3E63 skinning shaders.

use super::{FORMATTED, Reads, View, address, checked_range, dwords, overlaps, variants};
use std::collections::BTreeSet;

const RECORD_BYTES: usize = 16;
const GUEST_RECORDS: u32 = 0x28000;
const MAX_RELATIVE_RECORD: u32 = 0xfff;

pub(super) struct PoseStream {
    pub(super) controls: [u8; 0x4c],
    pub(super) views: [Vec<u8>; 2],
}

pub(super) fn capture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    local: u64,
    primary_joints: &[u8],
) -> Result<Option<PoseStream>, String> {
    checked_range(local, 0x70, 8)?;
    let descriptors = reads.array::<0x20>(checked_range(local + 0x10, 0x20, 8)?)?;
    let [lo, hi] = dwords(&reads.array::<8>(checked_range(local + 0x68, 8, 8)?)?);
    let controls_va = address(lo, hi);
    let mut controls = reads.array::<0x4c>(checked_range(controls_va, 0x4c, 16)?)?;
    let dormant = controls == variants::DISABLED_CONTROLS;
    if descriptors == [0; 0x20] && dormant {
        return Ok(None);
    }

    let position = View::new(dwords(&descriptors), RECORD_BYTES as u32, FORMATTED, "pose")?;
    let mixed = View::new(
        dwords(&descriptors[0x10..]),
        RECORD_BYTES as u32,
        FORMATTED,
        "pose and weight",
    )?;
    if [&position, &mixed]
        .into_iter()
        .any(|view| view.count != GUEST_RECORDS || !view.range.start.is_multiple_of(16))
        || overlaps(&position.range, &mixed.range)
        || !primary_joints.len().is_multiple_of(RECORD_BYTES)
    {
        return Err("skin pose views are outside the measured descriptor layout".into());
    }
    // Both shaders load the inline mixed descriptor before checking the
    // selector, but all-sentinel controls leave no lane that can use it.
    if dormant {
        return Ok(None);
    }

    let words = dwords::<19>(&controls);
    let selectors = &words[..4];
    let origin = *selectors.iter().min().unwrap();
    if origin == u32::MAX
        || selectors[2..] != [u32::MAX; 2]
        || words[16..19] != [0, 0, 1.0_f32.to_bits()]
    {
        return Err(
            "skin pose selectors or branch controls differ from the checked weighted modes".into(),
        );
    }
    for (slot, &base) in selectors.iter().enumerate() {
        let amplitude = f32::from_bits(words[4 + slot]);
        let valid = if base == u32::MAX {
            words[4 + slot] == 0
        } else {
            base < GUEST_RECORDS
                && base - origin <= MAX_RELATIVE_RECORD
                && words[8 + slot] <= MAX_RELATIVE_RECORD
                && amplitude > 0.0
                && amplitude <= 1.0
        };
        if !valid {
            return Err(
                "skin pose selector base, bias or amplitude is outside the private view".into(),
            );
        }
    }

    let mut positions = BTreeSet::new();
    let mut weights = BTreeSet::new();
    for [a, b, c, flags] in primary_joints.chunks_exact(RECORD_BYTES).map(dwords::<4>) {
        // The branch selects base, bias and amplitude in tag order. Sentinel
        // bases disable their tagged lanes before any pose record load.
        let slot = match flags >> 20 {
            0xb21 => 0,
            0xb22 => 1,
            _ => continue,
        };
        let base = selectors[slot];
        if base == u32::MAX {
            continue;
        }
        let start = base - origin;
        for word in [a, b, c] {
            let pose = (word >> 20)
                .checked_sub(1)
                .ok_or("skin active pose index would wrap")?;
            let position = start + pose;
            let weight = start + words[8 + slot] + (pose >> 4);
            if position.max(weight) > MAX_RELATIVE_RECORD {
                return Err("skin pose record window exceeds the private view".into());
            }
            // The weight reads precede the per-lane positive-weight test.
            // Keep all three later transforms even for lanes that test false.
            positions.insert(position);
            weights.insert(weight);
        }
    }

    // Subtract one common origin from the selectors. Their relative spacing
    // and a shared record referenced by both modes are preserved. Both private
    // views are bounded to 64 KiB, with only checked reached records populated.
    let mut views = [
        capture_view(reads, &position, origin, &positions)?,
        Vec::new(),
    ];
    positions.extend(weights);
    views[1] = capture_view(reads, &mixed, origin, &positions)?;
    for (slot, &base) in selectors.iter().enumerate() {
        if base != u32::MAX {
            controls[slot * 4..(slot + 1) * 4].copy_from_slice(&(base - origin).to_le_bytes());
        }
    }
    Ok(Some(PoseStream { controls, views }))
}

fn capture_view<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    view: &View,
    base: u32,
    records: &BTreeSet<u32>,
) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; (records.last().copied().unwrap_or(0) as usize + 1) * RECORD_BYTES];
    for &index in records {
        let record = base
            .checked_add(index)
            .ok_or("skin pose record index overflow")?;
        let offset = index as usize * RECORD_BYTES;
        reads.fetch(
            view.element(record, 0, RECORD_BYTES)?,
            &mut bytes[offset..offset + RECORD_BYTES],
        )?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_pose_rebases_both_views_with_only_authenticated_records() {
        check_rebased_pose(0, 0x734, 0xd8, 0x3f4c_ccce);
        check_rebased_pose(1, 0x4d6, 0xd8, 1.0_f32.to_bits());
    }

    #[test]
    fn both_selectors_preserve_shared_records_and_distinct_weights() {
        const ORIGIN: u32 = 0x100;
        const POSE_BASE: u64 = 0x1000_0000;
        const MIX_BASE: u64 = 0x1100_0000;
        let descriptors = [
            POSE_BASE as u32,
            16 << 16,
            GUEST_RECORDS,
            FORMATTED,
            MIX_BASE as u32,
            16 << 16,
            GUEST_RECORDS,
            FORMATTED,
        ]
        .map(u32::to_le_bytes)
        .concat();
        let joints = [
            1u32 << 20,
            2 << 20,
            10 << 20,
            0xb21 << 20,
            2 << 20,
            3 << 20,
            4 << 20,
            0xb22 << 20,
            0,
            0,
            0,
            0xb23 << 20,
        ]
        .map(u32::to_le_bytes)
        .concat();
        let expected_positions = [0, 1, 9, 10, 11];
        let expected_mixed = [0, 1, 9, 10, 11, 0x20, 0x38];
        let plan = |second_selector: u32| {
            let mut controls = variants::DISABLED_CONTROLS;
            for (at, value) in [
                (0, ORIGIN),
                (4, second_selector),
                (0x10, 1.0_f32.to_bits()),
                (0x14, 0.5_f32.to_bits()),
                (0x20, 0x20),
                (0x24, 0x30),
            ] {
                controls[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            let read = |va, output: &mut [u8]| {
                match va {
                    0x1018 => output.copy_from_slice(&descriptors),
                    0x1070 => output.copy_from_slice(&0x2000u64.to_le_bytes()),
                    0x2000 => output.copy_from_slice(&controls),
                    _ => {
                        let (base, expected): (_, &[_]) = if va < MIX_BASE {
                            (POSE_BASE, &expected_positions)
                        } else {
                            (MIX_BASE, &expected_mixed)
                        };
                        let relative = va - base - 16 * u64::from(ORIGIN);
                        if !relative.is_multiple_of(16)
                            || output.len() != RECORD_BYTES
                            || !expected.contains(&(relative / 16))
                        {
                            return Err("unexpected pose record".into());
                        }
                        output.fill((relative / 16) as u8);
                    }
                }
                Ok(())
            };
            let mut reads = Reads {
                read,
                ranges: Vec::new(),
                destination: None,
            };
            capture(&mut reads, 0x1008, &joints).map(|pose| (pose.unwrap(), reads.ranges.len()))
        };
        let (pose, reads) = plan(ORIGIN + 8).unwrap();
        assert_eq!(dwords::<4>(&pose.controls), [0, 8, u32::MAX, u32::MAX]);
        assert_eq!(pose.views[0].len(), 12 * RECORD_BYTES);
        assert_eq!(pose.views[1].len(), 0x39 * RECORD_BYTES);
        assert_eq!(
            &pose.views[1][9 * RECORD_BYTES..10 * RECORD_BYTES],
            &[9; RECORD_BYTES]
        );
        assert_eq!(&pose.views[1][0x38 * RECORD_BYTES..], &[0x38; RECORD_BYTES]);
        assert_eq!(reads, 3 + expected_positions.len() + expected_mixed.len());
        assert!(plan(ORIGIN + MAX_RELATIVE_RECORD - 1).is_err());
    }

    fn check_rebased_pose(slot: usize, base: u32, bias: u32, amplitude: u32) {
        let local = 0x1008;
        let mut controls = variants::DISABLED_CONTROLS;
        for (offset, value) in [
            (slot * 4, base),
            (0x10 + slot * 4, amplitude),
            (0x20 + slot * 4, bias),
            (0x20 + (1 - slot) * 4, 0x90),
        ] {
            controls[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let pose_va = 0x10000000u32;
        let mix_va = 0x11000000u32;
        let descriptors = [
            pose_va,
            16 << 16,
            GUEST_RECORDS,
            FORMATTED,
            mix_va,
            16 << 16,
            GUEST_RECORDS,
            FORMATTED,
        ];
        let mut joint_data = [0; 2 * RECORD_BYTES];
        for (bytes, word) in joint_data.chunks_exact_mut(4).zip([
            4u32 << 20,
            5 << 20,
            8 << 20,
            (0xb21 + slot as u32) << 20,
            0,
            0,
            0,
            (0xb22 - slot as u32) << 20,
        ]) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        let read = |address: u64, output: &mut [u8]| -> Result<(), String> {
            match address {
                0x1018 => {
                    for (bytes, word) in output.chunks_exact_mut(4).zip(descriptors) {
                        bytes.copy_from_slice(&word.to_le_bytes());
                    }
                }
                0x1070 => output.copy_from_slice(&0x2000u64.to_le_bytes()),
                0x2000 => output.copy_from_slice(&controls),
                _ => {
                    let source = if address >= u64::from(mix_va) {
                        mix_va
                    } else {
                        pose_va
                    };
                    let Some(relative) =
                        address.checked_sub(u64::from(source) + 16 * u64::from(base))
                    else {
                        return Err("pose test address underflow".into());
                    };
                    let index = relative / 16;
                    if !relative.is_multiple_of(16)
                        || output.len() != 16
                        || !(matches!(index, 3 | 4 | 7)
                            || index == u64::from(bias) && source == mix_va)
                    {
                        return Err("unexpected pose record in test".into());
                    }
                    output.fill(index as u8);
                }
            }
            Ok(())
        };
        let mut reads = Reads {
            read,
            ranges: Vec::new(),
            destination: None,
        };
        let pose = capture(&mut reads, local, &joint_data)
            .unwrap()
            .unwrap();
        let mut rebased = [u32::MAX; 4];
        rebased[slot] = 0;
        assert_eq!(dwords::<4>(&pose.controls), rebased);
        assert_eq!(pose.controls[0x10..], controls[0x10..]);
        assert_eq!(pose.views[0].len(), 8 * RECORD_BYTES);
        assert_eq!(pose.views[1].len(), (bias as usize + 1) * RECORD_BYTES);
        assert_eq!(pose.views[0][7 * RECORD_BYTES..], [7; RECORD_BYTES]);
        assert_eq!(
            pose.views[1][bias as usize * RECORD_BYTES..],
            [bias as u8; RECORD_BYTES]
        );
        assert_eq!(reads.ranges.len(), 10);
        joint_data[..4].fill(0);
        assert!(capture(&mut reads, local, &joint_data).is_err());
    }
}
