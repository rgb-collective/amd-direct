//! Exact displacement windows for the captured 2C06 skinning shader.

use super::{MAX_MESH_BYTES, RAW, Reads, View, address, checked_range, dwords};
use std::ops::Range;

pub(super) const JOB_CONTROL_OFFSET: usize = 0x5c;
pub(super) const DESCRIPTOR_OFFSETS: [usize; 3] = [0, 0x30, 0x50];

pub(super) struct Displacement {
    pub(super) job_control: u32,
    pub(super) controls: [u8; 16],
    pub(super) streams: [Vec<u8>; 3],
}

pub(super) fn capture<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    local: u64,
    job: u64,
    joint_width: usize,
    primary_joints: &[u8],
) -> Result<Displacement, String> {
    let [flags] =
        dwords(&reads.array::<4>(checked_range(job + JOB_CONTROL_OFFSET as u64, 4, 4)?)?);
    if !matches!((joint_width, flags), (16, 0x73) | (4, 0x71)) {
        return Err("skin displacement job control differs from the captures".into());
    }
    let [lo, hi] = dwords(&reads.array::<8>(checked_range(local + 0x78, 8, 8)?)?);
    let controls = reads.array::<16>(checked_range(address(lo, hi), 16, 4)?)?;
    let [base, normals, _, mode] = dwords(&controls);
    let descriptor = |reads: &mut Reads<F>, offset| {
        reads
            .array::<16>(checked_range(local + offset as u64, 16, 4)?)
            .map(|bytes| dwords::<4>(&bytes))
    };
    let [first_slot, second_slot, packed_slot] = DESCRIPTOR_OFFSETS;

    let mut streams = std::array::from_fn(|_| Vec::new());
    let joints = primary_joints.chunks_exact(16).map(dwords::<4>);
    match mode {
        // The zero branch at 0x764 skips both paired descriptors and loads only
        // the packed descriptor at 0xc3c.
        0 if joint_width == 4 && controls == [0; 16] => {
            let view = View::new(
                descriptor(reads, packed_slot)?,
                1,
                RAW,
                "packed displacement",
            )?;
            // The U8 decode at 0x72c clears v3[31:8]. The optional pose
            // load at 0xc8c requires 0xb6 in v3[31:24], so preserve the
            // descriptor's nonzero-count branch without staging pose records.
            streams[2] = capture_stream(reads, &view, vec![0..28])?;
        }
        0 if controls == [0; 16] => {
            let view = View::new(
                descriptor(reads, packed_slot)?,
                1,
                RAW,
                "packed displacement",
            )?;
            let mut windows = vec![0..28];
            for [_, _, joint, tagged] in joints {
                if tagged >> 24 == 0xb6
                    && let Some(index) = (joint >> 16).checked_sub(1)
                {
                    let offset = 32 + index as usize * 8;
                    windows.push(offset..offset + 8);
                }
            }
            streams[2] = capture_stream(reads, &view, windows)?;
            // The captured nonzero header selects the eight-byte packed reads
            // at 0xcb8. The other branch uses twelve-byte float records.
            if dwords::<1>(&streams[2])[0] != 1 {
                return Err("skin packed displacement header differs from the captures".into());
            }
        }
        // The byte joint decode clears v3's high byte. Both paired record
        // branches require tags from that byte, so neither reaches its backing.
        1 if joint_width == 4 => {
            for slot in [first_slot, second_slot] {
                let raw = descriptor(reads, slot)?;
                if raw != [0; 4] {
                    View::new(raw, 1, RAW, "dormant paired displacement")?;
                }
            }
        }
        // Both paired surfaces have the same address arithmetic. Only the
        // first contains the optional per-vertex packed normal. The branch at
        // 0xc2c skips the alternative packed descriptor at 0xc3c.
        1 if joint_width == 16 && (base | normals) & 3 == 0 => {
            let base = base as usize;
            let normals = normals as usize;
            let mut paired = vec![base..base + 28];
            let mut normal = Vec::new();
            for [first, second, third, tagged] in joints {
                let index = match tagged >> 24 {
                    // Early 0xffff sentinel leaves this lane out of the first pair.
                    0xb6 if second != 0xffff => {
                        let index = (second >> 16)
                            .checked_sub(1)
                            .ok_or("skin pose displacement index would wrap")?
                            as usize;
                        if first < 0xffff_0000 {
                            let offset = base + normals + index * 4;
                            normal.push(offset..offset + 4);
                        }
                        index
                    }
                    0x54 => ((third >> 28) << 12 | ((tagged >> 12) & 0xfff)) as usize,
                    _ => continue,
                };
                let offset = base + 28 + index * 8;
                paired.push(offset..offset + 8);
            }
            let first = View::new(
                descriptor(reads, first_slot)?,
                1,
                RAW,
                "first pose displacement",
            )?;
            let second = View::new(
                descriptor(reads, second_slot)?,
                1,
                RAW,
                "second pose displacement",
            )?;
            streams[1] = capture_stream(reads, &second, paired.clone())?;
            paired.extend(normal);
            streams[0] = capture_stream(reads, &first, paired)?;
        }
        _ => return Err("skin displacement control or descriptor pairing is unsupported".into()),
    }
    Ok(Displacement {
        job_control: flags,
        controls,
        streams,
    })
}

fn capture_stream<F: FnMut(u64, &mut [u8]) -> Result<(), String>>(
    reads: &mut Reads<F>,
    view: &View,
    mut windows: Vec<Range<usize>>,
) -> Result<Vec<u8>, String> {
    windows.sort_unstable_by_key(|window| window.start);
    let mut merged: Vec<Range<usize>> = Vec::new();
    for window in windows {
        if let Some(last) = merged.last_mut()
            && window.start <= last.end
        {
            last.end = last.end.max(window.end);
        } else {
            merged.push(window);
        }
    }
    let size = merged.last().unwrap().end;
    if size > MAX_MESH_BYTES {
        return Err("skin displacement windows exceed the bounded native staging size".into());
    }
    let mut bytes = vec![0; size];
    for window in merged {
        reads.fetch(view.window(window.start, window.len())?, &mut bytes[window])?;
    }
    Ok(bytes)
}
