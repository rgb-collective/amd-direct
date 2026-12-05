//! Exact captured scene volume and formatted record dispatches on GFX1036.

use super::native::{bind_images, download_outputs, submit};
use super::propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage};
use super::{ImageView, Output, Request, address, checked_range, dwords, exact_span, overlap};
use crate::amdgpu::{DOMAIN_GTT, Device, IpType};
use crate::guest_resources::GuestSpan;
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, tile};
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const E19D_DWORDS: usize = 480;
pub const RECORD_DWORDS: usize = 204;
pub const SRT_BYTES: usize = 48;

const VOLUME_SHA256: [u8; 32] = [
    0x16, 0x58, 0x6c, 0xd2, 0x1d, 0xb6, 0xb7, 0x54, 0xb7, 0xdc, 0xd4, 0x55, 0x3b, 0x32, 0x1a, 0x7b,
    0x42, 0x8b, 0x77, 0xb0, 0xf9, 0x74, 0xf5, 0x15, 0x92, 0x36, 0x74, 0x94, 0x5b, 0x82, 0x5e, 0xd5,
];
const RECORD_SHA256: [u8; 32] = [
    0xb8, 0x67, 0x18, 0x5e, 0xc9, 0xe6, 0xa7, 0xbe, 0x3f, 0x91, 0xcc, 0x5d, 0x43, 0xe7, 0x64, 0x6e,
    0xa3, 0xd1, 0xd5, 0x62, 0xdc, 0xb3, 0xf2, 0x0d, 0x30, 0x17, 0x5a, 0x23, 0x2d, 0x9e, 0x11, 0x19,
];

const GLOBAL_POINTER_OFFSET: usize = 0xb58;
const VOLUME_SCALAR_BYTES: usize = 0x7000;
const VOLUME_CONFIG_OFFSET: usize = 0x5a20;
const VOLUME_SCALAR_ROW_STRIDE: usize = 0x90;
const VOLUME_SCALAR_ROW_END: usize = 0x5a80 + 16 * 4;
const VOLUME_MAX_SCALAR_ROWS: u32 =
    (1 + (VOLUME_SCALAR_BYTES - VOLUME_SCALAR_ROW_END) / VOLUME_SCALAR_ROW_STRIDE) as u32;
const VOLUME_EXTENT: [u32; 3] = [32, 32, 64];
const VOLUME_FORMAT: u32 = 20;
const VOLUME_BYTES: u64 = 262_144;
const VOLUME_SRT_OFFSET: usize = 0x10;

const RECORD_STRIDE: usize = 36;
const RECORD_THREADS: u32 = 32;
const MAX_RECORD_GROUPS: u32 = 2;
const COEFFICIENT_COUNT: u32 = 128;
const COEFFICIENT_STRIDE: usize = 32;
const SHARED_COLOR_OFFSET: usize = 0x70;
const SHARED_COLOR_COUNT: u32 = 0x2304;
const RECORD_SRT_OFFSET: usize = 0x20;
const OUTPUT_RECORD_BYTES: usize = 8;
const OUTPUT_RECORDS: u32 = 320;
const OUTPUT_RECORD_CONTROL: u32 = 0x0004_7fac;
const GUARD_BYTES: usize = 4096;
const POISON: u8 = 0xa5;

#[derive(Debug)]
pub struct Views {
    /// Exactly the bytes this call will publish, after a successful fence.
    pub output: Range<u64>,
    pub requires_before: bool,
    pub srt_offset: usize,
    /// Present for the tile-backed volume and absent for raw buffer bytes.
    pub image: Option<ImageView>,
}

enum Program {
    Volume,
    Records { count: u32 },
}

enum Inputs {
    Volume {
        records: Option<Vec<u8>>,
        scalars: Vec<u8>,
    },
    Records {
        records: Vec<u8>,
        coefficients: Vec<u8>,
        shared_color: Option<SharedColor>,
        count: u32,
    },
}

struct SharedColor {
    descriptor: [u32; 4],
    bytes: Vec<u8>,
}

fn program(request: &Request, shader: &[u8]) -> Result<Program, String> {
    let registers = [request.rsrc1, request.rsrc2, request.rsrc3];
    if shader.len() == E19D_DWORDS * 4
        && request.groups == [8; 3]
        && request.threads == [4; 3]
        && request.initiator == 0x41
        && registers == [0x402c_010d, 0x1388, 0]
        && Sha256::digest(shader).as_slice() == VOLUME_SHA256
    {
        return Ok(Program::Volume);
    }

    let count = request.user_data[4];
    if shader.len() == RECORD_DWORDS * 4
        // The authenticated shader masks all lanes with indices at or above this count.
        && (1..=MAX_RECORD_GROUPS * RECORD_THREADS).contains(&count)
        && request.groups == [count.div_ceil(RECORD_THREADS), 1, 1]
        && request.threads == [RECORD_THREADS, 1, 1]
        && request.initiator == 0x8041
        && registers == [0x402c_0044, 0x8a, 0]
        && Sha256::digest(shader).as_slice() == RECORD_SHA256
    {
        return Ok(Program::Records { count });
    }
    Err("scene record shader or launch differs from the captured profiles".into())
}

fn volume_view(srt: &[u8]) -> Result<ImageView, String> {
    let raw = TSharp(dwords(&srt[VOLUME_SRT_OFFSET..]));
    let [lo, hi, ext, ctrl, depth, mip, extra, meta] = raw.0;
    if [hi & !0xff, ext, ctrl, depth, mip, extra, meta]
        != [0xc140_0000, 0x0007_c007, 0xa050_0204, 63, 0x0070_0000, 0, 0]
    {
        return Err("scene record output T# differs from the captured R32_UINT volume".into());
    }
    let format = tile::format(VOLUME_FORMAT).ok_or("unknown scene record image format")?;
    let surface = raw.surface(format, 1, 1)?;
    let guest = tile::Layout::new(&surface)?;
    let linear = tile::Layout::new(&surface.with_mode(tile::LINEAR))?;
    if guest.total_size != VOLUME_BYTES
        || linear.mips[0].depth != VOLUME_EXTENT[2]
        || linear.mips[0].pitch * format.bytes != 256
        || linear.total_size != linear.slice_size * u64::from(VOLUME_EXTENT[2])
    {
        return Err("scene record volume does not have its audited full-write layout".into());
    }
    let guest_range = checked_range(
        address(lo, hi & 0xff) << 8,
        VOLUME_BYTES,
        u64::from(guest.base_align),
    )?;
    Ok(ImageView {
        srt_offset: VOLUME_SRT_OFFSET,
        guest_range,
        extent: VOLUME_EXTENT,
        format: VOLUME_FORMAT,
        raw,
        guest,
        linear,
    })
}

fn buffer_output(srt: &[u8]) -> Result<Range<u64>, String> {
    let [lo, hi, count, control] = dwords(&srt[RECORD_SRT_OFFSET..]);
    if hi >> 16 != OUTPUT_RECORD_BYTES as u32
        || count != OUTPUT_RECORDS
        || control != OUTPUT_RECORD_CONTROL
    {
        return Err("scene record output V# differs from the captured half4 buffer".into());
    }
    checked_range(
        address(lo, hi & 0xffff),
        OUTPUT_RECORD_BYTES as u64 * u64::from(count),
        8,
    )
}

fn disjoint(ranges: &[&Range<u64>]) -> Result<(), String> {
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|other| overlap(range, other)) {
            return Err("scene record input, descriptor, or output ranges alias".into());
        }
    }
    Ok(())
}

fn snapshot(
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    range: &Range<u64>,
) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; (range.end - range.start) as usize];
    read(range.start, &mut bytes)?;
    Ok(bytes)
}

fn record_input_bounds(records: &[u8]) -> Result<(usize, Option<u32>), String> {
    let mut required_records = 0;
    let mut highest_color = None;
    for record in records.chunks_exact(RECORD_STRIDE) {
        let [first, second] = dwords(&record[0x10..]);
        let highest = first.max(second);
        if highest >= COEFFICIENT_COUNT {
            return Err("scene record coefficient index lies outside the captured table".into());
        }
        // The original shader tests this sentinel before the shared V# load.
        let [color] = dwords(&record[0x1c..]);
        if color != u32::MAX {
            highest_color = highest_color.max(Some(color));
        }
        required_records = required_records.max(highest + 1);
    }
    Ok((
        required_records as usize * COEFFICIENT_STRIDE,
        highest_color,
    ))
}

fn shared_color_snapshot(
    request: &Request,
    highest_color: u32,
    live_ranges: &[&Range<u64>],
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<SharedColor, String> {
    if highest_color >= SHARED_COLOR_COUNT {
        return Err("scene record shared color index lies outside the captured table".into());
    }
    let base = address(request.user_data[0], request.user_data[1]);
    let root = checked_range(base, SHARED_COLOR_OFFSET as u64 + 16, 8)?;
    let descriptor_range = base + SHARED_COLOR_OFFSET as u64..root.end;
    let mut ranges = live_ranges.to_vec();
    ranges.push(&descriptor_range);
    disjoint(&ranges)?;
    let descriptor = dwords(&snapshot(read, &descriptor_range)?);
    let table = buffer_range(descriptor, 4, SHARED_COLOR_COUNT)
        .map_err(|err| format!("scene record shared color V#: {err}"))?;
    ranges.push(&table);
    disjoint(&ranges)?;
    let bytes = snapshot(read, &table)?;
    Ok(SharedColor { descriptor, bytes })
}

fn volume_record_count(scalars: &[u8], descriptor: [u32; 4]) -> Result<u32, String> {
    let count = descriptor[2];
    // The loop reads one strided scalar row per record and packs results into
    // two VGPRs, selected by index >> 5. The scalar block is the tighter bound.
    if count > VOLUME_MAX_SCALAR_ROWS.min(2 * u32::BITS)
        || (count == 0 && descriptor != [0; 4])
        || dwords::<4>(&scalars[VOLUME_CONFIG_OFFSET..])
            != [0x4200_0000, 0x4380_0000, (count as f32).to_bits(), 0]
    {
        return Err("scene record volume grid or scalar loop count differs from capture".into());
    }
    Ok(count)
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<(Views, Inputs), String> {
    let program = program(request, shader)?;
    let root = checked_range(
        address(request.user_data[2], request.user_data[3]),
        SRT_BYTES as u64,
        8,
    )?;
    exact_span(srt, &root)?;

    match program {
        Program::Volume => {
            let view = volume_view(srt.bytes)?;
            let global = address(request.user_data[0], request.user_data[1]);
            checked_range(global, GLOBAL_POINTER_OFFSET as u64 + 8, 8)?;
            let pointer = checked_range(global + GLOBAL_POINTER_OFFSET as u64, 8, 8)?;
            disjoint(&[&root, &pointer, &view.guest_range])?;
            let [lo, hi] = dwords(&snapshot(&mut read, &pointer)?);
            let scalars = checked_range(address(lo, hi), VOLUME_SCALAR_BYTES as u64, 4)?;
            disjoint(&[&scalars, &root, &pointer, &view.guest_range])?;
            let scalar_bytes = snapshot(&mut read, &scalars)?;
            let descriptor = dwords::<4>(srt.bytes);
            let count = volume_record_count(&scalar_bytes, descriptor)?;
            let records = match count {
                // The zero count skips record loads and reaches both image stores.
                0 => None,
                _ => {
                    let records = buffer_range(descriptor, 136, count)?;
                    disjoint(&[&records, &scalars, &root, &pointer, &view.guest_range])?;
                    Some(snapshot(&mut read, &records)?)
                }
            };
            Ok((
                Views {
                    output: view.guest_range.clone(),
                    requires_before: false,
                    srt_offset: VOLUME_SRT_OFFSET,
                    image: Some(view),
                },
                Inputs::Volume {
                    records,
                    scalars: scalar_bytes,
                },
            ))
        }
        Program::Records { count } => {
            let record_range = buffer_range(dwords(srt.bytes), RECORD_STRIDE, count)?;
            let coefficients = buffer_range(
                dwords(&srt.bytes[0x10..]),
                COEFFICIENT_STRIDE,
                COEFFICIENT_COUNT,
            )?;
            let capacity = buffer_output(srt.bytes)?;
            let live_ranges = [&root, &record_range, &coefficients, &capacity];
            disjoint(&live_ranges)?;
            let records = snapshot(&mut read, &record_range)?;
            let (required, highest_color) = record_input_bounds(&records)?;
            let shared_color = highest_color
                .map(|index| shared_color_snapshot(request, index, &live_ranges, &mut read))
                .transpose()?;
            // The ordered upload covers the reachable prefix of the V#.
            let coefficients = snapshot(
                &mut read,
                &(coefficients.start..coefficients.start + required as u64),
            )?;
            // Each active lane emits exactly two half4 records at 2*i and 2*i+1.
            let output =
                capacity.start..capacity.start + u64::from(count) * 2 * OUTPUT_RECORD_BYTES as u64;
            Ok((
                Views {
                    output,
                    requires_before: false,
                    srt_offset: RECORD_SRT_OFFSET,
                    image: None,
                },
                Inputs::Records {
                    records,
                    coefficients,
                    shared_color,
                    count,
                },
            ))
        }
    }
}

/// `read` must return immutable snapshots of the exact ordered read ranges.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, read)?.0)
}

/// Executes an authenticated dispatch from ordered snapshots, returning its exact write range.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    before: Option<GuestSpan<'_>>,
) -> Result<Output, String> {
    if before.is_some() {
        return Err("scene record dispatch requires no destination snapshot".into());
    }
    let (views, inputs) = plan(request, shader, srt, read)?;
    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let lowered = rdna2::lower(&original)?;
    rdna2::verify(&original, &lowered)?;
    let expected = match inputs {
        Inputs::Volume { .. } => (816, 57, 5, 125),
        Inputs::Records { .. } => (348, 41, 2, 42),
    };
    if (
        lowered.code.len(),
        lowered.vgprs,
        lowered.branches,
        lowered.mads,
    ) != expected
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("scene record lowering differs from the audited GFX1036 program".into());
    }
    gfx::raphael_ring(device, IpType::Compute)?;

    let mut root: [u8; SRT_BYTES] = srt.bytes.try_into().unwrap();
    match inputs {
        Inputs::Volume { records, scalars } => {
            let view = views.image.ok_or("validated scene volume view missing")?;
            let records = records
                .as_deref()
                .map(|bytes| stage(device, bytes, 4))
                .transpose()?;
            let scalars = stage(device, &scalars, 4)?;
            let mut global = [0; GLOBAL_POINTER_OFFSET + 8];
            put_words(
                &mut global[GLOBAL_POINTER_OFFSET..],
                &address_words(scalars.va),
            );
            let global = stage(device, &global, 8)?;
            if let Some(records) = &records {
                put_words(
                    &mut root[..0x10],
                    &rebase_vsharp(dwords(srt.bytes), records.va),
                );
            }
            let mut images = bind_images(device, std::slice::from_ref(&view), &mut root, None)?;
            let root = stage(device, &root, 8)?;
            let users = [address_words(global.va), address_words(root.va)].concat();
            let mut buffers = vec![&global, &root, &scalars, &images[0].buffer];
            buffers.extend(records.iter());
            submit(device, request, &lowered, users, &buffers)?;
            let output = download_outputs(&mut images, &[view])?
                .pop()
                .ok_or("missing scene volume output")?;
            if records.is_none() && output.guest_bytes.iter().any(|&byte| byte != 0) {
                return Err(
                    "native scene volume with no records must write all zero texels".into(),
                );
            }
            Ok(output)
        }
        Inputs::Records {
            records,
            mut coefficients,
            shared_color,
            count,
        } => {
            let records = stage(device, &records, 4)?;
            // Keep the captured descriptor capacity with zeroed unreachable records.
            coefficients.resize(COEFFICIENT_COUNT as usize * COEFFICIENT_STRIDE, 0);
            let coefficients = stage(device, &coefficients, 4)?;
            let capacity = OUTPUT_RECORDS as usize * OUTPUT_RECORD_BYTES;
            let mut output = device.alloc((capacity + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
            checked_range(output.va, output.size, 8)?;
            let target = output.va + GUARD_BYTES as u64;
            output.try_bytes()?.fill(POISON);
            for (offset, base) in [
                (0, records.va),
                (0x10, coefficients.va),
                (RECORD_SRT_OFFSET, target),
            ] {
                put_words(
                    &mut root[offset..offset + 16],
                    &rebase_vsharp(dwords(&srt.bytes[offset..]), base),
                );
            }
            let root = stage(device, &root, 8)?;
            let [root_lo, root_hi] = address_words(root.va);
            let shared_color = shared_color
                .map(|color| -> Result<_, String> {
                    let table = stage(device, &color.bytes, 4)?;
                    let mut shared = [0; SHARED_COLOR_OFFSET + 16];
                    put_words(
                        &mut shared[SHARED_COLOR_OFFSET..],
                        &rebase_vsharp(color.descriptor, table.va),
                    );
                    let shared = stage(device, &shared, 8)?;
                    Ok((shared, table))
                })
                .transpose()?;
            let mut buffers = vec![&root, &records, &coefficients, &output];
            let mut shared_user_data = [0; 2];
            if let Some((shared, table)) = &shared_color {
                shared_user_data = address_words(shared.va);
                buffers.extend([shared, table]);
            }
            let [shared_lo, shared_hi] = shared_user_data;
            submit(
                device,
                request,
                &lowered,
                vec![shared_lo, shared_hi, root_lo, root_hi, count],
                &buffers,
            )?;
            let data = output.try_bytes()?;
            let end = GUARD_BYTES + (views.output.end - views.output.start) as usize;
            if data[..GUARD_BYTES]
                .iter()
                .chain(&data[end..])
                .any(|&byte| byte != POISON)
            {
                return Err(
                    "native scene record dispatch touched an inactive record or guard".into(),
                );
            }
            Ok(Output {
                guest_va: views.output.start,
                guest_bytes: data[GUARD_BYTES..end].to_vec(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_output_layout_matches_capture() {
        let mut srt = [0; SRT_BYTES];
        let words = [
            0x10de_a1a0,
            0xc140_0000,
            0x0007_c007,
            0xa050_0204,
            63,
            0x0070_0000,
            0,
            0,
        ];
        put_words(&mut srt[VOLUME_SRT_OFFSET..], &words);
        let view = volume_view(&srt).unwrap();
        assert_eq!(view.guest_range, 0x10dea1a000..0x10dea5a000);
        assert_eq!(view.linear.total_size, 32 * 64 * 256);
        srt[SRT_BYTES - 1] = 1;
        assert!(volume_view(&srt).is_err());
    }

    #[test]
    fn volume_runtime_record_count_fits_scalar_table() {
        let mut scalars = vec![0; VOLUME_SCALAR_BYTES];
        let config = &mut scalars[VOLUME_CONFIG_OFFSET..][..16];
        put_words(config, &[0x4200_0000, 0x4380_0000, 0, 0]);
        assert_eq!(volume_record_count(&scalars, [0; 4]).unwrap(), 0);
        assert!(volume_record_count(&scalars, [1, 0, 0, 0]).is_err());
        for count in [7, 8, 34, 38, 39] {
            put_words(
                &mut scalars[VOLUME_CONFIG_OFFSET..],
                &[0x4200_0000, 0x4380_0000, (count as f32).to_bits(), 0],
            );
            let result = volume_record_count(&scalars, [1, 136 << 16, count, 0x5204]);
            assert_eq!(result.ok(), (count <= 38).then_some(count));
            assert!(volume_record_count(&scalars, [1, 136 << 16, count - 1, 0x5204]).is_err());
        }
    }

    #[test]
    fn formatted_records_bound_dynamic_reads() {
        let mut records = [0; 2 * RECORD_STRIDE];
        put_words(&mut records[0x10..RECORD_STRIDE], &[9, 21, 0, u32::MAX, 0]);
        put_words(
            &mut records[RECORD_STRIDE + 0x10..],
            &[10, 0, 0, u32::MAX, 0],
        );
        assert_eq!(record_input_bounds(&records).unwrap(), (704, None));
        records[RECORD_STRIDE + 0x10] = 127;
        assert_eq!(record_input_bounds(&records).unwrap(), (4096, None));
        records[RECORD_STRIDE + 0x10] = 128;
        assert!(record_input_bounds(&records).is_err());
        records[RECORD_STRIDE + 0x10] = 127;
        put_words(&mut records[0x1c..], &[0]);
        assert_eq!(record_input_bounds(&records).unwrap(), (4096, Some(0)));
        put_words(&mut records[RECORD_STRIDE + 0x1c..], &[SHARED_COLOR_COUNT]);
        assert_eq!(
            record_input_bounds(&records).unwrap(),
            (4096, Some(SHARED_COLOR_COUNT))
        );
    }
}
