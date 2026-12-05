//! The captured A214 10×32 by 32×3 projection over scalar R16_UINT views.

use super::{
    BufferFormat, address, execute_checked, overlaps, records_with_format, snapshot, window, words,
};
pub use super::{Request, SCALAR_BYTES, SRT_BYTES, Views};
use crate::amdgpu::Device;
use crate::guest_buffer_dispatch::lower_exact;
use crate::guest_resources::GuestSpan;
use sha2::{Digest, Sha256};

pub const SHADER_DWORDS: usize = 1360;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;

const SHA256: [u8; 32] = [
    0x72, 0xa5, 0x34, 0x54, 0x26, 0x71, 0x38, 0xc6, 0x9b, 0x6b, 0x61, 0x28, 0x0d, 0x0c, 0x43, 0xf6,
    0x0e, 0x49, 0x14, 0x0f, 0xd4, 0x26, 0xe9, 0x8f, 0xa3, 0x94, 0x50, 0x31, 0x5a, 0x15, 0xac, 0x64,
];
const ROWS: u32 = 10;
const INNER: u32 = 32;
const COLS: u32 = 3;
const ARENA_RECORDS: u32 = 0xc0_0000;
const WEIGHT_RECORDS: u32 = 0x3_8d60;
const LIVE_WEIGHT_RECORDS: u32 = 0x3_8d80;
const SMALL_ASSET_WEIGHTS: [(u32, u32); 11] = [
    (10, 0x45d8),
    (10, 0x48dd),
    (15, 0x4be2),
    (15, 0x4ee7),
    (19, 0x51ec),
    (15, 0x54f1),
    (18, 0x57f6),
    (17, 0x5afb),
    (21, 0x5e00),
    (30, 0x6105),
    (30, 0x640a),
];
const LIVE_WEIGHTS: [(u32, u32); 11] = [
    (9, 0x45da),
    (10, 0x48df),
    (13, 0x4be4),
    (15, 0x4ee9),
    (18, 0x51ee),
    (18, 0x54f3),
    (20, 0x57f8),
    (18, 0x5afd),
    (24, 0x5e02),
    (27, 0x6107),
    (28, 0x640c),
];
const CAPTURED_OFFSET: u64 = 0x4c0;
const FORMAT: BufferFormat = BufferFormat::ScalarU16;

fn plan(request: &Request, srt: GuestSpan<'_>, scalars: GuestSpan<'_>) -> Result<Views, String> {
    if request.groups != [1, 1, 1]
        || request.threads != [8, 8, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00e5, 0x0004_0984, 0]
    {
        return Err(
            "packed grid scalar projection launch differs from the captured wave64 profile".into(),
        );
    }
    let [lo, hi, ..] = request.user_data;
    let root = window(address(lo, hi), SRT_BYTES as u64)?;
    snapshot(srt, &root)?;
    let a_descriptor = words::<4>(srt.bytes);
    let b_descriptor = words::<4>(&srt.bytes[0x10..]);
    let o_descriptor = words::<4>(&srt.bytes[0x20..]);
    let [lo, hi] = words(&srt.bytes[0x30..]);
    let scalar_range = window(address(lo, hi), SCALAR_BYTES as u64)?;
    snapshot(scalars, &scalar_range)?;
    let [o_bias, a_bias, b_bias, reserved, m, k, n, tile] = words(scalars.bytes);
    let archived = b_descriptor[2] == WEIGHT_RECORDS && (m, b_bias) == (ROWS, 0x45d8);
    let measured_shape = match b_descriptor[2] {
        WEIGHT_RECORDS => SMALL_ASSET_WEIGHTS.contains(&(m, b_bias)),
        LIVE_WEIGHT_RECORDS => LIVE_WEIGHTS.contains(&(m, b_bias)),
        _ => false,
    };
    if a_descriptor != o_descriptor
        || a_descriptor[2] != ARENA_RECORDS
        || [reserved, k, n, tile] != [0, INNER, COLS, 0]
        || !measured_shape
    {
        return Err(
            "packed grid scalar projection descriptors or matrix shape differ from the capture"
                .into(),
        );
    }
    let a = records_with_format(a_descriptor, a_bias, m * k, FORMAT)?;
    // The inner tile loads four scalar columns together. Its unused fourth
    // column still reads one half past the final three-element weight row.
    let b = records_with_format(b_descriptor, b_bias, k * n + 1, FORMAT)?;
    let o = records_with_format(o_descriptor, o_bias, m * n, FORMAT)?;
    if (archived && a.start.checked_sub(o.start) != Some(CAPTURED_OFFSET))
        || overlaps(&a, &o)
        || overlaps(&a, &b)
        || overlaps(&o, &b)
    {
        return Err("packed grid scalar projection requires disjoint matrix windows".into());
    }
    if overlaps(&root, &scalar_range)
        || [&a, &b, &o]
            .into_iter()
            .any(|payload| overlaps(payload, &root) || overlaps(payload, &scalar_range))
    {
        return Err("packed grid scalar projection buffers alias scalar bindings".into());
    }
    Ok(Views {
        inputs: vec![a, b, o.clone()],
        output: o,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if shader.len() != SHADER_BYTES || Sha256::digest(shader).as_slice() != SHA256 {
        return Err("packed grid scalar projection shader differs from the audited capture".into());
    }
    plan(request, srt, scalars)
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    inputs: &[GuestSpan<'_>],
) -> Result<Vec<u8>, String> {
    let views = validate(request, shader, srt, scalars)?;
    let lowered = lower_exact(shader, 150)?;
    if lowered.code.len() != 1376 || lowered.branches != 54 {
        return Err(
            "packed grid scalar projection lowering differs from the audited GFX1036 program"
                .into(),
        );
    }
    execute_checked(device, request, &lowered, scalars, &views, inputs, FORMAT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_resources::Access;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn read(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn weight_view_keeps_the_read_halo_and_output_is_exactly_thirty_halves() {
        let request = Request {
            groups: [1, 1, 1],
            threads: [8, 8, 1],
            initiator: 0x41,
            rsrc1: 0x402c_00e5,
            rsrc2: 0x0004_0984,
            rsrc3: 0,
            user_data: [0x4c85_f068, 0x10, 0, 0, 0, 0],
        };
        let arena = [0x98d5_0000, 0x0002_00fb, ARENA_RECORDS, 0x0000_b204];
        let weights = [0x27f8_0000, 0x0002_0805, WEIGHT_RECORDS, 0x0000_b204];
        let srt_data = bytes(&[arena.as_slice(), &weights, &arena, &[0x4c85_f0a0, 0x10]].concat());
        let srt = read(0x10_4c85_f068, &srt_data);
        let shape = [0, 0x4c, 0x45d8, 0, 10, 32, 3, 0];
        let scalars = bytes(&shape);
        let result = plan(&request, srt, read(0x10_4c85_f0a0, &scalars)).unwrap();
        assert_eq!(
            result.inputs,
            [
                0xfb_98d5_04c0..0xfb_98d5_0740,
                0x805_27fc_5d80..0x805_27fc_5e42,
                0xfb_98d5_0000..0xfb_98d5_003c
            ]
        );
        assert_eq!(result.output, result.inputs[2]);
        for (field, tampered) in [(0, 0x4c), (4, 11), (5, 64), (6, 4), (7, 1)] {
            let mut bad = shape;
            bad[field] = tampered;
            assert!(plan(&request, srt, read(0x10_4c85_f0a0, &bytes(&bad))).is_err());
        }
    }
}
