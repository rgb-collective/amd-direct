//! The captured single-wave 77BF packed-half projection.

use super::{BufferFormat, address, execute_checked, overlaps, records, snapshot, window, words};
pub use super::{Request, SCALAR_BYTES, SRT_BYTES, Views};
use crate::amdgpu::Device;
use crate::guest_buffer_dispatch::lower_exact;
use crate::guest_resources::GuestSpan;
use sha2::{Digest, Sha256};

pub const SHADER_DWORDS: usize = 1072;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;

const SHA256: [u8; 32] = [
    0x8c, 0x25, 0x31, 0xa9, 0xb9, 0xa8, 0x84, 0x53, 0x80, 0xd3, 0x48, 0xa2, 0x0a, 0x45, 0xd9, 0x1f,
    0xa8, 0x8f, 0xa5, 0x8b, 0x91, 0x1e, 0xa3, 0x14, 0xbf, 0x52, 0xbc, 0xe2, 0xbb, 0x49, 0x13, 0x96,
];
const ROWS: u32 = 10;
const INNER: u32 = 32;
const COLS: u32 = 32;
const ARENA_RECORDS: u32 = 0x30_0000;
const WEIGHT_RECORDS: u32 = 0xe358;
const LIVE_WEIGHT_RECORDS: u32 = 0xe360;
const SMALL_ASSET_WEIGHTS: [(u32, u32); 11] = [
    (10, 0x42e0),
    (10, 0x45e5),
    (15, 0x48ea),
    (15, 0x4bef),
    (19, 0x4ef4),
    (15, 0x51f9),
    (18, 0x54fe),
    (17, 0x5803),
    (21, 0x5b08),
    (30, 0x5e0d),
    (30, 0x6112),
];
const LIVE_WEIGHTS: [(u32, u32); 11] = [
    (9, 0x42e2),
    (10, 0x45e7),
    (13, 0x48ec),
    (15, 0x4bf1),
    (18, 0x4ef6),
    (18, 0x51fb),
    (20, 0x5500),
    (18, 0x5805),
    (24, 0x5b0a),
    (27, 0x5e0f),
    (28, 0x6114),
];
const SOURCE_SLOT_BYTES: u64 = 50 * 32 * 2;

fn plan(request: &Request, srt: GuestSpan<'_>, scalars: GuestSpan<'_>) -> Result<Views, String> {
    if request.groups != [1, 1, 1]
        || request.threads != [8, 8, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00a5, 0x0004_0984, 0]
    {
        return Err(
            "packed grid small projection launch differs from the captured wave64 profile".into(),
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
    let archived = b_descriptor[2] == WEIGHT_RECORDS && (m, b_bias) == (ROWS, 0x42e0);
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
            "packed grid small projection descriptors or matrix shape differ from the capture"
                .into(),
        );
    }
    // The archived A occupies a prefix of a 50x32 producer slot. The newer
    // gather producers write the exact M rows the shader reads.
    let a = records(a_descriptor, a_bias, m * (k / 4))?;
    let b = records(b_descriptor, b_bias, k * (n / 4))?;
    let o = records(o_descriptor, o_bias, m * (n / 4))?;
    if (archived && o.start.checked_sub(a.start) != Some(SOURCE_SLOT_BYTES))
        || overlaps(&a, &o)
        || overlaps(&a, &b)
        || overlaps(&o, &b)
    {
        return Err("packed grid small projection requires disjoint matrix windows".into());
    }
    if overlaps(&root, &scalar_range)
        || [&a, &b, &o]
            .into_iter()
            .any(|payload| overlaps(payload, &root) || overlaps(payload, &scalar_range))
    {
        return Err("packed grid small projection buffers alias scalar bindings".into());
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
        return Err("packed grid small projection shader differs from the audited capture".into());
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
    let lowered = lower_exact(shader, 151)?;
    if lowered.code.len() != 1088 || lowered.branches != 14 {
        return Err(
            "packed grid small projection lowering differs from the audited GFX1036 program".into(),
        );
    }
    execute_checked(
        device,
        request,
        &lowered,
        scalars,
        &views,
        inputs,
        BufferFormat::PackedU16,
    )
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
    fn projection_returns_only_the_readable_prefix_and_ordered_output() {
        let request = Request {
            groups: [1, 1, 1],
            threads: [8, 8, 1],
            initiator: 0x41,
            rsrc1: 0x402c_00a5,
            rsrc2: 0x0004_0984,
            rsrc3: 0,
            user_data: [0x4b33_3ee8, 0x10, 0, 0, 0, 0],
        };
        let arena = [0x98d5_0000, 0x0008_00fb, ARENA_RECORDS, 0x0004_5fac];
        let weights = [0x27f8_0000, 0x0008_0805, WEIGHT_RECORDS, 0x0004_5fac];
        let srt_bytes = bytes(&[arena.as_slice(), &weights, &arena, &[0x4b33_3f20, 0x10]].concat());
        let srt = read(0x10_4b33_3ee8, &srt_bytes);
        let shape = [0x114, 0x4c, 0x42e0, 0, 10, 32, 32, 0];
        let scalars = bytes(&shape);
        let result = plan(&request, srt, read(0x10_4b33_3f20, &scalars)).unwrap();
        assert_eq!(
            result.inputs,
            [
                0xfb_98d5_04c0..0xfb_98d5_0740,
                0x805_27fc_2e00..0x805_27fc_3600,
                0xfb_98d5_1140..0xfb_98d5_13c0
            ]
        );
        assert_eq!(result.output, result.inputs[2]);
        for (field, tampered) in [(0, 0x4c), (4, 11), (5, 64), (7, 1)] {
            let mut bad = shape;
            bad[field] = tampered;
            assert!(plan(&request, srt, read(0x10_4b33_3f20, &bytes(&bad))).is_err());
        }
    }
}
