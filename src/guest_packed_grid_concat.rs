//! Native concatenation of the captured scalar R16 and packed RGBA16 grid inputs.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_packed_grid_followup::exact;
use crate::guest_resources::GuestSpan;
use crate::{gfx, guest_buffer_dispatch, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub use crate::guest_worklist::Request;

pub const SHADER_DWORDS: usize = 512;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;
pub const VECTOR_SHADER_DWORDS: usize = 128;
const VECTOR_SHADER_BYTES: usize = VECTOR_SHADER_DWORDS * 4;
pub const SRT_BYTES: usize = 56;
pub const SCALAR_BYTES: usize = 36;

const SHA256: [u8; 32] = [
    0xff, 0x15, 0x88, 0x45, 0x8a, 0x18, 0xe4, 0x5a, 0xab, 0xb5, 0x08, 0x95, 0x22, 0x97, 0xdf, 0xb8,
    0xfe, 0x7f, 0xd3, 0x7f, 0x72, 0x6d, 0x20, 0x4f, 0xc9, 0x4d, 0x8b, 0xab, 0x3a, 0x12, 0x07, 0xf5,
];
const VECTOR_SHA256: [u8; 32] = [
    0x68, 0x70, 0x9f, 0x27, 0x66, 0xbe, 0xb9, 0x1a, 0x08, 0xcf, 0x0f, 0xe4, 0xe2, 0xda, 0x7d, 0x6c,
    0xc8, 0xf3, 0xcd, 0xbb, 0x07, 0x2a, 0xf1, 0xc3, 0x57, 0xf0, 0xe4, 0xed, 0x4d, 0x5d, 0x46, 0xff,
];
const R16_UINT: u32 = 0x0000_b204;
const RGBA16_UINT: u32 = 0x0004_5fac;
const ASSET_RECORDS: [u32; 2] = [0x0003_8d60, 0x0003_8d80];
const ARENA_RECORDS: u32 = 0x00c0_0000;
const VECTOR_ARENA_RECORDS: u32 = 0x0030_0000;
const VECTOR_WIDTHS: [(u32, u32); 7] = [
    (40, 56),
    (40, 48),
    (40, 36),
    (52, 48),
    (76, 60),
    (56, 96),
    (56, 120),
];
const MODE_ZERO: [u32; 6] = [1, 3, 1160, 3, 1, 0];
const LEFT_BYTES: usize = 6;
const RIGHT_BYTES: usize = 6960;
const OUTPUT_BYTES: usize = LEFT_BYTES + RIGHT_BYTES;

const PAGE: usize = 4096;
const ROOT_OFFSET: usize = 0x100;
const SCALAR_OFFSET: usize = 0x200;
const LEFT_OFFSET: usize = PAGE;
const RIGHT_OFFSET: usize = PAGE * 2;
const OUTPUT_OFFSET: usize = PAGE * 4;
const POISON: u8 = 0xa7;

#[derive(Debug, PartialEq, Eq)]
pub struct Views {
    /// The exact first and second inputs, in concatenation order.
    pub inputs: Vec<Range<u64>>,
    pub output: Range<u64>,
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn checked_range(base: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = base.checked_add(bytes).filter(|&end| end <= 1 << 48);
    match end {
        Some(end) if base >= PAGE as u64 && base.is_multiple_of(alignment) => Ok(base..end),
        _ => Err("packed-grid concat address or alignment is invalid".into()),
    }
}

fn descriptor(
    [lo, hi, capacity, flags]: [u32; 4],
    expected_capacities: &[u32],
) -> Result<Range<u64>, String> {
    if hi >> 16 != 2 || flags != R16_UINT || !expected_capacities.contains(&capacity) {
        return Err("packed-grid concat needs the captured unswizzled R16_UINT view".into());
    }
    checked_range(address([lo, hi & 0xffff]), u64::from(capacity) * 2, 2)
}

fn window(allocation: &Range<u64>, bias: u32, bytes: usize) -> Result<Range<u64>, String> {
    let start = allocation.start + u64::from(bias) * 16;
    let end = start + bytes as u64;
    if end > allocation.end {
        return Err("packed-grid concat exceeds its verified buffer view".into());
    }
    Ok(start..end)
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn checked_bindings(
    request: &Request,
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<[Range<u64>; 2], String> {
    let [lo, hi, ..] = request.user_data;
    let root = checked_range(address([lo, hi]), SRT_BYTES as u64, 8)?;
    exact(srt, &root)?;
    let scalar = checked_range(address(words(&srt.bytes[0x30..])), SCALAR_BYTES as u64, 4)?;
    exact(scalars, &scalar)?;
    Ok([root, scalar])
}

fn plan(request: &Request, srt: GuestSpan<'_>, scalars: GuestSpan<'_>) -> Result<Views, String> {
    if request.groups != [15, 1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_0101, 0x184, 0]
    {
        return Err("packed-grid concat launch differs from the captured wave64 profile".into());
    }
    let [root, scalar] = checked_bindings(request, srt, scalars)?;
    let [
        dst,
        left,
        right,
        rows_a,
        cols_a,
        rows_b,
        cols_b,
        split,
        mode,
    ] = words(scalars.bytes);
    if [rows_a, cols_a, rows_b, cols_b, split, mode] != MODE_ZERO {
        return Err(
            "packed-grid concat needs the captured flat split and exact input extents".into(),
        );
    }

    let asset = descriptor(words(srt.bytes), &ASSET_RECORDS)?;
    let arena_words = words(&srt.bytes[0x10..]);
    if arena_words != words(&srt.bytes[0x20..]) {
        return Err("packed-grid concat requires matching arena descriptors".into());
    }
    let arena = descriptor(arena_words, &[ARENA_RECORDS])?;
    let allocations = [&root, &scalar, &asset, &arena];
    for (i, range) in allocations.iter().enumerate() {
        if allocations[..i].iter().any(|other| overlap(range, other)) {
            return Err("packed-grid concat resource allocations overlap".into());
        }
    }

    // Original addressing is in halves, with each bias representing eight halves.
    // Mode zero copies the first three halves from thread zero. Threads 32..901
    // then copy all 3480 halves from the second input, appending after cell two.
    let left = window(&asset, left, LEFT_BYTES)?;
    let right = window(&arena, right, RIGHT_BYTES)?;
    let output = window(&arena, dst, OUTPUT_BYTES)?;
    if overlap(&right, &output) {
        return Err("packed-grid concat input and output windows overlap".into());
    }
    Ok(Views {
        inputs: vec![left, right],
        output,
    })
}

fn plan_vector(
    request: &Request,
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    if request.groups != [1; 3]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != [0x402c_00c0, 0x184, 0]
    {
        return Err("packed-grid vector concat differs from the captured one-wave launch".into());
    }
    let [root, scalar] = checked_bindings(request, srt, scalars)?;
    let [
        dst,
        left,
        right,
        rows_a,
        cols_a,
        rows_b,
        cols_b,
        split,
        mode,
    ] = words(scalars.bytes);
    if [rows_a, rows_b, split, mode] != [1, 1, 1, 1] || !VECTOR_WIDTHS.contains(&(cols_a, cols_b)) {
        return Err("packed-grid vector concat differs from the captured single-row splits".into());
    }
    let raw = words::<4>(srt.bytes);
    let [lo, hi, records, flags] = raw;
    if [hi >> 16, records, flags] != [8, VECTOR_ARENA_RECORDS, RGBA16_UINT]
        || raw != words(&srt.bytes[0x10..])
        || raw != words(&srt.bytes[0x20..])
    {
        return Err(
            "packed-grid vector concat requires three identical packed UINT16x4 views".into(),
        );
    }
    let arena = checked_range(address([lo, hi & 0xffff]), u64::from(records) * 8, 8)?;
    if overlap(&root, &scalar) || overlap(&root, &arena) || overlap(&scalar, &arena) {
        return Err("packed-grid vector concat resource allocations overlap".into());
    }

    // Lanes 0..31 copy four halves at a time from A, and lanes 32..63 do the
    // same for B. The captured widths are multiples of four and all fit their
    // half of the wave. TGID_Y is zero, so B starts at exactly A's end.
    let left = window(&arena, left, cols_a as usize * 2)?;
    let right = window(&arena, right, cols_b as usize * 2)?;
    let output = window(&arena, dst, (cols_a + cols_b) as usize * 2)?;
    if overlap(&left, &right) || overlap(&left, &output) || overlap(&right, &output) {
        return Err("packed-grid vector concat input and output windows overlap".into());
    }
    Ok(Views {
        inputs: vec![left, right],
        output,
    })
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
) -> Result<Views, String> {
    let digest = Sha256::digest(shader);
    match shader.len() {
        SHADER_BYTES if digest.as_slice() == SHA256 => plan(request, srt, scalars),
        VECTOR_SHADER_BYTES if digest.as_slice() == VECTOR_SHA256 => {
            plan_vector(request, srt, scalars)
        }
        _ => Err("packed-grid concat shader differs from the audited originals".into()),
    }
}

fn write_words(storage: &mut [u8], offset: usize, words: &[u32]) {
    for (slot, word) in storage[offset..].chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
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
    let [left, right] = inputs else {
        return Err("packed-grid concat needs both exact ordered inputs".into());
    };
    exact(*left, &views.inputs[0])?;
    exact(*right, &views.inputs[1])?;
    let (stride, format, vgprs) = if shader.len() == VECTOR_SHADER_BYTES {
        (8, RGBA16_UINT, 3)
    } else {
        (2, R16_UINT, 8)
    };
    let lowered = guest_buffer_dispatch::lower_exact(shader, vgprs)?;
    let [left_bytes, right_bytes] = [left.bytes.len(), right.bytes.len()];
    let output_bytes = (views.output.end - views.output.start) as usize;
    let output_end = OUTPUT_OFFSET + output_bytes;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut packed = device.alloc((output_end + PAGE) as u64, DOMAIN_GTT)?;
    checked_range(packed.va, packed.size, 8)?;
    let native_va = packed.va;
    let mut staged = vec![POISON; output_end + PAGE];
    staged[LEFT_OFFSET..LEFT_OFFSET + left_bytes].copy_from_slice(left.bytes);
    staged[RIGHT_OFFSET..RIGHT_OFFSET + right_bytes].copy_from_slice(right.bytes);
    staged[SCALAR_OFFSET..SCALAR_OFFSET + SCALAR_BYTES].copy_from_slice(scalars.bytes);
    staged[SCALAR_OFFSET..SCALAR_OFFSET + 12].fill(0);
    for (i, (offset, bytes)) in [
        (LEFT_OFFSET, left_bytes),
        (RIGHT_OFFSET, right_bytes),
        (OUTPUT_OFFSET, output_bytes),
    ]
    .into_iter()
    .enumerate()
    {
        let va = native_va + offset as u64;
        write_words(
            &mut staged,
            ROOT_OFFSET + 16 * i,
            &[
                va as u32,
                (va >> 32) as u32 | stride << 16,
                bytes as u32 / stride,
                format,
            ],
        );
    }
    let scalar_va = native_va + SCALAR_OFFSET as u64;
    write_words(
        &mut staged,
        ROOT_OFFSET + 0x30,
        &[scalar_va as u32, (scalar_va >> 32) as u32],
    );
    let mapped = packed.try_bytes()?;
    mapped.fill(POISON);
    mapped[..staged.len()].copy_from_slice(&staged);

    let mut code = device.alloc((lowered.code.len() * 4) as u64, DOMAIN_GTT)?;
    checked_range(code.va, code.size, 256)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let root_va = native_va + ROOT_OFFSET as u64;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1,
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root_va as u32, (root_va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &packed],
        Duration::from_secs(2),
    );
    if context.query_reset_flags()? != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("native packed-grid concat did not complete cleanly".into());
    }
    let result = packed.try_bytes()?;
    if result[..OUTPUT_OFFSET] != staged[..OUTPUT_OFFSET]
        || result[output_end..].iter().any(|&byte| byte != POISON)
    {
        return Err("native packed-grid concat changed an input, descriptor or guard".into());
    }
    let output = &result[OUTPUT_OFFSET..output_end];
    let (actual_left, actual_right) = output.split_at(left_bytes);
    if actual_left != left.bytes || actual_right != right.bytes {
        return Err("native packed-grid concat differs from the exact source bytes".into());
    }
    Ok(output.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_resources::Access;

    #[test]
    fn plans_the_measured_larger_live_asset() {
        let mut root = [0; SRT_BYTES];
        write_words(
            &mut root,
            0,
            &[
                0x5480_0000,
                0x0002_0800,
                0x38d80,
                R16_UINT,
                0x98d5_0000,
                0x0002_00fb,
                ARENA_RECORDS,
                R16_UINT,
                0x98d5_0000,
                0x0002_00fb,
                ARENA_RECORDS,
                R16_UINT,
                0x4b8d_9660,
                0x10,
            ],
        );
        let mut scalar = [0; SCALAR_BYTES];
        write_words(&mut scalar, 0, &[0x9b3, 0x706d, 0x7ff]);
        write_words(&mut scalar, 12, &MODE_ZERO);
        let request = Request {
            groups: [15, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0101,
            rsrc2: 0x184,
            rsrc3: 0,
            user_data: [0x4b8d_9628, 0x10, 0, 0, 0, 0],
        };
        let srt = GuestSpan {
            guest_va: 0x104b_8d9628,
            bytes: &root,
            access: Access::ReadOnly,
        };
        let scalars = GuestSpan {
            guest_va: 0x104b_8d9660,
            bytes: &scalar,
            access: Access::ReadOnly,
        };
        let views = plan(&request, srt, scalars).unwrap();
        assert_eq!(
            views.inputs,
            [0x800_548706d0..0x800_548706d6, 0xfb98_d57ff0..0xfb98_d59b20]
        );
        assert_eq!(views.output, 0xfb98_d59b30..0xfb98_d5b666);

        let mut unmeasured = root;
        write_words(&mut unmeasured, 8, &[0x38d81]);
        assert!(
            plan(
                &request,
                GuestSpan {
                    bytes: &unmeasured,
                    ..srt
                },
                scalars
            )
            .is_err()
        );
    }

    #[test]
    fn plan_accepts_captured_extents_and_rejects_overlapping_output() {
        const ASSET: u64 = 0x8052_7f80_000;
        const ARENA: u64 = 0xfb98_d50000;
        let request = Request {
            groups: [15, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0101,
            rsrc2: 0x184,
            rsrc3: 0,
            user_data: [0x4c85_8a18, 0x10, 0, 0, 0, 0],
        };
        let root_va = 0x104c_858a18;
        let scalar_va = 0x104c_858a50;
        let mut root = [0; SRT_BYTES];
        write_words(&mut root, 0, &[0x27f8_0000, 0x0002_0805, 0x38d60, R16_UINT]);
        let arena = [0x98d5_0000, 0x0002_00fb, ARENA_RECORDS, R16_UINT];
        write_words(&mut root, 0x10, &arena);
        write_words(&mut root, 0x20, &arena);
        write_words(
            &mut root,
            0x30,
            &[scalar_va as u32, (scalar_va >> 32) as u32],
        );
        let mut scalar = [0; SCALAR_BYTES];
        write_words(&mut scalar, 0, &[0x24b, 0x7069, 0x97]);
        write_words(&mut scalar, 12, &MODE_ZERO);
        let srt = GuestSpan {
            guest_va: root_va,
            bytes: &root,
            access: Access::ReadOnly,
        };
        let params = GuestSpan {
            guest_va: scalar_va,
            bytes: &scalar,
            access: Access::ReadOnly,
        };
        let views = plan(&request, srt, params).unwrap();
        assert_eq!(
            views.inputs,
            [
                ASSET + 0x70690..ASSET + 0x70696,
                ARENA + 0x970..ARENA + 0x24a0
            ]
        );
        assert_eq!(views.output, ARENA + 0x24b0..ARENA + 0x3fe6);
        let mut overlapping = scalar;
        write_words(&mut overlapping, 0, &[0x249]);
        assert!(
            plan(
                &request,
                srt,
                GuestSpan {
                    bytes: &overlapping,
                    ..params
                }
            )
            .is_err()
        );
        let mut different_mode = scalar;
        write_words(&mut different_mode, 0x20, &[1]);
        assert!(
            plan(
                &request,
                srt,
                GuestSpan {
                    bytes: &different_mode,
                    ..params
                }
            )
            .is_err()
        );
    }
}
