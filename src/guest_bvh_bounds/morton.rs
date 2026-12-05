//! Ordered D53E triangle-to-Morton record pass using the original BVH callables.

use super::{
    Callables, Captures, NativePlan, OUTPUT_BYTES as BOUNDS_BYTES, Request, bounds, check_span,
    digest, lower, pointer, read_bytes, snapshot, snapshot_geometry, word,
};
use crate::{
    amdgpu::{Context, Device},
    guest_cull::windows::Span,
};

pub const SHADER_DWORDS: usize = 280;
pub const RECORD_BYTES: usize = 16;
pub const MAX_WORK_TRIANGLES: u32 = 42_857;

const CALLER_RETAIL_DWORDS: usize = 261;
const SOURCE_SHA: &str = "5b071533596ca5fda296eff09f6e7ae000641d367633d586bb4307c61897eb25";
const NATIVE_SHA: &str = "5c47eaccb47fd210daaf391a1b3bee686aa171c976263f663cf905af51d4436b";
const WORK_BYTES: usize = 0x118;
const MORTON_WORD_MASK: u32 = 0x3fff_ffff;

pub struct Plan {
    native: NativePlan,
}

impl Plan {
    pub fn output_guest_va(&self) -> u64 {
        self.native.output.address
    }

    pub fn output_bytes(&self) -> usize {
        self.native.output.bytes as usize
    }
}

fn validate_bounds(before: &[u8; BOUNDS_BYTES]) -> Result<(), String> {
    let values = bounds(before);
    for axis in 0..3 {
        let min = values[axis];
        let max = values[axis + 3];
        let width = max - min;
        // The original normalizes by reciprocal extent. The native witness covers positive
        // extents with finite arithmetic. Degenerate axes still need a separate native proof.
        let scale = f32::from_bits(0x48ff_fff0) / width;
        if !width.is_finite() || width <= 0.0 || !scale.is_finite() {
            return Err(
                "D53E requires finite positive axis extents with finite normalization".into(),
            );
        }
        if min.abs().max(max.abs()) > f32::MAX / 4.0 {
            return Err("D53E bounds exceed the finite centroid arithmetic range".into());
        }
    }
    Ok(())
}

/// Captures original code, retired B87F bounds, ordered geometry and the exact writable slice.
/// The caller must prove the work record and its output allocation belong to the same generation.
pub fn prepare(
    request: &Request,
    caller: &[u32],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    let users = request.user_data;
    let first = users[12];
    let count = users[13];
    if count == 0
        || count > super::MAX_TRIANGLES
        || first
            .checked_add(count)
            .is_none_or(|end| end > MAX_WORK_TRIANGLES)
        || request.groups != [count.div_ceil(64), 1, 1]
        || request.threads != [64, 1, 1]
        || request.rsrc != [0x402c_0288, 0x9c, 0]
        || request.initiator != 0x41
        || users[10] != 64
    {
        return Err("D53E launch differs from the checked profile".into());
    }
    if caller.len() != SHADER_DWORDS || digest(caller) != SOURCE_SHA {
        return Err("D53E original caller differs from the verified program".into());
    }
    let caller = lower(
        &caller[..CALLER_RETAIL_DWORDS],
        false,
        [277, 35, 0, 2],
        NATIVE_SHA,
    )?;
    let work = pointer(users[8], users[9]);
    check_span(work, WORK_BYTES, 8)?;

    let mut snapshots = Captures::new();
    let before = snapshot(
        &mut snapshots,
        &mut read,
        "D53E ordered bounds",
        work,
        BOUNDS_BYTES,
    )?;
    validate_bounds(before.try_into().unwrap())?;
    let capacity = word(
        snapshot(
            &mut snapshots,
            &mut read,
            "D53E work capacity",
            work + 0x80,
            4,
        )?,
        0,
    );
    if capacity > MAX_WORK_TRIANGLES || first + count > capacity {
        return Err("D53E output slice exceeds the typed work capacity".into());
    }
    let buffer = snapshot(
        &mut snapshots,
        &mut read,
        "D53E output pointer",
        work + 0xa8,
        8,
    )?;
    let buffer = pointer(word(buffer, 0), word(buffer, 4));
    check_span(buffer, capacity as usize * RECORD_BYTES, 4)?;
    let output = Span {
        address: buffer + u64::from(first) * RECORD_BYTES as u64,
        bytes: u64::from(count) * RECORD_BYTES as u64,
    };

    let callables = Callables::capture(
        &mut read,
        pointer(users[0], users[1]),
        pointer(users[4], users[5]),
    )?;
    snapshot_geometry(
        &mut snapshots,
        &mut read,
        pointer(users[2], users[3]),
        pointer(users[6], users[7]),
        count,
    )?;
    let before = read_bytes(
        &mut read,
        "D53E ordered output preimage",
        output.address,
        output.bytes as usize,
    )?;
    let work_record = Span {
        address: work,
        bytes: WORK_BYTES as u64,
    };
    let windows = callables.windows(
        &snapshots,
        output,
        &before,
        &[work_record],
        BOUNDS_BYTES + 4 + 8 + before.len(),
    )?;
    Ok(Plan {
        native: NativePlan {
            request: *request,
            output,
            windows,
            caller,
            callables,
        },
    })
}

fn validate_records(records: &[u8], count: u32, object: u32) -> Result<(), String> {
    if records.len() != count as usize * RECORD_BYTES {
        return Err("D53E returned the wrong output extent".into());
    }
    for (index, record) in records.chunks_exact(RECORD_BYTES).enumerate() {
        // Finite authenticated geometry does not enter the original NaN sentinel path.
        if word(record, 0) > MORTON_WORD_MASK
            || word(record, 4) > MORTON_WORD_MASK
            || word(record, 8) != index as u32
            || word(record, 12) != object & MORTON_WORD_MASK
        {
            return Err(format!(
                "D53E returned an invalid Morton record at local index {index}"
            ));
        }
    }
    Ok(())
}

/// Executes the authenticated D53E program and returns only the completed 16-byte records.
pub fn execute(device: &Device, context: &Context<'_>, plan: &Plan) -> Result<Vec<u8>, String> {
    let records = plan.native.execute(device, context, [0, 4], 14)?;
    let users = plan.native.request.user_data;
    validate_records(&records, users[13], users[11])?;
    Ok(records)
}
