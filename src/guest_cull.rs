//! Fixed-address GFX1036 replay of ordered guest cull plans.

pub(crate) mod windows;

use crate::amdgpu::{Buffer, Context, Device, IpType, Wait, DOMAIN_GTT};
use crate::guest_cull_plan::{self, CullPlan, Occlusion, Request, WriteRange};
use crate::guest_texture::TSharp;
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};
use windows::{Access, CompletedRun, Limits, Plan, Snapshot, Span};

const PAGE: usize = 4096;
const VA_LIMIT: u64 = 1 << 48;
const IMAGE_GUARD: u8 = 0xc7;
const MAX_CODE_BYTES: usize = 2 * PAGE - 256;
const TIMEOUT: Duration = Duration::from_secs(2);
const CULL_LIMITS: Limits = Limits {
    spans: 4 * guest_cull_plan::MAX_GROUPS as usize + 16,
    captured_bytes: 8 * 1024 * 1024,
    mapped_bytes: 32 * 1024 * 1024,
};

/// Staged guest bytes reached through one of the two validated output descriptors.
pub struct Writeback {
    pub guest_va: u64,
    pub bytes: Vec<u8>,
}

pub struct CullOutput {
    pub counts: Writeback,
    pub list: Writeback,
}

fn span(range: &Range<u64>) -> Span {
    Span {
        address: range.start,
        bytes: range.end - range.start,
    }
}

fn windows_for(plan: &CullPlan) -> Result<Plan, String> {
    let mut snapshots = plan
        .inputs()
        .iter()
        .map(|capture| Snapshot {
            address: capture.guest_va(),
            bytes: capture.bytes(),
            access: Access::ReadOnly,
        })
        .collect::<Vec<_>>();
    let mut protected = snapshots
        .iter()
        .map(|input| Span {
            address: input.address,
            bytes: input.bytes.len() as u64,
        })
        .collect::<Vec<_>>();
    protected.extend(plan.occlusion().map(|image| Span {
        address: image.storage().guest_va(),
        bytes: image.storage().bytes().len() as u64,
    }));
    let mut writes = Vec::new();
    for output in [plan.counts(), plan.list()] {
        snapshots.push(Snapshot {
            address: output.before().guest_va(),
            bytes: output.before().bytes(),
            access: Access::ReadWrite,
        });
        writes.extend(output.writes().iter().map(span));
    }
    Plan::new(&snapshots, &writes, &protected, CULL_LIMITS)
}

fn lower(shader: &[u8], clustered: bool) -> Result<rdna2::Lowered, String> {
    const CLUSTERED_RETAIL_DWORDS: usize = 951;
    const CLUSTERED_NATIVE_DIGEST: &str =
        "fd03606e05ebc47f9581a3c30c3c9020a821407f6c7931a5314181adff765e70";
    const CLUSTER_PLANE_RETAIL_DWORDS: usize = 995;
    const CLUSTER_PLANE_NATIVE_DIGEST: &str =
        "690320e7898783cda146641462bc94caabd8a733877ca2c09b943bfa579eb078";
    const STATIC_PLANE_RETAIL_DWORDS: usize = 1138;
    const STATIC_PLANE_NATIVE_DIGEST: &str =
        "d25d7575ee68b889f2c5f794470ad053ab5a357ffe83b019f2aa7a48231f75ac";
    let (retail_dwords, expected_native) = match (clustered, shader.len()) {
        (true, guest_cull_plan::C5B4_SHADER_BYTES) => (
            CLUSTERED_RETAIL_DWORDS,
            Some((1095, 19, 33, CLUSTERED_NATIVE_DIGEST)),
        ),
        (true, guest_cull_plan::CLUSTER_PLANE_SHADER_BYTES) => (
            CLUSTER_PLANE_RETAIL_DWORDS,
            Some((1203, 19, 37, CLUSTER_PLANE_NATIVE_DIGEST)),
        ),
        (false, guest_cull_plan::STATIC_PLANE_SHADER_BYTES) => (
            STATIC_PLANE_RETAIL_DWORDS,
            Some((1602, 25, 42, STATIC_PLANE_NATIVE_DIGEST)),
        ),
        (false, guest_cull_plan::SHADER_BYTES) => (guest_cull_plan::SHADER_BYTES / 4, None),
        _ => return Err("cull shader length differs from the measured program".into()),
    };
    let words = shader
        .chunks_exact(4)
        .take(retail_dwords)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    if !(1..=28).contains(&lowered.vgprs) || lowered.code.len() * 4 > MAX_CODE_BYTES {
        return Err("cull shader exceeds its audited native register or BO allocation".into());
    }
    if let Some((dwords, vgprs, branches, digest)) = expected_native {
        let mut hash = Sha256::new();
        for word in &lowered.code {
            hash.update(word.to_le_bytes());
        }
        if (lowered.code.len(), lowered.vgprs, lowered.branches) != (dwords, vgprs, branches)
            || format!("{:x}", hash.finalize()) != digest
        {
            return Err("cull lowering differs from the verified native program".into());
        }
    }
    Ok(lowered)
}

fn native_dispatch(
    request: &Request,
    shader: u64,
    vgprs: u32,
    extra_user_data: Option<[u32; 2]>,
) -> pm4::Dispatch {
    let mut user_data = request.user_data.to_vec();
    if let Some(extra) = extra_user_data {
        user_data.extend(extra);
    }
    pm4::Dispatch {
        code_va: shader,
        rsrc1: request.rsrc[0] & !0x3ff | (pm4::rsrc1(vgprs, false) & 0x3f),
        rsrc2: request.rsrc[1],
        rsrc3: request.rsrc[2],
        threads: request.threads,
        groups: request.groups,
        user_data,
        wave32: false,
    }
}

fn descriptor_bytes(words: [u32; 8]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (output, word) in bytes.chunks_exact_mut(4).zip(words) {
        output.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn bind_image<'d>(
    device: &'d Device,
    image: &Occlusion,
    root: u64,
    windows: &mut Plan,
) -> Result<Buffer<'d>, String> {
    // The sealed plan already checked the entire same-on-GFX10 S_256B mip chain,
    // layer, selectors, format and lack of compression. Only its address changes.
    let storage = image.storage().bytes();
    let mut bo = device.alloc((storage.len() + 2 * PAGE) as u64, DOMAIN_GTT)?;
    let address = bo
        .va
        .checked_add(PAGE as u64)
        .ok_or("native cull image address overflows")?;
    if !address.is_multiple_of(256) || bo.va.checked_add(bo.size).is_none_or(|end| end > VA_LIMIT) {
        return Err("invalid native cull image GPU address".into());
    }
    let whole = bo.try_bytes()?;
    whole.fill(IMAGE_GUARD);
    whole[PAGE..PAGE + storage.len()].copy_from_slice(storage);
    let original = TSharp(image.descriptor());
    let patch = original.retargeted(address, original.tile_mode());
    windows.patch_readonly(
        Span {
            address: root + 0x20,
            bytes: 32,
        },
        &descriptor_bytes(original.0),
        &descriptor_bytes(patch.0),
    )?;
    Ok(bo)
}

fn verify_image(bo: &mut Buffer<'_>, image: &Occlusion) -> Result<(), String> {
    let bytes = bo.try_bytes()?;
    let original = image.storage().bytes();
    let end = PAGE + original.len();
    if &bytes[PAGE..end] != original
        || bytes[..PAGE]
            .iter()
            .chain(&bytes[end..])
            .any(|&value| value != IMAGE_GUARD)
    {
        return Err("cull changed its read-only occlusion image or its guards".into());
    }
    Ok(())
}

fn original_buffer(range: &WriteRange) -> Writeback {
    Writeback {
        guest_va: range.before().guest_va(),
        bytes: range.before().bytes().to_vec(),
    }
}

fn offset(output: &Writeback, address: u64, bytes: usize) -> Option<usize> {
    let at = usize::try_from(address.checked_sub(output.guest_va)?).ok()?;
    (at.checked_add(bytes)? <= output.bytes.len()).then_some(at)
}

fn permitted_list_prefix(prefix: &[u8], allowed: &[u32]) -> bool {
    let mut emitted = prefix
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect::<Vec<_>>();
    emitted.sort_unstable();
    let mut remaining = allowed.iter();
    emitted
        .into_iter()
        .all(|key| remaining.any(|&candidate| candidate == key))
}

fn readback(
    plan: &CullPlan,
    mapping: &Plan,
    completed: &[CompletedRun<'_>],
) -> Result<CullOutput, String> {
    let mut counts = original_buffer(plan.counts());
    let mut list = original_buffer(plan.list());
    for changed in mapping.readback(completed)? {
        let len = changed.bytes.len();
        if let Some(at) = offset(&counts, changed.address, len) {
            counts.bytes[at..at + len].copy_from_slice(&changed.bytes);
        } else if let Some(at) = offset(&list, changed.address, len) {
            list.bytes[at..at + len].copy_from_slice(&changed.bytes);
        } else {
            return Err("cull changed bytes outside its count and list descriptors".into());
        }
    }
    for bucket in plan.buckets() {
        let at = offset(&counts, bucket.counter_guest_va(), 4)
            .ok_or("cull readback counter is outside its descriptor")?;
        let count = u32::from_le_bytes(counts.bytes[at..at + 4].try_into().unwrap());
        if count > bucket.max_entries() {
            return Err(format!(
                "cull counter {:#x} returned {count} for only {} reachable entries",
                bucket.counter_guest_va(),
                bucket.max_entries()
            ));
        }
        let range = bucket.list();
        let len =
            usize::try_from(range.end - range.start).map_err(|_| "cull list length overflow")?;
        let start = offset(&list, range.start, len)
            .ok_or("cull readback list is outside its descriptor")?;
        let written = start + count as usize * 4;
        if !permitted_list_prefix(&list.bytes[start..written], bucket.keys()) {
            return Err("cull list contains an unproven work-item key or duplicate".into());
        }
        let tail = written..start + len;
        if list.bytes[tail.clone()] != plan.list().before().bytes()[tail] {
            return Err("cull wrote list bytes past the number of entries it appended".into());
        }
    }
    Ok(CullOutput { counts, list })
}

/// Execute the sealed ordered cull plan. The original guest packet and unvalidated guest
/// addresses never enter the command stream. Completion verifies the captured inputs,
/// writable ranges, and per-bucket list suffixes before handing both outputs to the caller.
pub fn execute_b266(
    device: &Device,
    context: &Context<'_>,
    plan: &CullPlan,
) -> Result<CullOutput, String> {
    if plan.extra_user_data().is_some() {
        return Err("B266 replay requires a B266 cull plan".into());
    }
    execute(device, context, plan)
}

/// Executes an authenticated cull program with the ordered resources in its sealed plan.
pub fn execute(
    device: &Device,
    context: &Context<'_>,
    plan: &CullPlan,
) -> Result<CullOutput, String> {
    let request = plan.request();
    let mut mapping = windows_for(plan)?;
    let extra_user_data = plan.extra_user_data();
    let lowered = lower(plan.shader(), extra_user_data.is_some())?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    if context.query_reset_flags()? != 0 {
        return Err("preexisting cull context reset".into());
    }
    let mut pages = Vec::with_capacity(mapping.pages().len());
    for page in mapping.pages() {
        let bo = device
            .alloc_at(page.bytes, DOMAIN_GTT, Some(page.address))
            .map_err(|error| format!("cull map {:#x}+{:#x}: {error}", page.address, page.bytes))?;
        pages.push(bo);
    }
    // Reserve fixed windows first so the relocated image and program cannot take their addresses.
    let root = u64::from(request.user_data[2]) | (u64::from(request.user_data[3]) << 32);
    let mut image = plan
        .occlusion()
        .map(|image| bind_image(device, image, root, &mut mapping))
        .transpose()?;
    for (index, bo) in pages.iter_mut().enumerate() {
        mapping.stage(index, bo.try_bytes()?)?;
    }
    let code = device.alloc_shader(&lowered.code)?;
    if code.va == 0 || code.va >= VA_LIMIT || !code.va.is_multiple_of(256) {
        return Err("invalid native cull program address".into());
    }
    let mut stream = pm4::Stream::default();
    native_dispatch(request, code.va, lowered.vgprs, extra_user_data).emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut retained = vec![&ib, &code];
    retained.extend(image.iter());
    retained.extend(pages.iter());
    let completed = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &retained, TIMEOUT)?;
    let reset = context.query_reset_flags()?;
    if !matches!(completed, Wait::Done(_)) || reset != 0 {
        return Err(format!(
            "native cull did not finish cleanly ({completed:?}, reset {reset:#x})"
        ));
    }
    if let (Some(bo), Some(source)) = (&mut image, plan.occlusion()) {
        verify_image(bo, source)?;
    }
    let completed = pages
        .iter_mut()
        .map(|bo| {
            Ok(CompletedRun {
                address: bo.va,
                bytes: bo.try_bytes()?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    readback(plan, &mapping, &completed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_direct_wave64_from_checked_indirect_groups() {
        let request = Request {
            groups: [173, 1, 1],
            threads: guest_cull_plan::THREADS,
            initiator: guest_cull_plan::INITIATOR,
            rsrc: guest_cull_plan::RSRC,
            user_data: [0x0141_6cd0, 0x10, 0x4bc4_8ba0, 0x10, 32, 1],
        };
        let mut stream = pm4::Stream::default();
        native_dispatch(&request, 0x10_1234_0000, 25, None).emit(&mut stream);
        assert!(stream
            .dw
            .windows(5)
            .any(|packet| packet == [0xc003_7600, pm4::COMPUTE_NUM_THREAD_X, 64, 1, 1]));
        assert!(stream
            .dw
            .windows(4)
            .any(|packet| packet == [0xc002_7600, pm4::COMPUTE_PGM_RSRC1, 0x402c_0006, 0x8c]));
        assert!(stream.dw.ends_with(&[0xc003_1502, 173, 1, 1, 0x45]));
    }

    #[test]
    fn clustered_cull_preserves_eight_user_registers_and_two_wave_groups() {
        let data = [0x0141_6cd0, 0x10, 0x4bf2_9bd0, 0x10, 32, 1];
        let request = Request {
            groups: [557, 1, 1],
            threads: [128, 1, 1],
            initiator: 0x41,
            rsrc: [0x402c_0204, 0x0003_8090, 0],
            user_data: data,
        };
        let mut stream = pm4::Stream::default();
        native_dispatch(&request, 0x10_1234_0000, 19, Some([0x1494, 0x1493])).emit(&mut stream);
        let mut user_packet = vec![0xc008_7600, pm4::COMPUTE_USER_DATA_0];
        user_packet.extend(data);
        user_packet.extend([0x1494, 0x1493]);
        assert!(stream
            .dw
            .windows(user_packet.len())
            .any(|packet| packet == user_packet));
        assert!(stream
            .dw
            .windows(5)
            .any(|packet| packet == [0xc003_7600, pm4::COMPUTE_NUM_THREAD_X, 128, 1, 1]));
        assert!(stream.dw.ends_with(&[0xc003_1502, 557, 1, 1, 0x45]));
    }

    #[test]
    fn list_prefix_accepts_atomic_reordering_and_only_proven_duplicates() {
        let words = |prefix: &[u32]| {
            prefix
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        assert!(permitted_list_prefix(
            &words(&[8, 5, 6, 8]),
            &[5, 6, 8, 8, 10]
        ));
        assert!(permitted_list_prefix(&[], &[5, 6]));
        assert!(!permitted_list_prefix(&words(&[10, 10]), &[5, 10]));
        assert!(!permitted_list_prefix(&words(&[7]), &[5, 6, 8]));
    }

    #[test]
    #[ignore = "requires the private original b266 shader"]
    fn lowers_original_b266() {
        let path = std::env::var_os("AMD_DIRECT_CULL_SHADER").expect("AMD_DIRECT_CULL_SHADER");
        let code = std::fs::read(path).unwrap();
        let result = lower(&code, false).unwrap();
        assert_eq!(
            (
                result.code.len(),
                result.vgprs,
                result.mads,
                result.branches
            ),
            (1528, 25, 162, 34)
        );
    }
}
