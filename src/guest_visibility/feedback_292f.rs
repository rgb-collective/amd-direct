//! Exact unsplit 292F visibility feedback. Draw-metadata rows are excluded by
//! the measured render controls, so this program only updates arena lists,
//! arena counters, and shared feedback records.
use super::{
    IndexedInstanceReceipt, IndexedVisibilityOutput, Output, Proof, ReadKind, Request, Writeback,
    bfe7::Descriptor, checked, ptr, submit, word,
};
use crate::amdgpu::Device;
use crate::guest_cull::windows::{self, CompletedRun, Span};
use crate::{guest_texture::TSharp, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range};

pub const FEEDBACK_292F_SHADER_BYTES: usize = 2640 * 4;
const SHADER_SHA: &str = "479b175f5c6bcd35faea405864e834bca4bb748cc82258868b1f05bc380409fe";
const MAX_GROUPS: u32 = super::LIMITS.spans as u32 / 2;
const PYRAMID_SLOT: u32 = 554;
const PYRAMID_BYTES: usize = 2_796_800;
const ARENA_BYTES: u32 = 182_452_224;

struct Group {
    counters: [u64; 2],
    list: u64,
    list_before: Vec<u8>,
}

pub struct Feedback292fPlan {
    request: Request,
    code: rdna2::Lowered,
    mapping: windows::Plan,
    groups: Vec<Group>,
    feedback_before: BTreeMap<u64, [u32; 2]>,
    writable_ranges: Vec<Range<u64>>,
}

impl Feedback292fPlan {
    /// Exact, sorted nonoverlapping maximum write spans for queue alias checks.
    pub fn writable_ranges(&self) -> &[Range<u64>] {
        &self.writable_ranges
    }

    fn dispatch(&self, code_va: u64) -> pm4::Stream {
        let mut stream = pm4::Stream::default();
        pm4::Dispatch {
            code_va,
            rsrc1: 0x402c024c, // 52 allocated VGPRs for the verified wave64 lowering.
            rsrc2: self.request.rsrc[1], // Original 512-byte LDS allocation and user ABI.
            rsrc3: 0,
            threads: self.request.threads,
            groups: self.request.groups,
            user_data: self.request.user.to_vec(),
            wave32: false,
        }
        .emit(&mut stream);
        *stream.dw.last_mut().expect("dispatch initiator") = self.request.initiator;
        stream.pad();
        stream
    }

    fn readback(
        &self,
        completed: &[CompletedRun<'_>],
        collect_receipts: bool,
    ) -> Result<IndexedVisibilityOutput, String> {
        let valid = self.mapping.readback(completed)?;
        let mut writes = Vec::new();
        let mut indexed_receipts = Vec::new();
        for (i, group) in self.groups.iter().enumerate() {
            let count = written(&valid, group.counters[0], 4)?;
            let second = written(&valid, group.counters[1], 4)?;
            let list = written(&valid, group.list, group.list_before.len())?;
            let prefix = group.validate(i, count, second, list)?;
            if prefix != 0 {
                if collect_receipts {
                    indexed_receipts.extend(group.counters.map(|counter| {
                        IndexedInstanceReceipt::new(counter, group.list, (prefix / 4) as u32)
                    }));
                }
                for (guest_va, bytes) in [
                    (group.counters[0], count),
                    (group.counters[1], second),
                    (group.list, &list[..prefix]),
                ] {
                    writes.push(Writeback {
                        guest_va,
                        bytes: bytes.to_vec(),
                    });
                }
            }
        }
        for (&address, &before) in &self.feedback_before {
            let bytes = written(&valid, address, 8)?;
            let after = [word(bytes, 0), word(bytes, 4)];
            validate_feedback(address, before, after)?;
            if before != after {
                writes.push(Writeback {
                    guest_va: address,
                    bytes: bytes.to_vec(),
                });
            }
        }
        writes.sort_unstable_by_key(|span| span.guest_va);
        Ok(IndexedVisibilityOutput {
            raw: Output {
                indirect_groups: [0; 3],
                writes,
            },
            indexed_receipts,
        })
    }
}

pub(super) fn written(
    writes: &[windows::Writeback],
    address: u64,
    bytes: usize,
) -> Result<&[u8], String> {
    let position = writes.partition_point(|write| write.address <= address);
    let write = writes
        .get(position.wrapping_sub(1))
        .ok_or("292F required output span absent")?;
    let offset =
        usize::try_from(address - write.address).map_err(|_| "292F output offset overflow")?;
    offset
        .checked_add(bytes)
        .and_then(|end| write.bytes.get(offset..end))
        .ok_or_else(|| format!("292F output {address:#x}+{bytes:#x} outside verified storage"))
}

impl Group {
    fn validate(
        &self,
        i: usize,
        count: &[u8],
        second: &[u8],
        list: &[u8],
    ) -> Result<usize, String> {
        let first = word(count, 0) as usize;
        let lanes = self.list_before.len() / 4;
        if first != word(second, 0) as usize || first > lanes {
            return Err(format!(
                "292F workgroup {i} counter pair is inconsistent or out of bounds"
            ));
        }
        let prefix = first * 4;
        if list[prefix..] != self.list_before[prefix..] {
            return Err(format!(
                "292F workgroup {i} changed the unreserved lane tail"
            ));
        }
        let mut seen = 0u32;
        for record in list[..prefix].chunks_exact(4) {
            let lane = word(record, 0) & 0xffff;
            if lane as usize >= lanes || seen & (1 << lane) != 0 {
                return Err(format!(
                    "292F workgroup {i} repeated or exceeded lane {lane}"
                ));
            }
            seen |= 1 << lane;
        }
        Ok(prefix)
    }
}

pub(super) fn validate_feedback(
    address: u64,
    [old_or, old_min]: [u32; 2],
    [new_or, new_min]: [u32; 2],
) -> Result<(), String> {
    // Multiple groups may share one record. OR and unsigned MIN commute, so
    // validate their shared postimage once after all groups have retired.
    if new_or & old_or != old_or
        || (new_or & !old_or) & !0x17 != 0
        || (new_min != old_min && (new_min > old_min || new_min > 0xf00))
    {
        return Err(format!("292F invalid OR/MIN feedback at {address:#x}"));
    }
    Ok(())
}

fn lower(request: &Request, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let [groups, y, z] = request.groups;
    if !(1..=MAX_GROUPS).contains(&groups)
        || [y, z] != [1, 1]
        || request.threads != [64, 1, 1]
        || request.initiator != 0x41
        || request.rsrc != [0x402c024b, 0x808e, 0]
        || request.user[6] != 0
    {
        return Err("292F needs a bounded unsplit wave64 launch".into());
    }
    if shader.len() != FEEDBACK_292F_SHADER_BYTES
        || format!("{:x}", Sha256::digest(shader)) != SHADER_SHA
    {
        return Err("292F original program digest mismatch".into());
    }
    let original = shader
        .chunks_exact(4)
        .map(|b| word(b, 0))
        .collect::<Vec<_>>();
    let native = rdna2::lower(&original)?;
    rdna2::verify(&original, &native)?;
    if (
        native.code.len(),
        native.vgprs,
        native.mads,
        native.branches,
        native.pc_relocs,
        native.image_sample_adjustments,
    ) != (3488, 49, 311, 129, 0, 0)
        || !native.islands.is_empty()
    {
        return Err("292F lowering differs from the verified wave64 program".into());
    }
    Ok(native)
}

fn read_group(
    proof: &mut Proof<impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>,
    i: u32,
    group: &[u8],
    arena: Descriptor,
    instances: Descriptor,
    objects: Descriptor,
    feedback_rows: Descriptor,
    feedback: Descriptor,
) -> Result<(Group, (u64, usize)), String> {
    let g = |offset| word(group, offset);
    let lanes = g(0x40);
    // The measured path uses direct structured instances, a single wave per
    // record, and a fifth-list result with no per-lane visibility mask.
    if g(0) != g(4)
        || g(0x3c) != i * 64
        || !(1..=13).contains(&lanes)
        || g(0x28) == 0
        || g(0x2c) != u32::MAX
        || g(0x34) != u32::MAX
        || (0x0c..0x1c).step_by(4).any(|at| g(at) != u32::MAX)
        || g(0x1c) == u32::MAX
        || g(0x50) != 1
    {
        return Err(format!(
            "292F workgroup {i} instance or feedback list topology differs"
        ));
    }
    let scene = proof.imm("scene record", arena.raw(g(0), 0x3cc)?)?;
    if [
        word(&scene, 4),
        word(&scene, 0x114),
        word(&scene, 0x11c),
        word(&scene, 0x184),
        word(&scene, 0x368),
        word(&scene, 0x374),
        word(&scene, 0x378),
        word(&scene, 0x3a0),
    ] != [6, 0x160, 0, 4, 0x3f800000, 0, 0x81fe, PYRAMID_SLOT]
    {
        return Err(format!(
            "292F workgroup {i} scene controls or selected pyramid differ"
        ));
    }
    let render = proof.imm("render record", arena.raw(g(8), 0x8c)?)?;
    // Both local rows (1 and 2) are past g(+50)=1. This dominates every
    // row-metadata, append-list, argument, and indexed-global counter access.
    if [
        word(&render, 0x68),
        word(&render, 0x78),
        word(&render, 0x7c),
    ] != [1, 0, 2]
    {
        return Err(format!(
            "292F workgroup {i} selects unsupported draw metadata rows"
        ));
    }
    let raw = proof.imm("instance descriptor", instances.element(g(0x28), 1)?)?;
    let view = Descriptor::get(&raw, 0, 64, Some(lanes), 0x5204)?;
    proof.imm("instance records", view.element(0, lanes)?)?;
    let object = proof.imm("object record", objects.element(g(0x38), 1)?)?;
    let row = proof.imm(
        "feedback table row",
        feedback_rows.element(word(&object, 0x24) & 0xffff, 1)?,
    )?;
    let threshold = f32::from_bits(word(&row, 0x34));
    let limit = f32::from_bits(word(&row, 0x38));
    if !(threshold.is_finite() && threshold > 0.0 && limit.is_finite() && limit > 0.0) {
        return Err(format!("292F workgroup {i} feedback threshold is invalid"));
    }
    let mut counters = [0; 2];
    for (counter, relative) in counters.iter_mut().zip([28, 52]) {
        let offset = g(0x24)
            .checked_add(relative)
            .ok_or("292F arena counter offset overflow")?;
        let range = arena.raw(offset, 4)?;
        if proof.rw("arena counter preimage", range)? != [0; 4] {
            return Err(format!(
                "292F workgroup {i} arena counter is not freshly initialized"
            ));
        }
        *counter = range.0;
    }
    let list = arena.raw(g(0x1c), lanes as usize * 4)?;
    let list_before = proof.rw("arena lane-list preimage", list)?;
    Ok((
        Group {
            counters,
            list: list.0,
            list_before,
        },
        feedback.element(word(&row, 0x40), 1)?,
    ))
}

/// Establish the exact visibility closure before scheduling the native wave.
/// The reader supplies current ordered bytes and verifies the depth-pyramid producer.
pub fn prepare_292f(
    request: &Request,
    shader: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Feedback292fPlan, String> {
    let code = lower(request, shader)?;
    let group_count = request.groups[0];
    let mut proof = Proof::new(read);
    let mut root = |role, index: usize, size| {
        let address = ptr(request.user[index], request.user[index + 1]);
        checked(address, size, 8)?;
        proof.imm(role, (address, size))
    };
    let global = root("global root", 0, 0x30)?;
    let pass = root("pass root", 2, 0x1160)?;
    let local = root("local root", 4, 0x58)?;
    let transform = ptr(word(&local, 0x50), word(&local, 0x54));
    proof.imm("view transform", (checked(transform, 0x1a0, 8)?, 0x1a0))?;
    let arena = Descriptor::get(&pass, 0x560, 1, Some(ARENA_BYTES), 0x30005004)?;
    if arena != Descriptor::get(&pass, 0x1150, 1, Some(ARENA_BYTES), 0x30005004)? {
        return Err("292F arena descriptors disagree".into());
    }
    let global_images = Descriptor::get(&global, 0x10, 32, Some(0x20000), 0x5204)?;
    let instances = Descriptor::get(&global, 0x20, 16, Some(0x30000), 0x5204)?;
    let objects = Descriptor::get(&pass, 0x590, 48, Some(0x4e20), 0x5204)?;
    let feedback_rows = Descriptor::get(&pass, 0x190, 76, Some(0x1f40), 0x5204)?;
    let offsets = Descriptor::get(&local, 0, 4, Some(group_count), 0x5204)?;
    let feedback = Descriptor::get(&local, 0x40, 8, Some(802), 0x5204)?;
    // The three descriptors are loaded by the shader as root words only.
    Descriptor::get(&local, 0x10, 32, Some(1), 0x5204)?;
    Descriptor::get(&local, 0x20, 16, Some(32768), 0x5204)?;
    Descriptor::get(&local, 0x30, 4, None, 0x14204)?;
    let screen = Descriptor::get(&pass, 0x90, 44, Some(1), 0x5204)?;
    proof.imm("screen constants", screen.element(0, 1)?)?;
    let depth = Descriptor::get(&pass, 0x100, 20, Some(1), 0x5204)?;
    let depth = proof.imm("pyramid normalization constants", depth.element(0, 1)?)?;
    if [word(&depth, 0), word(&depth, 4)] != [128, 72] {
        return Err("292F pyramid normalization differs".into());
    }

    let offset_words = proof.imm("group offsets", offsets.element(0, group_count)?)?;
    let mut groups = Vec::new();
    let mut feedback_before = BTreeMap::new();
    for i in 0..group_count {
        let group = proof.imm(
            "group record",
            arena.raw(word(&offset_words, i as usize * 4), 0x5c)?,
        )?;
        let (plan, slot) = read_group(
            &mut proof,
            i,
            &group,
            arena,
            instances,
            objects,
            feedback_rows,
            feedback,
        )?;
        if let std::collections::btree_map::Entry::Vacant(entry) = feedback_before.entry(slot.0) {
            let before = proof.output(ReadKind::FeedbackState, "feedback OR/MIN preimage", slot)?;
            entry.insert([word(&before, 0), word(&before, 4)]);
        }
        groups.push(plan);
    }
    let location = global_images.element(PYRAMID_SLOT, 1)?;
    let raw = proof.imm("pyramid image descriptor", location)?;
    let desc = TSharp(std::array::from_fn(|i| word(&raw, i * 4)));
    if [
        desc.0[1] & !0xff,
        desc.0[2],
        desc.0[3],
        desc.0[4],
        desc.0[5],
        desc.0[6],
        desc.0[7],
    ] != [0xc1600000, 0x007fc0ff, 0x90190204, 0, 0x00700090, 0, 0]
    {
        return Err("292F expected the measured format22 1024×512 ten-mip pyramid".into());
    }
    let surface = desc.surface(
        tile::format(22).ok_or("292F R32_FLOAT format unavailable")?,
        10,
        1,
    )?;
    if !tile::same_on_every_gfx10(desc.tile_mode())
        || tile::Layout::new(&surface)?.total_size != PYRAMID_BYTES as u64
    {
        return Err("292F pyramid guest and native physical layouts differ".into());
    }
    let pixels = (desc.base_field(), PYRAMID_BYTES);
    checked(pixels.0, pixels.1, 256)?;
    proof.input(ReadKind::DepthPyramid, "ordered physical pyramid", pixels)?;
    let mut mapping = proof.seal()?;
    let mut native = desc.0;
    native[2] |= 1 << 31;
    let native = native
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    mapping.patch_readonly(
        Span {
            address: location.0,
            bytes: location.1 as u64,
        },
        &raw,
        &native,
    )?;
    Ok(Feedback292fPlan {
        request: *request,
        code,
        mapping,
        groups,
        feedback_before,
        writable_ranges: proof.writable_ranges(),
    })
}

/// Execute the sealed 292F program and return only its checked lane-list prefixes,
/// counter pairs, and updated feedback records in raw native result order.
pub fn execute_292f(device: &Device, plan: &Feedback292fPlan) -> Result<Vec<Writeback>, String> {
    execute_indexed(device, plan, false).map(|out| out.raw.writes)
}

/// Executes 292F and reports the validated remap prefix for both of its counters.
pub fn execute_292f_with_receipts(
    device: &Device,
    plan: &Feedback292fPlan,
) -> Result<IndexedVisibilityOutput, String> {
    execute_indexed(device, plan, true)
}

fn execute_indexed(
    device: &Device,
    plan: &Feedback292fPlan,
    collect_receipts: bool,
) -> Result<IndexedVisibilityOutput, String> {
    submit(
        device,
        &plan.mapping,
        &plan.code.code,
        |address| plan.dispatch(address),
        |completed| plan.readback(completed, collect_receipts),
    )
}

#[cfg(test)]
mod indexed_receipt_tests {
    use super::*;
    use crate::guest_visibility::indexed_receipt_fixture as fixture;

    #[test]
    fn indexed_receipts_follow_292f_verified_counter_pair() {
        let [first, second, list] = [
            Span {
                address: fixture::BASE + 0x1c,
                bytes: 4,
            },
            Span {
                address: fixture::BASE + 0x34,
                bytes: 4,
            },
            Span {
                address: fixture::LIST,
                bytes: 32,
            },
        ];
        let (mapping, mut page) = fixture::staging(&[first, second, list]);
        let plan = Feedback292fPlan {
            request: fixture::request(),
            code: rdna2::lower(&[0xbf81_0000]).unwrap(),
            mapping,
            groups: vec![Group {
                counters: [first.address, second.address],
                list: list.address,
                list_before: vec![0; list.bytes as usize],
            }],
            feedback_before: BTreeMap::new(),
            writable_ranges: Vec::new(),
        };
        let readback = |bytes: &[u8], receipts| {
            plan.readback(
                &[CompletedRun {
                    address: fixture::BASE,
                    bytes,
                }],
                receipts,
            )
        };

        let empty = readback(&page, true).unwrap();
        assert!(empty.indexed_receipts.is_empty());
        assert!(empty.raw.writes.is_empty());
        fixture::write(&mut page, first.address, 7);
        fixture::write(&mut page, second.address, 7);
        let entries: [u32; 7] = std::array::from_fn(|index| 0xffff_0000 | index as u32);
        for (index, entry) in entries.into_iter().enumerate() {
            fixture::write(&mut page, list.address + 4 * index as u64, entry);
        }

        let with_receipts = readback(&page, true).unwrap();
        let legacy = readback(&page, false).unwrap();
        assert!(legacy.indexed_receipts.is_empty());
        assert_eq!(with_receipts.raw.indirect_groups, [0; 3]);
        assert_eq!(
            fixture::writes(&with_receipts.raw),
            fixture::writes(&legacy.raw)
        );
        assert_eq!(
            with_receipts.indexed_receipts,
            [first, second].map(|span| IndexedInstanceReceipt::new(span.address, list.address, 7))
        );
        let entries = entries.map(u32::to_le_bytes).concat();
        assert_eq!(
            fixture::writes(&with_receipts.raw),
            [
                (first.address, 7u32.to_le_bytes().as_slice()),
                (second.address, 7u32.to_le_bytes().as_slice()),
                (list.address, entries.as_slice())
            ]
        );

        let mut bad_counter = page;
        fixture::write(&mut bad_counter, second.address, 6);
        assert!(
            readback(&bad_counter, true)
                .err()
                .unwrap()
                .contains("counter pair")
        );
        let mut duplicate = page;
        fixture::write(&mut duplicate, list.address + 24, 0xffff_0000);
        assert!(
            readback(&duplicate, true)
                .err()
                .unwrap()
                .contains("repeated")
        );
    }
}
