//! Replays the measured record dispatch with checked packed volume indices.

use super::{
    INITIATOR, ImageView, Output, Request, THREADS, address, checked_range, dwords, exact_span,
    index::INDEX_OUTPUT_BYTES,
    native, overlap,
    propagation::{address_words, buffer_range, put_words, rebase_vsharp, stage},
};
use crate::amdgpu::{DOMAIN_GTT, Device};
use crate::guest_resources::GuestSpan;
use crate::isa::rdna2;
use sha2::{Digest, Sha256};
use std::ops::Range;

pub const RECORD_DWORDS: usize = 684;
pub const RECORD_SRT_BYTES: usize = 0x50;
pub const RECORD_RSRC: [u32; 3] = [0x402c_00c7, 0x1388, 0];

const SHA256: [u8; 32] = [
    0x7d, 0x4d, 0xcc, 0x42, 0xc3, 0x6e, 0xfe, 0xaa, 0x05, 0xfd, 0xe6, 0x45, 0xdf, 0xb6, 0xca, 0xd6,
    0xd5, 0x95, 0xb2, 0x44, 0xc2, 0xe6, 0x35, 0x46, 0x79, 0x1e, 0x92, 0xe8, 0x24, 0x92, 0x84, 0x09,
];
const LOCAL_BYTES: usize = 0x138;
const DIMENSIONS_OFFSET: usize = 0x90;
const ORIGIN_OFFSET: usize = 0x78;
const STEP_OFFSET: usize = 0xa8;
const RECORD_BYTES: usize = 0x64;
const CAPTURED_RECORDS: usize = 2;

pub struct RecordViews {
    pub indices: Range<u64>,
    pub destination: ImageView,
    local: u64,
    records: u64,
}

pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<RecordViews, String> {
    if request.groups != [16; 3]
        || request.threads != THREADS
        || request.initiator != INITIATOR
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RECORD_RSRC
        || shader.len() != RECORD_DWORDS * 4
        || Sha256::digest(shader).as_slice() != SHA256
    {
        return Err("volume record dispatch differs from the captured shader or launch".into());
    }
    let root = checked_range(
        address(request.user_data[2], request.user_data[3]),
        RECORD_SRT_BYTES as u64,
        8,
    )?;
    exact_span(srt, &root)?;
    let local = buffer_range(dwords(srt.bytes), LOCAL_BYTES, 1)?;
    let records = buffer_range(dwords(&srt.bytes[0x10..]), RECORD_BYTES, 128)?;
    let indices = buffer_range(
        dwords(&srt.bytes[0x20..]),
        4,
        (INDEX_OUTPUT_BYTES / 4) as u32,
    )?;
    let destination = ImageView::from_srt(srt.bytes, 0x30, 64, 20)?;
    let ranges = [&root, &local, &records, &indices, &destination.guest_range];
    for (i, range) in ranges.iter().enumerate() {
        if ranges[..i].iter().any(|previous| overlap(previous, range)) {
            return Err("volume record dispatch needs disjoint resources".into());
        }
    }
    let mut dimensions = [0; 8];
    read(local.start + DIMENSIONS_OFFSET as u64, &mut dimensions)?;
    if dwords::<2>(&dimensions) != [64; 2] {
        return Err("volume record dispatch needs the measured 64³ index dimensions".into());
    }
    Ok(RecordViews {
        indices,
        destination,
        local: local.start,
        records: records.start,
    })
}

struct RecordParameters {
    origin: [u8; 12],
    step: [u8; 4],
    rows: [u8; RECORD_BYTES * CAPTURED_RECORDS],
}

impl RecordParameters {
    fn read(
        views: &RecordViews,
        read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut parameters = Self {
            origin: [0; 12],
            step: [0; 4],
            rows: [0; RECORD_BYTES * CAPTURED_RECORDS],
        };
        read(views.local + ORIGIN_OFFSET as u64, &mut parameters.origin)?;
        read(views.local + STEP_OFFSET as u64, &mut parameters.step)?;
        read(views.records, &mut parameters.rows)?;
        Ok(parameters)
    }

    fn check(&self, ids: [bool; CAPTURED_RECORDS]) -> Result<(), String> {
        if dwords::<3>(&self.origin)
            .into_iter()
            .any(|bits| !f32::from_bits(bits).is_finite())
            || f32::from_le_bytes(self.step) != 1.0
        {
            return Err("volume record dispatch has unsupported voxel coordinates".into());
        }
        for (row, active) in self.rows.chunks_exact(RECORD_BYTES).zip(ids) {
            if !active {
                continue;
            }
            let finite = |offset| f32::from_bits(dwords::<1>(&row[offset..])[0]).is_finite();
            if !(0..0x48).step_by(4).all(finite)
                || dwords::<4>(&row[0x48..]) != [1, 1, 1, u32::MAX]
                || !finite(0x58)
                || dwords::<1>(&row[0x60..]) != [2]
                || (0..3).any(|axis| {
                    let min = f32::from_bits(dwords::<1>(&row[0x30 + axis * 4..])[0]);
                    let max = f32::from_bits(dwords::<1>(&row[0x3c + axis * 4..])[0]);
                    let size = max - min;
                    !size.is_finite() || size <= 0.0 || !size.recip().is_finite()
                })
            {
                return Err(
                    "volume record dispatch needs bounded unmasked records in mode 2".into(),
                );
            }
        }
        Ok(())
    }
}

/// Snapshots the small parameter closure needed when the ordered producer
/// emits active indices. The selected rows are checked once those IDs arrive.
pub fn capture_active_parameters(
    views: &RecordViews,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<(), String> {
    RecordParameters::read(views, &mut read).map(|_| ())
}

pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    indices: GuestSpan<'_>,
    before: GuestSpan<'_>,
) -> Result<Output, String> {
    let views = validate(request, shader, srt, &mut read)?;
    exact_span(indices, &views.indices)?;
    exact_span(before, &views.destination.guest_range)?;
    let mut ids = [false; CAPTURED_RECORDS];
    for index in indices.bytes.chunks_exact(4) {
        match dwords::<1>(index)[0] {
            0 => {}
            1 => ids[0] = true,
            2 => ids[1] = true,
            0x0201 => ids = [true; CAPTURED_RECORDS],
            _ => return Err("volume record dispatch has an unsupported ordered index".into()),
        }
    }
    let active = ids.into_iter().any(|id| id);

    let original: Vec<_> = shader
        .chunks_exact(4)
        .map(|word| dwords::<1>(word)[0])
        .collect();
    let program = rdna2::lower(&original)?;
    rdna2::verify(&original, &program)?;
    if (
        program.code.len(),
        program.vgprs,
        program.branches,
        program.pc_relocs,
    ) != (828, 33, 17, 0)
        || program.image_sample_adjustments != 0
    {
        return Err("volume record lowering differs from the verified program".into());
    }

    let mut local = [0; LOCAL_BYTES];
    put_words(&mut local[DIMENSIONS_OFFSET..], &[64; 2]);
    let (records, shared) = if active {
        let parameters = RecordParameters::read(&views, &mut read)?;
        parameters.check(ids)?;
        local[ORIGIN_OFFSET..ORIGIN_OFFSET + 12].copy_from_slice(&parameters.origin);
        local[STEP_OFFSET..STEP_OFFSET + 4].copy_from_slice(&parameters.step);
        // Active waves load the shared bitset descriptor. The authenticated
        // records disable the bitset accesses through their sentinel offset.
        let shared = stage(device, &[0; 0x80], 8)?;
        let records = stage(device, &parameters.rows, 4)?;
        (Some(records), Some(shared))
    } else {
        (None, None)
    };
    let local = stage(device, &local, 4)?;
    let indices = device.alloc_initialized(indices.bytes, DOMAIN_GTT)?;
    checked_range(indices.va, indices.size, 4)?;
    let mut root: [u8; RECORD_SRT_BYTES] = srt.bytes.try_into().unwrap();
    put_words(&mut root[..16], &rebase_vsharp(dwords(srt.bytes), local.va));
    if let Some(records) = &records {
        let mut descriptor = rebase_vsharp(dwords(&srt.bytes[0x10..]), records.va);
        descriptor[2] = CAPTURED_RECORDS as u32;
        put_words(&mut root[0x10..0x20], &descriptor);
    } else {
        // Zero indices exit before any record or global bitset read.
        root[0x10..0x20].fill(0);
    }
    put_words(
        &mut root[0x20..0x30],
        &rebase_vsharp(dwords(&srt.bytes[0x20..]), indices.va),
    );
    let images = [views.destination];
    let mut targets = native::bind_images(device, &images, &mut root, Some(&[before]))?;
    let root = stage(device, &root, 8)?;
    let [lo, hi] = address_words(root.va);
    let [shared_lo, shared_hi] = address_words(shared.as_ref().map_or(0, |buffer| buffer.va));
    let mut buffers = vec![&root, &local, &indices, &targets[0].buffer];
    buffers.extend(records.iter().chain(shared.iter()));
    native::submit(
        device,
        request,
        &program,
        vec![shared_lo, shared_hi, lo, hi],
        &buffers,
    )?;
    let mut outputs = native::download_outputs(&mut targets, &images)?;
    let output = outputs
        .pop()
        .ok_or("volume record dispatch did not return an output")?;
    if !active && output.guest_bytes != before.bytes {
        return Err("volume record dispatch modified backing for the empty index".into());
    }
    Ok(output)
}
