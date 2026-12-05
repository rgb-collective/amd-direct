//! Native replay of the authenticated wave64 CS12A4 raster tile-list setup.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_packed_grid_followup::{readback, stage};
use crate::guest_texture::TSharp;
pub use crate::guest_worklist::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const SHADER_DWORDS: usize = 80;
pub const SRT_BYTES: usize = 0x50;
const GROUPS: [u32; 3] = [10, 6, 64];
const THREADS: [u32; 3] = [8, 8, 1];
const RSRC: [u32; 3] = [0x402c_0081, 0x0b8a, 0];
const SHADER_SHA: [u8; 32] = [
    0xe6, 0x21, 0x21, 0x26, 0x27, 0x72, 0xed, 0xd7, 0xb5, 0x99, 0x54, 0xdd, 0x54, 0x61, 0x5f, 0x12,
    0x45, 0x34, 0xb6, 0xb3, 0x8c, 0xbe, 0xb6, 0x12, 0x52, 0x2e, 0x50, 0x25, 0xf0, 0x21, 0x78, 0x63,
];
const VIEWPORT: [u32; 2] = [2560.0_f32.to_bits(), 1440.0_f32.to_bits()];
const VIEWPORT_OFFSET: usize = 0x44;
const NATIVE_VIEWPORT_BASE: usize = 0x100;
const IMAGE_EXTENT: [u32; 2] = [80, 45];
const COUNT_RECORDS: usize = 80 * 45 * 64;
const BO_GUARD: u64 = 4096;
const ARGUMENT_ROW: [u8; 16] = [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const BUFFERS: [[u32; 3]; 3] = [
    [1, 0x120, 0x3000_5004],
    [1, 0x400, 0x3000_5004],
    [4, COUNT_RECORDS as u32, 0x5204],
];

/// The checked writeback spans follow the argument, count and tile-image slots.
/// Every gap in their write masks must carry its ordered preimage through replay.
pub struct Plan {
    native: rdna2::Lowered,
    image: TSharp,
    outputs: [Range<u64>; 3],
    writes: [Vec<Range<usize>>; 3],
}

impl Plan {
    pub fn outputs(&self) -> &[Range<u64>; 3] {
        &self.outputs
    }

    /// Absolute ranges of the shader's stores, coalesced within one output.
    pub fn writes(&self, slot: usize) -> impl Iterator<Item = Range<u64>> + '_ {
        self.outputs
            .get(slot)
            .zip(self.writes.get(slot))
            .into_iter()
            .flat_map(|(output, writes)| {
                writes
                    .iter()
                    .map(|write| output.start + write.start as u64..output.start + write.end as u64)
            })
    }
}

fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn range(start: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    start
        .checked_add(size)
        .filter(|&end| start >= 4096 && start.is_multiple_of(alignment) && end <= 1 << 48)
        .map(|end| start..end)
        .ok_or_else(|| "CS12A4 range is misaligned or exceeds guest addressing".into())
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn words<const N: usize>(bytes: &[u8], offset: usize) -> [u32; N] {
    std::array::from_fn(|word| {
        let start = offset + 4 * word;
        u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
    })
}

fn set_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (dst, word) in bytes[offset..].chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
}

fn buffer_range(srt: &[u8], slot: usize) -> Result<Range<u64>, String> {
    let [lo, hi, count, flags] = words(srt, slot * 16);
    let stride = hi >> 16;
    if [stride, count, flags] != BUFFERS[slot] {
        return Err(format!("CS12A4 V# {slot} differs from the checked layout"));
    }
    range(
        address([lo, hi & 0xffff]),
        u64::from(stride) * u64::from(count),
        4,
    )
}

fn image_layout(image: &TSharp) -> Result<tile::Layout, String> {
    let [_, high, extent, view, array, levels, metadata0, metadata1] = image.0;
    if [
        high & !0xff,
        extent,
        view,
        array,
        levels,
        metadata0,
        metadata1,
    ] != [0xc140_0000, 0x000b_0013, 0x9010_0204, 0, 0x0070_0000, 0, 0]
    {
        return Err("CS12A4 T# differs from the checked S_256B R32_UINT layout".into());
    }
    let format = tile::format(20).ok_or("CS12A4 R32_UINT format is unavailable")?;
    let layout = tile::Layout::new(&image.surface(format, 1, 1)?)?;
    if layout.total_size != 0x3c00 || layout.base_align != 256 {
        return Err("CS12A4 image footprint differs from the checked layout".into());
    }
    Ok(layout)
}

fn written_runs(written: &[bool]) -> Vec<Range<usize>> {
    let mut result = Vec::new();
    let mut start = 0;
    for chunk in written.chunk_by(|a, b| a == b) {
        let end = start + chunk.len();
        if chunk[0] {
            result.push(start * 4..end * 4);
        }
        start = end;
    }
    result
}

fn count_writes() -> Vec<Range<usize>> {
    // The image branch restores EXEC before the count store. Its 45-row limit
    // does not restrict the count pass, which uses the full 48 launched rows.
    let mut written = vec![false; COUNT_RECORDS];
    for z in 0..GROUPS[2] as usize {
        for y in 0..(GROUPS[1] * THREADS[1]) as usize {
            for x in 0..(GROUPS[0] * THREADS[0]) as usize {
                if let Some(record) = written.get_mut(z * y * x) {
                    *record = true;
                }
            }
        }
    }
    written_runs(&written)
}

fn image_writes(layout: &tile::Layout) -> Result<Vec<Range<usize>>, String> {
    let mut written = vec![false; layout.total_size as usize / 4];
    for y in 0..IMAGE_EXTENT[1] {
        for x in 0..IMAGE_EXTENT[0] {
            let offset = layout.offset(0, x, y, 0) as usize;
            let word = written
                .get_mut(offset / 4)
                .ok_or("CS12A4 image write exceeds its tiled backing")?;
            if *word || !offset.is_multiple_of(4) {
                return Err("CS12A4 tiled pixels alias or are misaligned".into());
            }
            *word = true;
        }
    }
    Ok(written_runs(&written))
}

pub fn prepare(
    request: &Request,
    shader: &[u8],
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if request.groups != GROUPS
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
        || request.user_data[4] != u32::from(ARGUMENT_ROW[0])
        || shader.len() != SHADER_DWORDS * 4
        || Sha256::digest(shader)[..] != SHADER_SHA
    {
        return Err("tile-list raster setup launch or code differs from CS12A4".into());
    }
    let native = crate::guest_buffer_dispatch::lower_exact(shader, 7)?;
    let [_, _, local_lo, local_hi, ..] = request.user_data;
    let local = range(address([local_lo, local_hi]), SRT_BYTES as u64, 8)?;
    let mut srt = [0; SRT_BYTES];
    read(local.start, &mut srt)?;
    let viewport = buffer_range(&srt, 0)?;
    let arguments = buffer_range(&srt, 1)?;
    let counts = buffer_range(&srt, 2)?;
    let image = TSharp(words(&srt, 0x30));
    let layout = image_layout(&image)?;
    let tile = range(
        image.base_field(),
        layout.total_size,
        u64::from(layout.base_align),
    )?;
    let regions = [&local, &viewport, &arguments, &counts, &tile];
    for (i, region) in regions.iter().enumerate() {
        if regions[..i].iter().any(|other| overlaps(region, other)) {
            return Err("CS12A4 output rows or immutable resources overlap".into());
        }
    }

    let mut viewport_values = [0; 8];
    read(
        viewport.start + VIEWPORT_OFFSET as u64,
        &mut viewport_values,
    )?;
    if words::<2>(&viewport_values, 0) != VIEWPORT {
        return Err("CS12A4 viewport differs from the captured 2560x1440 extent".into());
    }
    Ok(Plan {
        native,
        image,
        outputs: [arguments, counts, tile],
        writes: [vec![0..0x400], count_writes(), image_writes(&layout)?],
    })
}

fn verify_output(
    writes: &[Range<usize>],
    slot: usize,
    before: &[u8],
    after: &[u8],
) -> Result<(), String> {
    let mut expected = before.to_vec();
    for part in writes {
        if slot == 0 {
            for row in expected[part.clone()].chunks_exact_mut(ARGUMENT_ROW.len()) {
                row.copy_from_slice(&ARGUMENT_ROW);
            }
        } else {
            expected[part.clone()].fill(0);
        }
    }
    if expected.len() != after.len() {
        return Err(format!("CS12A4 output {slot} has an unexpected size"));
    }
    if let Some(offset) = expected.iter().zip(after).position(|(a, b)| a != b) {
        return Err(format!(
            "CS12A4 output {slot} differs from the checked stores at {offset:#x}: got {:02x}, expected {:02x}",
            after[offset], expected[offset]
        ));
    }
    Ok(())
}

fn native_buffer_va(address: u64, [stride, count, flags]: [u32; 3]) -> [u32; 4] {
    [
        address as u32,
        (address >> 32) as u32 | stride << 16,
        count,
        flags,
    ]
}

/// Run the authenticated original shader on private Radeon allocations. Publish
/// the returned bytes only after the ordered guest spans have been rechecked.
pub fn execute(device: &Device, plan: &Plan, previous: [&[u8]; 3]) -> Result<[Vec<u8>; 3], String> {
    let sizes = plan
        .outputs
        .each_ref()
        .map(|out| (out.end - out.start) as usize);
    if previous.each_ref().map(|bytes| bytes.len()) != sizes {
        return Err("CS12A4 requires all three complete ordered output preimages".into());
    }
    let mut buffers = [
        stage(device, sizes[0], Some(previous[0]))?,
        stage(device, sizes[1], Some(previous[1]))?,
        stage(device, sizes[2], Some(previous[2]))?,
    ];
    let addresses = buffers.each_ref().map(|buffer| buffer.va + BO_GUARD);
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    let root_va = root.va;
    range(root_va, root.size, 8)?;
    let root_data = root.try_bytes()?;
    root_data.fill(0);
    let viewport = root_va + NATIVE_VIEWPORT_BASE as u64;
    set_words(root_data, 0, &native_buffer_va(viewport, BUFFERS[0]));
    set_words(root_data, 0x10, &native_buffer_va(addresses[0], BUFFERS[1]));
    set_words(root_data, 0x20, &native_buffer_va(addresses[1], BUFFERS[2]));
    let mut image = plan.image.retargeted(addresses[2], tile::S_256B).0;
    image[2] |= 1 << 31;
    set_words(root_data, 0x30, &image);
    set_words(root_data, NATIVE_VIEWPORT_BASE + VIEWPORT_OFFSET, &VIEWPORT);
    let root_before = root_data.to_vec();

    let native: Vec<_> = plan
        .native
        .code
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let code = device.alloc_initialized(&native, DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: RSRC[0],
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: GROUPS,
        user_data: vec![
            0,
            0,
            root_va as u32,
            (root_va >> 32) as u32,
            u32::from(ARGUMENT_ROW[0]),
        ],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let wait = context.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &[&ib, &code, &root, &buffers[0], &buffers[1], &buffers[2]],
        Duration::from_secs(2),
    );
    if context.query_reset_flags()? != 0 || matches!(wait?, Wait::TimedOut) {
        return Err("CS12A4 native dispatch did not complete cleanly".into());
    }
    if root.try_bytes()? != root_before {
        return Err("CS12A4 modified its immutable descriptors or viewport".into());
    }
    let mut output = std::array::from_fn(|_| Vec::new());
    for (slot, buffer) in buffers.iter_mut().enumerate() {
        let bytes = readback(buffer, sizes[slot])?;
        verify_output(&plan.writes[slot], slot, previous[slot], bytes)?;
        output[slot] = bytes.to_vec();
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_count_includes_padded_launch_rows() {
        let writes = count_writes();
        assert_eq!(writes.iter().map(Range::len).sum::<usize>(), 20_198 * 4);
        assert_eq!(writes.last().unwrap().end, 230_207 * 4);
        // 47 * 47 * 47. None of its factor permutations fits y < 45.
        assert!(
            writes
                .iter()
                .any(|span| span.contains(&(47usize.pow(3) * 4)))
        );
        assert!(!writes.iter().any(|span| span.contains(&(230_399 * 4))));
    }

    #[test]
    fn changed_image_padding_and_omitted_stores_fail() {
        let image = TSharp([
            1,
            0xc140_0000,
            0x000b_0013,
            0x9010_0204,
            0,
            0x0070_0000,
            0,
            0,
        ]);
        let layout = image_layout(&image).unwrap();
        let writes = image_writes(&layout).unwrap();
        assert_eq!(writes.iter().map(Range::len).sum::<usize>(), 0x3840);
        let before = vec![0x93; layout.total_size as usize];
        let mut after = before.clone();
        for part in &writes {
            after[part.clone()].fill(0);
        }
        verify_output(&writes, 2, &before, &after).unwrap();
        let last = writes.last().unwrap().end;
        after[last] = 0;
        assert!(verify_output(&writes, 2, &before, &after).is_err());
        after[last] = before[last];
        after[writes[0].start] = before[writes[0].start];
        assert!(verify_output(&writes, 2, &before, &after).is_err());
    }
}
