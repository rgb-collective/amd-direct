use super::*;
use crate::{
    amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait},
    gfx,
    guest_resources::{Access, GuestSpan},
    guest_texture::TSharp,
    pm4, tile,
};
use std::time::Duration;

const R8_UNORM: u32 = 1;
const RG8_UNORM: u32 = 14;
const GUARD_BYTES: usize = 64 * 1024;
const GUARD: u8 = 0xa5;
const TIMEOUT: Duration = Duration::from_secs(2);
const LEVEL_ORDER: [u32; 4] = [0, 3, 2, 1];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    /// Unique physical output ranges in ascending guest address order.
    pub outputs: Vec<Range<u64>>,
    /// True when four mip views share one block that contains untouched bytes.
    pub requires_before: bool,
}

pub struct Output {
    pub guest_va: u64,
    pub guest_bytes: Vec<u8>,
}

struct Mip {
    level: u32,
    side: u32,
    range: Range<u64>,
}

struct Plan {
    views: Views,
    lowered: LoweredClear,
    format: &'static tile::Format,
    selectors: u32,
    layout: tile::Layout,
    mips: [Mip; 4],
}

fn range(address: u64, size: u64, alignment: u64) -> Result<Range<u64>, String> {
    let end = address.checked_add(size).filter(|&end| end <= VA_LIMIT);
    match end {
        Some(end) if address >= 4096 && address.is_multiple_of(alignment) && size != 0 => {
            Ok(address..end)
        }
        _ => Err(format!(
            "four-image clear address {address:#x}+{size:#x} is invalid"
        )),
    }
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn snapshot(span: GuestSpan<'_>, expected: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != expected.start
        || span.bytes.len() as u64 != expected.end - expected.start
    {
        return Err(format!(
            "four-image clear requires a complete ordered snapshot of {expected:x?}"
        ));
    }
    Ok(())
}

fn words<const N: usize>(input: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(input[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn plan(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Plan, String> {
    let lowered = lower(request, shader)?;
    snapshot(srt, &lowered.root)?;
    let [lo, hi] = words(&srt.bytes[SCALAR_POINTER_OFFSET..]);
    let scalar_root = u64::from(lo) | u64::from(hi) << 32;
    let scalar_object = range(scalar_root, (SCALAR_BYTE_OFFSET + SCALAR_BYTES) as u64, 8)?;
    let scalar_bytes = scalar_object.start + SCALAR_BYTE_OFFSET as u64..scalar_object.end;
    snapshot(constants, &scalar_bytes)?;
    let (base_side, levels, first_level, format_id, selectors, total_bytes, green) =
        match request.groups[0] {
            8 => (2048u32, 8u32, 4, RG8_UNORM, 0x22c, 0xab_0000, 0x3d70_f0f1),
            128 => (2048, 8, 0, RG8_UNORM, 0x22c, 0xab_0000, 0x3d70_f0f1),
            256 => (4096, 4, 0, R8_UNORM, 0x204, 0x154_0000, 0),
            _ => unreachable!("digest-bound launch"),
        };
    if words::<2>(constants.bytes) != [0x3f00_8081, green] {
        return Err("four-image clear scalar values differ from the captured fill".into());
    }
    let format = tile::format(format_id).ok_or("missing measured R8 or RG8 texture format")?;
    let surface = tile::Surface::new_2d(tile::R_X_64KB, format, base_side, base_side, 1, levels);
    let layout = tile::Layout::new(&surface)?;
    if layout.total_size != total_bytes || layout.base_align != GUARD_BYTES as u32 {
        return Err("four-image clear guest layout differs from the measured allocation".into());
    }
    let requires_before = first_level == 4;
    let base = TSharp(words(srt.bytes)).base_field();
    let allocation = range(base, total_bytes, GUARD_BYTES as u64)?;
    if overlap(&allocation, &lowered.root)
        || overlap(&allocation, &scalar_bytes)
        || overlap(&lowered.root, &scalar_bytes)
    {
        return Err("four-image clear image, SRT and scalars must be disjoint".into());
    }
    let dimension = base_side - 1;
    let mut mips = Vec::with_capacity(4);
    for (store, relative) in lowered.stores.iter().zip(LEVEL_ORDER) {
        let level = first_level + relative;
        let descriptor = words::<8>(&srt.bytes[store.descriptor_offset..]);
        if TSharp(descriptor).base_field() != base
            || descriptor[1] & !0xff != format_id << 20 | (dimension & 3) << 30
            || descriptor[2..]
                != [
                    dimension << 14 | dimension >> 2,
                    0x91b0_0000 | (level << 12) | (level << 16) | selectors,
                    0,
                    0x0070_0000 | ((levels - 1) << 4),
                    0,
                    0,
                ]
        {
            return Err(format!(
                "four-image clear mip {level} differs from the measured R_X view"
            ));
        }
        let side = base_side >> level;
        let mip = &layout.mips[level as usize];
        if store.extent != [side; 2]
            || [mip.width, mip.height] != store.extent
            || mip.in_tail != requires_before
            || if requires_before {
                mip.offset != 0 || mip.size != GUARD_BYTES as u64
            } else {
                [mip.pitch, mip.rows_padded] != [side; 2]
                    || mip.size != u64::from(side) * u64::from(side) * u64::from(format.bytes)
            }
        {
            return Err(format!(
                "four-image clear mip {level} has unexpected extent, padding or tail placement"
            ));
        }
        let range = range(base + mip.offset, mip.size, GUARD_BYTES as u64)?;
        if range.end > allocation.end {
            return Err("four-image clear mip storage exceeds its allocation".into());
        }
        mips.push(Mip { level, side, range });
    }
    let mips: [Mip; 4] = mips.try_into().ok().unwrap();
    let mut outputs: Vec<_> = mips.iter().map(|mip| mip.range.clone()).collect();
    outputs.sort_unstable_by_key(|output| (output.start, output.end));
    outputs.dedup();
    if outputs.len() != if requires_before { 1 } else { 4 }
        || outputs
            .windows(2)
            .any(|adjacent| overlap(&adjacent[0], &adjacent[1]))
    {
        return Err("four-image clear output spans alias outside the measured tail".into());
    }
    if requires_before {
        let count = GUARD_BYTES / format.bytes as usize;
        let mut occupied = vec![false; count];
        for mip in &mips {
            for y in 0..mip.side {
                for x in 0..mip.side {
                    let texel = layout.offset(mip.level, x, y, 0) as usize / format.bytes as usize;
                    let used = occupied
                        .get_mut(texel)
                        .ok_or("four-image clear mip tail overruns its block")?;
                    if std::mem::replace(used, true) {
                        return Err("four-image clear tail views overlap at the texel level".into());
                    }
                }
            }
        }
    }
    Ok(Plan {
        views: Views {
            outputs,
            requires_before,
        },
        lowered,
        format,
        selectors,
        layout,
        mips,
    })
}

/// Check the original program, dispatch, root, scalar pair and precise guest output storage.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
) -> Result<Views, String> {
    Ok(plan(request, shader, srt, constants)?.views)
}

struct NativeImage<'d> {
    buffer: Buffer<'d>,
    descriptor: [u32; 8],
    pitch_bytes: usize,
    row_bytes: usize,
    rows: usize,
}

impl<'d> NativeImage<'d> {
    fn new(device: &'d Device, plan: &Plan, mip: &Mip) -> Result<Self, String> {
        let side = mip.side;
        let surface = tile::Surface::new_2d(tile::LINEAR, plan.format, side, side, 1, 1);
        let layout = tile::Layout::new(&surface)?;
        let pitch_bytes = (layout.mips[0].pitch * plan.format.bytes) as usize;
        let row_bytes = (side * plan.format.bytes) as usize;
        let rows = side as usize;
        if pitch_bytes < row_bytes || layout.total_size != (rows * pitch_bytes) as u64 {
            return Err(
                "four-image clear native pitch differs from the checked linear shape".into(),
            );
        }
        let mut buffer = device.alloc(layout.total_size + 2 * GUARD_BYTES as u64, DOMAIN_GTT)?;
        range(buffer.va, buffer.size, GUARD_BYTES as u64)?;
        buffer.try_bytes()?.fill(GUARD);
        let base = buffer.va + GUARD_BYTES as u64;
        let last = side - 1;
        let descriptor = [
            (base >> 8) as u32,
            (base >> 40) as u32 | plan.format.number << 20 | (last & 3) << 30,
            1 << 31 | last << 14 | last >> 2,
            9 << 28 | plan.selectors,
            0,
            4 << 20,
            0,
            0,
        ];
        Ok(Self {
            buffer,
            descriptor,
            pitch_bytes,
            row_bytes,
            rows,
        })
    }

    fn verify(&mut self, expected: &[u8], level: u32) -> Result<Vec<u8>, String> {
        let memory = self.buffer.try_bytes()?;
        let end = GUARD_BYTES + self.rows * self.pitch_bytes;
        if memory[..GUARD_BYTES]
            .iter()
            .chain(&memory[end..])
            .any(|&b| b != GUARD)
        {
            return Err(format!(
                "native four-image clear mip {level} changed an allocation guard"
            ));
        }
        for (y, row) in memory[GUARD_BYTES..end]
            .chunks_exact(self.pitch_bytes)
            .enumerate()
        {
            if row[self.row_bytes..].iter().any(|&b| b != GUARD) {
                return Err(format!(
                    "native four-image clear mip {level} changed row {y} padding"
                ));
            }
            if let Some((x, actual)) = row[..self.row_bytes]
                .chunks_exact(expected.len())
                .enumerate()
                .find(|(_, pixel)| *pixel != expected)
            {
                return Err(format!(
                    "native four-image clear mip {level} ({x},{y}) got {actual:02x?}, expected {expected:02x?}"
                ));
            }
        }
        Ok(memory[GUARD_BYTES..GUARD_BYTES + expected.len()].to_vec())
    }
}

fn verify_snapshots(plan: &Plan, before: &[GuestSpan<'_>]) -> Result<(), String> {
    if !plan.views.requires_before && before.is_empty() {
        return Ok(());
    }
    if before.len() != plan.views.outputs.len() {
        return Err(
            "four-image clear requires a complete ordered snapshot of each preserved block".into(),
        );
    }
    for (&span, range) in before.iter().zip(&plan.views.outputs) {
        snapshot(span, range)?;
    }
    Ok(())
}

/// Run the original shader on private replicas of the four selected mip views. Fully covered
/// mips need no before snapshot, while the shared tail needs its entire ordered 64 KiB block.
/// Return only the validated guest write ranges, after checking the native pixels and guards.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    constants: GuestSpan<'_>,
    output_before: &[GuestSpan<'_>],
) -> Result<Vec<Output>, String> {
    let plan = plan(request, shader, srt, constants)?;
    verify_snapshots(&plan, output_before)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut images = plan
        .mips
        .iter()
        .map(|mip| NativeImage::new(device, &plan, mip))
        .collect::<Result<Vec<_>, _>>()?;
    let mut scalar = device.alloc(4096, DOMAIN_GTT)?;
    range(scalar.va, scalar.size, 8)?;
    scalar.try_bytes()?[SCALAR_BYTE_OFFSET..SCALAR_BYTE_OFFSET + SCALAR_BYTES]
        .copy_from_slice(constants.bytes);
    let mut root = device.alloc(4096, DOMAIN_GTT)?;
    range(root.va, root.size, 8)?;
    let root_words = root.try_dwords()?;
    for (store, image) in plan.lowered.stores.iter().zip(&images) {
        let offset = store.descriptor_offset / 4;
        root_words[offset..offset + 8].copy_from_slice(&image.descriptor);
    }
    root_words[SCALAR_POINTER_OFFSET / 4..ROOT_BYTES / 4]
        .copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);
    let mut code = device.alloc(4096, DOMAIN_GTT)?;
    range(code.va, code.size, 256)?;
    let native_code = code.try_dwords()?;
    native_code.fill(0xbf9f_0000);
    native_code[..plan.lowered.shader.code.len()].copy_from_slice(&plan.lowered.shader.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(plan.lowered.shader.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: vec![root.va as u32, (root.va >> 32) as u32],
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut bos = vec![&ib, &code, &root, &scalar];
    bos.extend(images.iter().map(|image| &image.buffer));
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bos, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native four-image clear did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    let texel_bytes = plan.format.bytes as usize;
    // The captured R scalar quantizes to 128. For RG8, the first view gets 15
    // in G; the other three store trunc(255*G)&0xf0 scaled back to UNORM.
    let mut sampled = Vec::with_capacity(4);
    for (index, (image, mip)) in images.iter_mut().zip(&plan.mips).enumerate() {
        let expected = [128, if index == 0 { 15 } else { 0 }];
        sampled.push(image.verify(&expected[..texel_bytes], mip.level)?);
    }
    Ok(writeback(&plan, output_before, &sampled))
}

fn writeback(plan: &Plan, output_before: &[GuestSpan<'_>], sampled: &[Vec<u8>]) -> Vec<Output> {
    let texel_bytes = plan.format.bytes as usize;
    if plan.views.requires_before {
        let mut guest_bytes = output_before[0].bytes.to_vec();
        for (mip, texel) in plan.mips.iter().zip(sampled) {
            for y in 0..mip.side {
                for x in 0..mip.side {
                    let offset = plan.layout.offset(mip.level, x, y, 0) as usize;
                    guest_bytes[offset..offset + texel_bytes].copy_from_slice(texel);
                }
            }
        }
        return vec![Output {
            guest_va: plan.views.outputs[0].start,
            guest_bytes,
        }];
    }
    let mut outputs: Vec<_> = plan
        .mips
        .iter()
        .zip(sampled)
        .map(|(mip, texel)| Output {
            guest_va: mip.range.start,
            // The shader readback proved that every physical texel is the same; no padding is left.
            guest_bytes: texel.repeat((mip.range.end - mip.range.start) as usize / texel_bytes),
        })
        .collect();
    outputs.sort_unstable_by_key(|output| output.guest_va);
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    #[ignore = "requires the private UkfJha image-clear captures"]
    fn validates_all_measured_mips_and_merges_one_tail_without_clobbering_padding() {
        let archive = std::path::PathBuf::from(
            std::env::var_os("AMD_DIRECT_MULTI_CLEAR_CAPTURE")
                .expect("AMD_DIRECT_MULTI_CLEAR_CAPTURE"),
        );
        let full_rg = [
            (0x10000, 0x20000),
            (0x30000, 0x80000),
            (0xb0000, 0x200000),
            (0x2b0000, 0x800000),
        ];
        let tail_rg = [(0, 0x10000)];
        let full_r = [
            (0, 0x40000),
            (0x40000, 0x100000),
            (0x140000, 0x400000),
            (0x540000, 0x1000000),
        ];
        for (dir, groups, root, scalars, allocation, spans) in [
            (
                "compute-00-00104bbe0080-00c3",
                128,
                0x104bbfea28,
                0x104bbfeac8,
                0x10bfd40000,
                full_rg.as_slice(),
            ),
            (
                "compute-01-00104bbe0080-00cc",
                8,
                0x104bbfe968,
                0x104bbfea08,
                0x10bfd40000,
                tail_rg.as_slice(),
            ),
            (
                "compute-02-00104bbe0080-010f",
                256,
                0x104bbfe788,
                0x104bbfe828,
                0x10c2000000,
                full_r.as_slice(),
            ),
        ] {
            let dir = archive.join(dir);
            let shader = std::fs::read(dir.join("CS_0d5b15f9e3a2c2d9.bin")).unwrap();
            let mut srt = std::fs::read(dir.join("multi-mip-clear-srt.bin")).unwrap();
            let constants =
                std::fs::read(dir.join("multi-mip-clear-constants-plus-0018.bin")).unwrap();
            let request = Request {
                groups: [groups, groups, 1],
                threads: THREADS,
                initiator: INITIATOR,
                rsrc1: RSRC[0],
                rsrc2: RSRC[1],
                rsrc3: RSRC[2],
                user_data: [root as u32, (root >> 32) as u32],
            };
            let bound = plan(
                &request,
                &shader,
                span(root, &srt),
                span(scalars, &constants),
            )
            .unwrap();
            let expected: Vec<_> = spans
                .iter()
                .map(|&(offset, bytes)| allocation + offset..allocation + offset + bytes)
                .collect();
            assert_eq!(bound.views.outputs, expected);
            assert_eq!(bound.views.requires_before, groups == 8);
            if groups == 8 {
                assert!(verify_snapshots(&bound, &[]).is_err());
                let sentinel = [0x92; GUARD_BYTES];
                let initial = [span(allocation, &sentinel)];
                verify_snapshots(&bound, &initial).unwrap();
                let sampled = [vec![128, 15], vec![128, 0], vec![128, 0], vec![128, 0]];
                let output = writeback(&bound, &initial, &sampled);
                assert_eq!(output.len(), 1);
                assert_eq!(output[0].guest_va, allocation);
                let physical = &output[0].guest_bytes;
                assert_eq!(physical.iter().filter(|&&byte| byte == 0x92).count(), 22016);
                for (mip, value) in bound.mips.iter().zip(&sampled) {
                    for y in 0..mip.side {
                        for x in 0..mip.side {
                            let offset = bound.layout.offset(mip.level, x, y, 0) as usize;
                            assert_eq!(&physical[offset..offset + 2], value);
                        }
                    }
                }
            } else {
                verify_snapshots(&bound, &[]).unwrap();
            }
            srt[0x20] ^= 1; // Alter one base address while its other views remain unchanged.
            assert!(
                validate(
                    &request,
                    &shader,
                    span(root, &srt),
                    span(scalars, &constants)
                )
                .is_err()
            );
        }
    }
}
