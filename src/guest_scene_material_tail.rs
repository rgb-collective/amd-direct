//! Exact E4EB lighting material evaluation with two fenced output record planes.
//!
//! The reader owns guest snapshot provenance. It supplies the reciprocal and
//! completed lighting image under separate tags, and the remaining inputs as
//! immutable capture windows. The plan carries only validated private bindings.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_texture::{PixelSource, TSharp, TargetSource, TextureUpload};
pub use crate::guest_volume::Request;
use crate::{gfx, isa::rdna2, pm4, tile};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range, sync::OnceLock, time::Duration};

pub const SHADER_DWORDS: usize = 3536;
pub const SHADER_BYTES: usize = SHADER_DWORDS * 4;
const THREADS: [u32; 3] = [32, 1, 1];
const OUTPUT_RECORD_BYTES: usize = 16;
/// Size of each written plane for the original five-workgroup launch.
pub const OUTPUT_BYTES: usize = 5 * THREADS[0] as usize * OUTPUT_RECORD_BYTES;
const OUTPUT_CAPACITY: usize = 384 * OUTPUT_RECORD_BYTES;
const GUARD_BYTES: usize = 4096;
const RSRC: [u32; 3] = [0x402c030f, 0x1008c, 0];
const NATIVE_RSRC1: u32 = 0x402c0310;
const ROOT_BYTES: [usize; 3] = [0x20, 0x1060, 0x88];

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadKind {
    Ordinary = 0,
    Reciprocal = 2,
    LightingExpand = 10,
}

pub struct Plan {
    code: &'static rdna2::Lowered,
    groups: [u32; 3],
    bindings: Vec<Binding>,
    dynamic: Dynamic,
    outputs: [Range<u64>; 2],
    output_vsharps: [[u32; 4]; 2],
    active: [usize; 2],
}

impl Plan {
    /// In shader write order, local +0x60 followed by local +0x50.
    pub fn outputs(&self) -> [Range<u64>; 2] {
        self.outputs.clone()
    }
}

#[derive(Clone, Copy)]
struct Location {
    root: usize,
    offset: usize,
}
enum Target {
    Address,
    VSharp([u32; 4]),
    TSharp(TSharp),
}
struct Binding {
    slot: Location,
    target: Target,
    bytes: Vec<u8>,
}
struct Dynamic {
    desc: [u32; 4],
    images: BTreeMap<usize, DynamicImage>,
}
struct DynamicImage {
    channels: u8,
    binding: Binding,
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}
fn encoded(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
fn put(bytes: &mut [u8], offset: usize, values: &[u32]) {
    for (word, value) in bytes[offset..][..4 * values.len()]
        .chunks_exact_mut(4)
        .zip(values)
    {
        word.copy_from_slice(&value.to_le_bytes());
    }
}
fn address([lo, hi]: [u32; 2]) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}
fn addr_words(base: u64) -> [u32; 2] {
    [base as u32, (base >> 32) as u32]
}
fn overlaps(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}
fn span(base: u64, offset: usize, bytes: usize, alignment: u64) -> Result<Range<u64>, String> {
    if base < 4096 || !base.is_multiple_of(alignment) || bytes == 0 {
        return Err(format!(
            "E4EB invalid aligned address {base:#x} + {offset:#x}, length {bytes:#x}"
        ));
    }
    let end = base
        .checked_add(offset as u64 + bytes as u64)
        .filter(|&end| end <= 1 << 48)
        .ok_or("E4EB resource exceeds the 48-bit address space")?;
    Ok(base + offset as u64..end)
}

fn shader(guest: &[u8]) -> Result<&'static rdna2::Lowered, String> {
    static CODE: OnceLock<Result<rdna2::Lowered, String>> = OnceLock::new();
    if guest.len() != SHADER_BYTES
        || format!("{:x}", Sha256::digest(guest))
            != "a313fd9fcb4bacb83bd57072f61bbcce1da902cb4569d44572618703e65a92e9"
    {
        return Err("unsupported E4EB shader".into());
    }
    CODE.get_or_init(|| {
        let words = guest
            .chunks_exact(4)
            .map(|b| words::<1>(b)[0])
            .collect::<Vec<_>>();
        let lower = rdna2::lower(&words)?;
        rdna2::verify(&words, &lower)?;
        if (
            lower.code.len(),
            lower.vgprs,
            lower.mads,
            lower.branches,
            lower.pc_relocs,
            lower.image_sample_adjustments,
        ) != (4640, 65, 424, 76, 0, 0)
            || !lower.islands.is_empty()
        {
            return Err("E4EB lowering differs from the verified shader".into());
        }
        Ok(lower)
    })
    .as_ref()
    .map_err(Clone::clone)
}

struct Capture<F> {
    read: F,
    roots: [u64; 3],
    immutable: Vec<Range<u64>>,
}
impl<F: FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>> Capture<F> {
    fn fetch(&mut self, range: Range<u64>, kind: ReadKind) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0; (range.end - range.start) as usize];
        (self.read)(kind, range.start, &mut bytes)
            .map_err(|err| format!("E4EB {kind:?} range {range:#x?}: {err}"))?;
        self.immutable.push(range);
        Ok(bytes)
    }

    fn root(&mut self, slot: Location, size: usize) -> Result<Vec<u8>, String> {
        self.fetch(
            span(self.roots[slot.root], slot.offset, size, 8)?,
            ReadKind::Ordinary,
        )
    }

    fn vsharp(
        &mut self,
        slot: Location,
        shape: [u32; 3],
    ) -> Result<([u32; 4], Range<u64>), String> {
        let [low, high, count, flags] = words(&self.root(slot, 16)?);
        if [high >> 16, count, flags] != shape {
            return Err(format!(
                "E4EB invalid V# at root {} +{:#x}: {:x?}",
                slot.root,
                slot.offset,
                [low, high, count, flags]
            ));
        }
        let base = address([low, high & 0xffff]);
        let range = span(base, 0, ((high >> 16) * count) as usize, 4)?;
        Ok(([low, high, count, flags], range))
    }

    fn buffer(
        &mut self,
        slot: Location,
        shape: [u32; 3],
        offset: usize,
        size: usize,
        kind: ReadKind,
    ) -> Result<Binding, String> {
        let (desc, range) = self.vsharp(slot, shape)?;
        let actual = span(range.start, offset, size, 4)?;
        if actual.end > range.end {
            return Err("E4EB buffer window exceeds its V#".into());
        }
        let mut bytes = vec![0; (range.end - range.start) as usize];
        bytes[offset..][..size].copy_from_slice(&self.fetch(actual, kind)?);
        self.immutable.push(range);
        Ok(Binding {
            slot,
            target: Target::VSharp(desc),
            bytes,
        })
    }

    fn pointer(&mut self, slot: Location, offset: usize, size: usize) -> Result<Binding, String> {
        let base = address(words(&self.root(slot, 8)?));
        let actual = self.fetch(span(base, offset, size, 8)?, ReadKind::Ordinary)?;
        let mut bytes = vec![0; offset + size];
        bytes[offset..].copy_from_slice(&actual);
        Ok(Binding {
            slot,
            target: Target::Address,
            bytes,
        })
    }

    fn image(
        &mut self,
        slot: Location,
        desc: TSharp,
        fields: [u32; 7],
        size: usize,
        kind: ReadKind,
    ) -> Result<Binding, String> {
        if texture_fields(desc) != fields {
            return Err(format!(
                "E4EB invalid T# at root {} +{:#x}: {:x?}",
                slot.root, slot.offset, desc.0
            ));
        }
        let alignment = image_alignment(desc);
        let bytes = self.fetch(span(desc.base_field(), 0, size, alignment)?, kind)?;
        if desc.format() == 181 {
            let upload = bc7(desc, &bytes)?;
            if upload.bytes().len() != size {
                return Err("E4EB compressed image allocation differs".into());
            }
        } else {
            let surface = desc.surface(
                tile::format(desc.format()).ok_or("E4EB unsupported tile format")?,
                desc.max_mip() + 1,
                1,
            )?;
            let layout = tile::Layout::new(&surface)?;
            if layout.total_size != size as u64 || alignment % u64::from(layout.base_align) != 0 {
                return Err(format!(
                    "E4EB image allocation differs at +{:#x}: {}",
                    slot.offset, layout.total_size
                ));
            }
        }
        Ok(Binding {
            slot,
            target: Target::TSharp(desc),
            bytes,
        })
    }
}
const SHARED_IMAGES: [(usize, [u32; 7], usize, ReadKind); 5] = [
    (
        0x620,
        [0xc4700000, 0x001fc01f, 0xd0100fac, 6, 0x00700000, 0, 0],
        917504,
        ReadKind::LightingExpand,
    ),
    (
        0x960,
        [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0],
        4096,
        ReadKind::Ordinary,
    ),
    (
        0xa20,
        [0xc0d00000, 0x027fc13f, 0x90100204, 0, 0x00700000, 0, 0],
        6553600,
        ReadKind::Ordinary,
    ),
    (
        0xbc0,
        [0xc4700000, 0x005fc05f, 0x90140fac, 0, 0x00700040, 0, 0],
        1571328,
        ReadKind::Ordinary,
    ),
    (
        0x1040,
        [0xc3200000, 3, 0x80000fac, 0, 0x00700000, 0, 0],
        256,
        ReadKind::Ordinary,
    ),
];
const DYNAMIC_IMAGES: [(u8, [u32; 7], usize); 4] = [
    (0b11, [0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0], 4096),
    (
        0b10,
        [0xc0d00000, 0x007fc07f, 0x90500204, 0, 0x00700000, 0, 0],
        524288,
    ),
    (
        0b01,
        [0xcb500000, 0x007fc07f, 0x90500fac, 0, 0x00700000, 0, 0],
        262144,
    ),
    (
        0b01,
        [0xc3800000, 0x003fc03f, 0x90900fac, 0, 0x00700000, 0, 0],
        262144,
    ),
];

fn texture_fields(desc: TSharp) -> [u32; 7] {
    let [_, high, extent, controls, depth, misc, meta0, meta1] = desc.0;
    [high & !0xff, extent, controls, depth, misc, meta0, meta1]
}

fn image_alignment(desc: TSharp) -> u64 {
    match desc.tile_mode() {
        tile::S_4KB => 4096,
        tile::S_64KB => 65536,
        _ => 256,
    }
}

fn bc7(desc: TSharp, bytes: &[u8]) -> Result<TextureUpload<'_>, String> {
    TextureUpload::new_bc7_packed(
        desc.0,
        TargetSource {
            guest_base: desc.base_field(),
            width: 512,
            height: 512,
            pixels: PixelSource::GuestTiled(bytes),
        },
    )
}
fn validate_records(
    buffer: &Binding,
    active: usize,
    dynamic: &mut BTreeMap<usize, DynamicImage>,
    table: &Range<u64>,
    capture: &mut Capture<impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>>,
) -> Result<(), String> {
    for record in buffer.bytes.chunks_exact(128).take(active) {
        let flags = words::<1>(&record[0x40..])[0];
        let index = words::<1>(&record[0x44..])[0];
        let light = words::<1>(&record[0x70..])[0];
        if !matches!((flags, index), (0x20, u32::MAX) | (0x86, 0))
            || light != 0x1fff
            || !words::<4>(&record[0x50..])
                .into_iter()
                .all(|w| f32::from_bits(w).is_finite())
        {
            return Err(format!(
                "E4EB unsupported active material record ({flags:#x}, {index:#x}, {light:#x})"
            ));
        }
        for (channel, id) in words::<2>(&record[0x74..]).into_iter().enumerate() {
            if u64::from(id) >= (table.end - table.start) / 32 {
                return Err(format!(
                    "E4EB texture slot {id} exceeds its checked descriptor table"
                ));
            }
            let id = id as usize;
            let channel_bit = 1 << channel;
            if let std::collections::btree_map::Entry::Vacant(entry) = dynamic.entry(id) {
                let desc = TSharp(words(
                    &capture.fetch(span(table.start, id * 32, 32, 32)?, ReadKind::Ordinary)?,
                ));
                let (channels, fields, size) = DYNAMIC_IMAGES
                    .iter()
                    .copied()
                    .find(|&(channels, fields, _)| {
                        channels & channel_bit != 0 && fields == texture_fields(desc)
                    })
                    .ok_or_else(|| {
                        format!(
                            "E4EB unverified texture at slot {id}, channel {channel}: {:x?}",
                            desc.0
                        )
                    })?;
                let binding = capture.image(
                    Location {
                        root: 0,
                        offset: id * 32,
                    },
                    desc,
                    fields,
                    size,
                    ReadKind::Ordinary,
                )?;
                entry.insert(DynamicImage { channels, binding });
            } else if dynamic[&id].channels & channel_bit == 0 {
                return Err(format!(
                    "E4EB texture slot {id} cannot serve material channel {channel}"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_dynamic_textures_by_descriptor_and_channel() {
        let table = 0x100000..0x500000;
        let color = 0x2000000u64;
        let height = 0x3000000u64;
        let color_index = 123usize;
        let height_index = 268usize;
        let color_descriptor = [0x20000, 0x03800000, 0, 0x90500fac, 0, 0x00700000, 0, 0];
        let height_descriptor = [
            0x30000, 0xc0d00000, 0x007fc07f, 0x90500204, 0, 0x00700000, 0, 0,
        ];
        let mut capture = Capture {
            read: |kind, address, target: &mut [u8]| {
                assert_eq!(kind, ReadKind::Ordinary);
                if address == table.start + (color_index * 32) as u64 {
                    target.copy_from_slice(&encoded(&color_descriptor));
                } else if address == table.start + (height_index * 32) as u64 {
                    target.copy_from_slice(&encoded(&height_descriptor));
                } else if (address, target.len()) == (color, 4096)
                    || (address, target.len()) == (height, 524288)
                {
                    target.fill(0xa5);
                } else {
                    return Err(format!("unexpected material read {address:#x}"));
                }
                Ok(())
            },
            roots: [0; 3],
            immutable: Vec::new(),
        };
        let mut records = Binding {
            slot: Location {
                root: 2,
                offset: 0x20,
            },
            target: Target::Address,
            bytes: vec![0; 128],
        };
        put(&mut records.bytes, 0x40, &[0x20, u32::MAX]);
        put(
            &mut records.bytes,
            0x70,
            &[0x1fff, color_index as u32, height_index as u32],
        );
        let mut dynamic = BTreeMap::new();
        validate_records(&records, 1, &mut dynamic, &table, &mut capture).unwrap();
        assert_eq!(
            dynamic.keys().copied().collect::<Vec<_>>(),
            [color_index, height_index]
        );

        put(
            &mut records.bytes,
            0x74,
            &[height_index as u32, color_index as u32],
        );
        assert!(validate_records(&records, 1, &mut dynamic, &table, &mut capture).is_err());
        put(&mut records.bytes, 0x74, &[0x20000, height_index as u32]);
        assert!(validate_records(&records, 1, &mut dynamic, &table, &mut capture).is_err());
    }
}

/// Validates the captured launch and takes ownership of its checked read closure.
pub fn prepare(
    request: &Request,
    guest: &[u8],
    read: impl FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>,
) -> Result<Plan, String> {
    if !matches!(request.groups, [1 | 2 | 4 | 5, 1, 1])
        || request.threads != THREADS
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2, request.rsrc3] != RSRC
    {
        return Err("E4EB unsupported dispatch".into());
    }
    let code = shader(guest)?;
    let roots =
        std::array::from_fn(|i| address([request.user_data[2 * i], request.user_data[2 * i + 1]]));
    let mut capture = Capture {
        read,
        roots,
        immutable: Vec::new(),
    };
    let local = |offset| Location { root: 2, offset };
    let shared = |offset| Location { root: 1, offset };
    let table_slot = Location {
        root: 0,
        offset: 0x10,
    };
    let (table_desc, table_range) = capture.vsharp(table_slot, [32, 0x20000, 0x5204])?;
    let counts = capture.buffer(local(0x30), [4, 2, 0x5204], 0, 8, ReadKind::Ordinary)?;
    let active = words::<2>(&counts.bytes).map(|n| n as usize);
    let launched_records = (request.groups[0] * THREADS[0]) as usize;
    if active.into_iter().any(|n| n > launched_records) {
        return Err("E4EB material record count exceeds launch".into());
    }
    let (first_desc, first) = capture.vsharp(local(0x60), [16, 384, 0x5204])?;
    let (second_desc, second) = capture.vsharp(local(0x50), [16, 384, 0x5204])?;
    let mut bindings = vec![counts];
    for (offset, shape, start, size, kind) in [
        (0, [1, 0x154, 0x30005004], 0x12c, 16, ReadKind::Ordinary),
        (0x10, [56, 128, 0x5204], 0, 7168, ReadKind::Ordinary),
    ] {
        bindings.push(capture.buffer(local(offset), shape, start, size, kind)?);
    }
    for (offset, start, size) in [(0x70, 0x210, 48), (0x78, 0xc0, 16), (0x80, 0, 28)] {
        bindings.push(capture.pointer(local(offset), start, size)?);
    }
    for (offset, shape, start, size, kind) in [
        (0x30, [4, 0x28000, 0x14204], 0, 655360, ReadKind::Ordinary),
        (0x150, [16, 1, 0x5204], 8, 4, ReadKind::Reciprocal),
        (0x160, [0x7fc, 1, 0x5204], 0, 2044, ReadKind::Ordinary),
        (0x250, [56, 1, 0x5204], 0, 56, ReadKind::Ordinary),
    ] {
        let binding = capture.buffer(shared(offset), shape, start, size, kind)?;
        // The 32³ volume index visits at most five layers. Its packed entry
        // supplies a 17-bit index into the one-record coefficient V#.
        if (offset == 0x160
            && (words::<1>(&binding.bytes[0x730..]) != [5]
                || words::<2>(&binding.bytes[0x58c..]) != [32, 32]))
            || (offset == 0x30
                && binding
                    .bytes
                    .chunks_exact(4)
                    .any(|word| words::<1>(word)[0] & 0x1ffff != 0))
        {
            return Err(format!(
                "E4EB unverified coefficient table interpretation at shared +{offset:#x}"
            ));
        }
        bindings.push(binding);
    }
    for (offset, fields, size, kind) in SHARED_IMAGES {
        let slot = shared(offset);
        let desc = TSharp(words(&capture.root(slot, 32)?));
        bindings.push(capture.image(slot, desc, fields, size, kind)?);
    }
    let mut dynamic = BTreeMap::new();
    for (offset, count) in [(0x20, active[0]), (0x40, active[1])] {
        // Zero active lanes skip this input table. The restored EXEC still stores zero output rows.
        if count == 0 {
            continue;
        }
        let records = capture.buffer(
            local(offset),
            [128, count as u32, 0x5204],
            0,
            count * 128,
            ReadKind::Ordinary,
        )?;
        validate_records(&records, count, &mut dynamic, &table_range, &mut capture)?;
        bindings.push(records);
    }
    capture.immutable.push(table_range);
    if overlaps(&first, &second)
        || [&first, &second].into_iter().any(|output| {
            capture
                .immutable
                .iter()
                .any(|input| overlaps(output, input))
        })
    {
        return Err("E4EB writable backing aliases another buffer".into());
    }
    // The shader stores a full record at TGID_X * 32 + TID_X after restoring EXEC.
    let written_bytes = (launched_records * OUTPUT_RECORD_BYTES) as u64;
    Ok(Plan {
        code,
        groups: request.groups,
        bindings,
        dynamic: Dynamic {
            desc: table_desc,
            images: dynamic,
        },
        outputs: [
            first.start..first.start + written_bytes,
            second.start..second.start + written_bytes,
        ],
        output_vsharps: [first_desc, second_desc],
        active,
    })
}

struct Guarded<'d> {
    buffer: Buffer<'d>,
    offset: usize,
    size: usize,
}
impl<'d> Guarded<'d> {
    fn new(device: &'d Device, bytes: &[u8]) -> Result<Self, String> {
        Self::aligned(device, bytes, GUARD_BYTES as u64)
    }
    fn aligned(device: &'d Device, bytes: &[u8], alignment: u64) -> Result<Self, String> {
        let mut buffer = device.alloc(
            (2 * GUARD_BYTES + bytes.len()) as u64 + alignment - 1,
            DOMAIN_GTT,
        )?;
        let inner = (buffer.va + GUARD_BYTES as u64).next_multiple_of(alignment);
        let offset = (inner - buffer.va) as usize;
        span(buffer.va, offset, bytes.len(), 4096)?;
        let map = buffer.try_bytes()?;
        map.fill(0xe4);
        map[offset..][..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            buffer,
            offset,
            size: bytes.len(),
        })
    }
    fn va(&self) -> u64 {
        self.buffer.va + self.offset as u64
    }
    fn checked(&mut self) -> Result<&[u8], String> {
        let map = self.buffer.try_bytes()?;
        let end = self.offset + self.size;
        if map[..self.offset]
            .iter()
            .chain(&map[end..])
            .any(|&b| b != 0xe4)
        {
            return Err("E4EB changed a native allocation guard".into());
        }
        Ok(&map[self.offset..end])
    }
}
fn rebase(mut desc: [u32; 4], va: u64) -> [u32; 4] {
    let [low, high] = addr_words(va);
    desc[0] = low;
    desc[1] = (desc[1] & !0xffff) | high;
    desc
}
impl Binding {
    fn mount<'d>(&self, device: &'d Device, root: &mut [u8]) -> Result<Guarded<'d>, String> {
        let alignment = match self.target {
            Target::TSharp(desc) => image_alignment(desc).max(4096),
            _ => 4096,
        };
        let bo = Guarded::aligned(device, &self.bytes, alignment)?;
        let offset = self.slot.offset;
        match self.target {
            Target::Address => put(root, offset, &addr_words(bo.va())),
            Target::VSharp(desc) => put(root, offset, &rebase(desc, bo.va())),
            Target::TSharp(desc) => {
                let words = if desc.format() == 181 {
                    bc7(desc, &self.bytes)?.descriptor_at(bo.va(), self.bytes.len() as u64)?
                } else {
                    let mut normal = desc.retargeted(bo.va(), desc.tile_mode()).0;
                    normal[2] |= 1 << 31;
                    normal
                };
                put(root, offset, &words);
            }
        }
        Ok(bo)
    }
}

/// Runs against private buffers. The caller publishes both returned prefixes
/// together after a successful fence and verification.
pub fn execute(
    device: &Device,
    plan: &Plan,
    output_before: [&[u8]; 2],
) -> Result<[Vec<u8>; 2], String> {
    let written_bytes = (plan.outputs[0].end - plan.outputs[0].start) as usize;
    if !output_before
        .into_iter()
        .all(|bytes| bytes.len() == written_bytes)
    {
        return Err(format!(
            "E4EB output preimages must be exact {written_bytes}-byte prefixes"
        ));
    }
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let mut roots = ROOT_BYTES.map(|size| vec![0; size]);
    let mut bindings = Vec::new();
    for binding in &plan.bindings {
        bindings.push((
            binding,
            binding.mount(device, &mut roots[binding.slot.root])?,
        ));
    }
    // Keep the declared 4 MiB index domain and fill only records proven
    // reachable by the active material lanes.
    let mut native_table = vec![0; 0x20000 * 32];
    for image in plan.dynamic.images.values() {
        let binding = &image.binding;
        bindings.push((binding, binding.mount(device, &mut native_table)?));
    }
    let mut table = Guarded::new(device, &native_table)?;
    put(&mut roots[0], 0x10, &rebase(plan.dynamic.desc, table.va()));
    let mut outputs = Vec::new();
    let mut expected = Vec::new();
    // Both stores clear inactive records within the launch. Keep every byte
    // beyond the launch guarded, including the unwritten V# capacity.
    for (i, (slot, before)) in [0x60, 0x50].into_iter().zip(output_before).enumerate() {
        let mut full = vec![0x65 + i as u8; OUTPUT_CAPACITY];
        full[..written_bytes].copy_from_slice(before);
        let bo = Guarded::new(device, &full)?;
        put(
            &mut roots[2],
            slot,
            &rebase(plan.output_vsharps[i], bo.va()),
        );
        outputs.push(bo);
        expected.push(full);
    }
    let mut root_bos = roots
        .iter()
        .map(|root| Guarded::new(device, root))
        .collect::<Result<Vec<_>, _>>()?;
    let code = device.alloc_initialized(&encoded(&plan.code.code), DOMAIN_GTT)?;
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: NATIVE_RSRC1,
        rsrc2: RSRC[1],
        rsrc3: RSRC[2],
        threads: THREADS,
        groups: plan.groups,
        user_data: root_bos.iter().flat_map(|bo| addr_words(bo.va())).collect(),
        wave32: false,
    }
    .emit(&mut stream);
    *stream.dw.last_mut().ok_or("empty E4EB dispatch")? = 0x41;
    stream.pad();
    let ib = device.alloc_initialized(&encoded(&stream.dw), DOMAIN_GTT)?;
    let references = [&ib, &code, &table.buffer]
        .into_iter()
        .chain(root_bos.iter().chain(&outputs).map(|bo| &bo.buffer))
        .chain(bindings.iter().map(|(_, bo)| &bo.buffer))
        .collect::<Vec<_>>();
    let ctx = device.context()?;
    let completed = ctx.submit_on_and_wait(
        &ring,
        &ib,
        stream.dw.len(),
        &references,
        Duration::from_secs(3),
    );
    let reset = ctx.query_reset_flags()?;
    if reset != 0 || matches!(completed?, Wait::TimedOut) {
        return Err(format!(
            "E4EB compute dispatch did not retire cleanly, reset {reset:#x}"
        ));
    }
    if table.checked()? != native_table {
        return Err("E4EB changed the immutable texture table".into());
    }
    for (root, bo) in roots.iter().zip(&mut root_bos) {
        if bo.checked()? != root {
            return Err("E4EB changed an immutable descriptor root".into());
        }
    }
    for (binding, bo) in &mut bindings {
        if bo.checked()? != binding.bytes {
            return Err("E4EB changed an immutable input".into());
        }
    }
    let mut returned = [Vec::new(), Vec::new()];
    for (i, output) in outputs.iter_mut().enumerate() {
        let full = output.checked()?;
        if full[written_bytes..] != expected[i][written_bytes..] {
            return Err(format!(
                "E4EB output {i} changed outside its written prefix"
            ));
        }
        if full[plan.active[i] * OUTPUT_RECORD_BYTES..written_bytes]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(format!(
                "E4EB output {i} did not zero all inactive output records"
            ));
        }
        returned[i] = full[..written_bytes].to_vec();
    }
    Ok(returned)
}
