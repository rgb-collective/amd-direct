//! Replay of the captured initialization and one-free-block allocator sequence.

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_resources::{Access, GuestSpan};
use crate::isa::rdna2;
use crate::{gfx, pm4};
use sha2::{Digest, Sha256};
use std::{ops::Range, time::Duration};

pub const ARGS_BYTES: usize = 12;
const TILE_LIST_SECOND_ARGS: usize = 0x20;
const TILE_LIST_VISIBLE_BYTES: usize = TILE_LIST_SECOND_ARGS + ARGS_BYTES;
const VA_LIMIT: u64 = 1 << 48;
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa7;
const TIMEOUT: Duration = Duration::from_secs(2);
const ARENA_BYTES: usize = 0x15e400;
const ARENA_END_TAG: usize = ARENA_BYTES - 8;
const SINGLE_FREE_BLOCK: u32 = 0x15e3f;
const CONSTANTS: [u32; 12] = [0x15e3f0, 16, 15, 4, 1, 8, 0, 0x15e3f8, 128, 1024, 1401, 0];
const ACE_MAX_ENTRIES: u32 = 64 * 1024;
const SCENE_COUNTER_MAX_ENTRIES: u32 = 1800 * 64;
const SCENE_COUNTER_DESCRIPTOR_OFFSET: usize = 0x1190;
const ACE_ALLOCATION_LIMIT: u32 = 0x40000;
const ACE_FOLD_STRIDE: u32 = 16;
const PACKED_CLEAR_MAX_RECORDS: u32 = 6400;
const DRAW_RECORD_GROUPS: u32 = 16;
const DRAW_RECORD_THREADS: u32 = 64;
const DRAW_RECORD_STRIDE: u32 = 32;

const INIT_SHA: [u8; 32] = [
    0x17, 0x2f, 0x60, 0x0f, 0x06, 0xb8, 0x28, 0xd4, 0x04, 0x42, 0xca, 0xf3, 0xad, 0x4e, 0xb6, 0x4c,
    0x7f, 0x31, 0x29, 0x68, 0x89, 0x84, 0xd6, 0x38, 0x4d, 0x38, 0xc3, 0xf5, 0x77, 0x72, 0x11, 0x71,
];
const PACKED_CLEAR_SHA: [u8; 32] = [
    0xbc, 0xdb, 0xd4, 0xbe, 0x57, 0x08, 0x3b, 0x0b, 0xbf, 0x67, 0xd5, 0xd7, 0x92, 0xe8, 0x50, 0x83,
    0xcb, 0x10, 0x8d, 0x8e, 0xb5, 0xe9, 0xd9, 0xb6, 0x8e, 0x06, 0x74, 0x03, 0x1a, 0x1f, 0x09, 0xa7,
];
const ACE_COUNTERS_SHA: [u8; 32] = [
    0xa4, 0x94, 0x4a, 0x51, 0x45, 0x96, 0x18, 0x2e, 0x48, 0x2a, 0x5e, 0x67, 0x6b, 0xdd, 0x69, 0xdc,
    0x8f, 0x03, 0x17, 0x87, 0xca, 0xcb, 0xb8, 0x54, 0x9e, 0xbc, 0xbe, 0xd1, 0x47, 0x72, 0xac, 0x0f,
];
const SCENE_COUNTERS_SHA: [u8; 32] = [
    0x2b, 0x80, 0x68, 0xaf, 0xbd, 0xda, 0xd5, 0xf8, 0xed, 0x30, 0x4e, 0x16, 0x09, 0xf1, 0x9c, 0x75,
    0xcf, 0xba, 0x51, 0x03, 0x93, 0xc6, 0x6e, 0x1f, 0xc5, 0xf1, 0x33, 0x59, 0xc6, 0x23, 0xbd, 0x15,
];
const ACE_ARGS_SHA: [u8; 32] = [
    0x4d, 0x2b, 0x08, 0x3c, 0xd4, 0x57, 0x5f, 0x63, 0x53, 0x0a, 0x34, 0x9b, 0xc2, 0x26, 0x0f, 0xca,
    0xdc, 0x5f, 0x88, 0x6d, 0xd9, 0x08, 0xc9, 0x56, 0xa7, 0x4a, 0xa5, 0xd8, 0x0a, 0x49, 0x07, 0x63,
];
const ACE_ALLOCATE_SHA: [u8; 32] = [
    0x51, 0x2c, 0xff, 0x8f, 0xa4, 0x86, 0xfd, 0xe5, 0xcf, 0x31, 0x6f, 0x7e, 0xcf, 0x36, 0x69, 0x7c,
    0x77, 0xed, 0x87, 0x98, 0x63, 0xd0, 0x5c, 0xe6, 0x20, 0xe1, 0x63, 0x1a, 0x76, 0x2b, 0xae, 0x9d,
];
const ACE_FOLD_SHA: [u8; 32] = [
    0x27, 0xf4, 0x66, 0xbe, 0x8f, 0x3d, 0xe1, 0x05, 0xf8, 0x59, 0xdf, 0x8e, 0xb2, 0xa7, 0xaa, 0x14,
    0x1a, 0x61, 0x87, 0x8a, 0x46, 0x62, 0x12, 0xf8, 0x51, 0xe6, 0x3b, 0x69, 0x40, 0x15, 0x8e, 0xc2,
];
const SCALAR_ZERO_SHA: [u8; 32] = [
    0x91, 0x91, 0x8f, 0xb1, 0x35, 0xf4, 0x4d, 0x71, 0x00, 0x2b, 0x42, 0x04, 0x75, 0xd2, 0xaf, 0x4c,
    0x58, 0x29, 0xf3, 0xf6, 0x3d, 0x21, 0x97, 0x77, 0x18, 0xcb, 0xdd, 0x39, 0x5e, 0x6f, 0x48, 0x8b,
];
const DRAW_RECORD_INIT_SHA: [u8; 32] = [
    0x5e, 0x44, 0xca, 0xcd, 0xa6, 0x86, 0xb7, 0xb7, 0xae, 0xaa, 0x47, 0x07, 0xe7, 0xd3, 0x9a, 0xb1,
    0x91, 0xf3, 0x7e, 0x65, 0xd5, 0xe1, 0x52, 0x15, 0x24, 0x79, 0xbf, 0xc6, 0x18, 0x53, 0x00, 0x4a,
];
const TILE_LIST_ARGUMENTS_SHA: [u8; 32] = [
    0x18, 0xcb, 0x73, 0x5c, 0x87, 0x70, 0x76, 0x29, 0xa5, 0x6c, 0xe2, 0xb7, 0xe2, 0xe6, 0x3a, 0xcd,
    0x25, 0x6c, 0x74, 0xe2, 0xda, 0x86, 0x49, 0x1e, 0x93, 0x27, 0xac, 0x55, 0xb9, 0x07, 0x93, 0x75,
];
const COALESCE_SHA: [u8; 32] = [
    0x5d, 0xa1, 0x9f, 0x54, 0x96, 0xf4, 0x0e, 0x40, 0x59, 0x8c, 0xbb, 0x0a, 0xcf, 0xa9, 0x83, 0xe9,
    0x76, 0xf1, 0xe3, 0x31, 0x7b, 0xa1, 0xd1, 0xf3, 0xad, 0x33, 0xb6, 0x80, 0xac, 0x83, 0xbf, 0xeb,
];
const BUILD_SHA: [u8; 32] = [
    0x5f, 0x29, 0xac, 0x67, 0xb7, 0x1e, 0x99, 0x6c, 0x75, 0xdb, 0x51, 0x67, 0xb4, 0x8c, 0x46, 0xb8,
    0x27, 0x7a, 0x65, 0x5d, 0x96, 0x06, 0x85, 0xed, 0xcf, 0x8f, 0x69, 0x1d, 0x1c, 0xc5, 0x25, 0xb0,
];
const INDIRECT_SHA: [u8; 32] = [
    0x8a, 0xb3, 0xca, 0xf1, 0x63, 0xca, 0x8b, 0x88, 0x70, 0x3c, 0x33, 0x6a, 0xf3, 0x53, 0x6e, 0xdf,
    0x42, 0x0a, 0x1a, 0x74, 0x38, 0x54, 0x48, 0x14, 0x89, 0xde, 0x1c, 0xc6, 0xab, 0x70, 0xc4, 0xcb,
];

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub rsrc3: u32,
    pub user_data: [u32; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Program {
    Init,
    PackedClear,
    AceCounters,
    SceneCounters,
    AceArgs,
    AceAllocate,
    AceFold,
    ScalarZero,
    InitDrawRecords,
    TileListArguments,
    Coalesce,
    Build,
    Indirect,
}

#[derive(Clone, Copy)]
struct BufferShape {
    stride: u32,
    records: u32,
    flags: u32,
    visible_bytes: u32,
}

impl BufferShape {
    const fn new(stride: u32, records: u32, flags: u32) -> Self {
        Self {
            stride,
            records,
            flags,
            visible_bytes: stride * records,
        }
    }

    fn validate(self, words: [u32; 4]) -> Result<Range<u64>, String> {
        if words[1] >> 16 != self.stride || words[2] != self.records || words[3] != self.flags {
            return Err("work-list V# differs from the captured stride, records or format".into());
        }
        let base = u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32);
        checked_range(
            base,
            u64::from(self.stride) * u64::from(self.records),
            u64::from(self.stride.max(4)),
        )
    }
}

const INIT_BUFS: [BufferShape; 2] = [
    BufferShape::new(8, 512, 0x5204),
    BufferShape::new(4, 1, 0x14204),
];
const ARENA: BufferShape = BufferShape::new(1, ARENA_BYTES as u32, 0x3000_5004);
const TABLE: BufferShape = BufferShape::new(1, 4096, 0x3000_5004);
const LIST: BufferShape = BufferShape::new(8, 128, 0x5204);
const COALESCE_BUFS: [BufferShape; 2] = [ARENA, TABLE];
const BUILD_BUFS: [BufferShape; 3] = [
    ARENA,
    BufferShape {
        visible_bytes: ARGS_BYTES as u32,
        ..BufferShape::new(1, 32, 0x3000_5004)
    },
    LIST,
];
const INDIRECT_BUFS: [BufferShape; 4] =
    [ARENA, TABLE, BufferShape::new(1, 40000, 0x3000_5004), LIST];

impl Program {
    fn from_code(shader: &[u8]) -> Result<Self, String> {
        let (program, digest) = match shader.len() {
            32 => (Self::ScalarZero, SCALAR_ZERO_SHA),
            48 => match <[u8; 32]>::from(Sha256::digest(shader)) {
                ACE_COUNTERS_SHA => return Ok(Self::AceCounters),
                SCENE_COUNTERS_SHA => return Ok(Self::SceneCounters),
                ACE_ARGS_SHA => return Ok(Self::AceArgs),
                _ => return Err("work-list shader differs from the captured program".into()),
            },
            64 => match <[u8; 32]>::from(Sha256::digest(shader)) {
                DRAW_RECORD_INIT_SHA => return Ok(Self::InitDrawRecords),
                TILE_LIST_ARGUMENTS_SHA => return Ok(Self::TileListArguments),
                _ => return Err("work-list shader differs from the captured program".into()),
            },
            80 => (Self::PackedClear, PACKED_CLEAR_SHA),
            96 => (Self::Init, INIT_SHA),
            128 => (Self::AceAllocate, ACE_ALLOCATE_SHA),
            176 => (Self::AceFold, ACE_FOLD_SHA),
            1360 => (Self::Coalesce, COALESCE_SHA),
            2048 => (Self::Build, BUILD_SHA),
            704 => (Self::Indirect, INDIRECT_SHA),
            _ => return Err("unsupported work-list shader length".into()),
        };
        if Sha256::digest(shader).as_slice() != digest {
            return Err("work-list shader differs from the captured program".into());
        }
        Ok(program)
    }

    fn buffers(self) -> &'static [BufferShape] {
        match self {
            Self::Init => &INIT_BUFS,
            Self::PackedClear
            | Self::AceCounters
            | Self::SceneCounters
            | Self::AceArgs
            | Self::AceAllocate
            | Self::AceFold
            | Self::ScalarZero
            | Self::InitDrawRecords
            | Self::TileListArguments => &[],
            Self::Coalesce => &COALESCE_BUFS,
            Self::Build => &BUILD_BUFS,
            Self::Indirect => &INDIRECT_BUFS,
        }
    }

    fn launch(self) -> (u32, u32, [u32; 2]) {
        match self {
            Self::Init => (8, 64, [0x402c_0040, 0x88]),
            Self::PackedClear => (0, 64, [0x402c_0040, 0x88]),
            Self::AceCounters | Self::SceneCounters => (0, 64, [0x402c_0000, 0x86]),
            Self::AceArgs | Self::ScalarZero => (1, 1, [0x402c_0000, 0x04]),
            Self::InitDrawRecords => (DRAW_RECORD_GROUPS, DRAW_RECORD_THREADS, [0x402c_0001, 0x86]),
            Self::TileListArguments => (1, 1, [0x402c_0040, 0x04]),
            Self::AceAllocate => (0, 64, [0x402c_0040, 0x8c]),
            Self::AceFold => (0, 64, [0x402c_0081, 0x88]),
            Self::Coalesce => (1, 1024, [0x402c_00c3, 0x000c_0008]),
            Self::Build => (1, 128, [0x402c_0085, 0x0010_8008]),
            Self::Indirect => (0, 64, [0x402c_00c2, 0x8088]),
        }
    }

    fn scalar_words(self) -> usize {
        match self {
            Self::Init
            | Self::PackedClear
            | Self::AceCounters
            | Self::SceneCounters
            | Self::AceArgs
            | Self::AceAllocate
            | Self::AceFold
            | Self::ScalarZero
            | Self::InitDrawRecords
            | Self::TileListArguments => 0,
            Self::Build => 12,
            Self::Coalesce | Self::Indirect => 11,
        }
    }

    fn srt_bytes(self) -> usize {
        match self {
            Self::PackedClear
            | Self::AceCounters
            | Self::SceneCounters
            | Self::AceArgs
            | Self::ScalarZero
            | Self::InitDrawRecords => 16,
            Self::AceAllocate | Self::TileListArguments => 32,
            Self::AceFold => 48,
            _ => self.buffers().len() * 16 + if self.scalar_words() == 0 { 0 } else { 8 },
        }
    }

    fn uses_first_user_pair(self) -> bool {
        matches!(
            self,
            Self::PackedClear
                | Self::AceCounters
                | Self::SceneCounters
                | Self::AceArgs
                | Self::AceAllocate
                | Self::AceFold
                | Self::ScalarZero
                | Self::InitDrawRecords
                | Self::TileListArguments
        )
    }

    fn root_slot(self) -> usize {
        if self.uses_first_user_pair() { 0 } else { 2 }
    }

    fn descriptor_offset(self) -> usize {
        if self == Self::SceneCounters {
            SCENE_COUNTER_DESCRIPTOR_OFFSET
        } else {
            0
        }
    }

    fn bind_user_data(self, request: &Request, root: u64) -> Vec<u32> {
        let pointer = [root as u32, (root >> 32) as u32];
        match self {
            Self::AceCounters | Self::SceneCounters => {
                [pointer[0], pointer[1], request.user_data[2]].to_vec()
            }
            Self::PackedClear => [pointer[0], pointer[1], 0, request.user_data[3]].to_vec(),
            Self::AceArgs | Self::ScalarZero | Self::TileListArguments => pointer.to_vec(),
            Self::InitDrawRecords => [pointer[0], pointer[1], DRAW_RECORD_STRIDE].to_vec(),
            Self::AceAllocate => [
                pointer[0],
                pointer[1],
                0,
                0,
                request.user_data[4],
                ACE_ALLOCATION_LIMIT,
            ]
            .to_vec(),
            Self::AceFold => [
                pointer[0],
                pointer[1],
                request.user_data[2],
                ACE_FOLD_STRIDE,
            ]
            .to_vec(),
            _ => [0, 0, pointer[0], pointer[1]].to_vec(),
        }
    }

    fn direct_buffers(self, request: &Request, srt: &[u8]) -> Result<Vec<BufferShape>, String> {
        let r32_uint = |records| BufferShape::new(4, records, 0x0001_4204);
        Ok(match self {
            Self::PackedClear => {
                let flags = word(srt, 12);
                // Both captured views store four zero components with the same
                // eight-byte record stride. Preserve the guest's conversion mode.
                if !matches!(flags & !(3 << 28), 0x0004_5fac | 0x0004_7fac) {
                    return Err(
                        "packed work-list clear needs an RGBA16_UINT or RGBA16_FLOAT view".into(),
                    );
                }
                vec![BufferShape {
                    stride: 8,
                    records: word(srt, 8),
                    flags,
                    visible_bytes: request.user_data[3] * 8,
                }]
            }
            Self::AceCounters => vec![r32_uint(request.user_data[2])],
            Self::SceneCounters => vec![BufferShape {
                stride: 4,
                records: word(srt, 8),
                flags: 0x0001_4204,
                visible_bytes: request.user_data[2] * 4,
            }],
            Self::ScalarZero => vec![r32_uint(1)],
            Self::InitDrawRecords => {
                if request.user_data[2] != DRAW_RECORD_STRIDE {
                    return Err("unsupported indirect draw record stride".into());
                }
                vec![BufferShape::new(
                    1,
                    DRAW_RECORD_GROUPS * DRAW_RECORD_THREADS * DRAW_RECORD_STRIDE,
                    0x3000_5004,
                )]
            }
            // The raw dwordx3 store addresses only the first 12 bytes of the
            // one 32-byte record. Guard its remaining bytes in the native BO.
            Self::AceArgs => vec![BufferShape {
                visible_bytes: ARGS_BYTES as u32,
                ..BufferShape::new(32, 1, 0x0000_5204)
            }],
            Self::TileListArguments => vec![
                BufferShape {
                    visible_bytes: TILE_LIST_VISIBLE_BYTES as u32,
                    ..BufferShape::new(1, 64, 0x3000_5004)
                };
                2
            ],
            Self::AceAllocate => vec![r32_uint(1), r32_uint(request.user_data[4])],
            Self::AceFold => {
                let entries = word(srt, 0x18);
                if !(request.user_data[2]..=ACE_MAX_ENTRIES).contains(&entries) {
                    return Err("ACE fold index plane is outside the replay bound".into());
                }
                vec![
                    r32_uint(request.user_data[2]),
                    r32_uint(entries),
                    BufferShape::new(1, entries * ACE_FOLD_STRIDE, 0x3000_5004),
                ]
            }
            _ => return Err("work-list shader does not have a first-pair SRT".into()),
        })
    }
}

struct Plan {
    ranges: Vec<Range<u64>>,
    descriptors: Vec<[u32; 4]>,
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn address([low, high]: [u32; 2]) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}

fn checked_range(base: u64, size: u64, align: u64) -> Result<Range<u64>, String> {
    match base.checked_add(size) {
        Some(end) if base >= 4096 && size != 0 && end <= VA_LIMIT && base.is_multiple_of(align) => {
            Ok(base..end)
        }
        _ => Err(format!("invalid work-list range {base:#x}+{size:#x}")),
    }
}

fn snapshot(span: GuestSpan<'_>, range: &Range<u64>) -> Result<(), String> {
    if span.access != Access::ReadOnly
        || span.guest_va != range.start
        || span.bytes.len() as u64 != range.end - range.start
    {
        return Err("work-list snapshot does not cover its exact checked guest range".into());
    }
    Ok(())
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn plan(
    program: Program,
    request: &Request,
    srt: GuestSpan<'_>,
    scalars: Option<GuestSpan<'_>>,
    args_address: Option<u64>,
) -> Result<Plan, String> {
    let (groups, threads, rsrc) = program.launch();
    let group_shape = match program {
        Program::Indirect => [0; 3],
        Program::PackedClear => {
            let active = request.user_data[3];
            if !(1..=PACKED_CLEAR_MAX_RECORDS).contains(&active) {
                return Err("packed work-list clear count is outside the replay bound".into());
            }
            // This shader masks the last wave by the active count before computing
            // `(bias * 8 + lane_index * 4) >> 2` in a 32-bit VGPR.
            let last_scaled_index = u64::from(request.user_data[2]) * 8 + u64::from(active - 1) * 4;
            if last_scaled_index > u64::from(u32::MAX) {
                return Err("packed work-list clear index would wrap".into());
            }
            [active.div_ceil(threads), 1, 1]
        }
        Program::AceCounters | Program::SceneCounters | Program::AceAllocate | Program::AceFold => {
            let active = match program {
                Program::AceAllocate => {
                    if request.user_data[2..4] != [0, 0]
                        || request.user_data[5] != ACE_ALLOCATION_LIMIT
                    {
                        return Err("unsupported ACE allocator index or limit".into());
                    }
                    request.user_data[4]
                }
                Program::AceFold => {
                    if request.user_data[3] != ACE_FOLD_STRIDE {
                        return Err("unsupported ACE fold stride".into());
                    }
                    request.user_data[2]
                }
                _ => request.user_data[2],
            };
            // Archived launches use the minimum number of complete wave64
            // groups, with a comparison in the shader guarding the last wave.
            let max_entries = if program == Program::SceneCounters {
                SCENE_COUNTER_MAX_ENTRIES
            } else {
                ACE_MAX_ENTRIES
            };
            if !(1..=max_entries).contains(&active) {
                return Err("ACE work-list entry count is outside the replay bound".into());
            }
            [active.div_ceil(threads), 1, 1]
        }
        _ => [groups, 1, 1],
    };
    if request.groups != group_shape
        || request.threads != [threads, 1, 1]
        || request.initiator != 0x41
        || [request.rsrc1, request.rsrc2] != rsrc
        || request.rsrc3 != 0
        || (program == Program::Indirect) != args_address.is_some()
    {
        return Err("work-list launch differs from the captured program".into());
    }
    let slot = program.root_slot();
    let root_address = address([request.user_data[slot], request.user_data[slot + 1]]);
    let root_size = (program.descriptor_offset() + program.srt_bytes()) as u64;
    let full_root = checked_range(root_address, root_size, 8)?;
    let root = full_root.start + program.descriptor_offset() as u64..full_root.end;
    snapshot(srt, &root)?;
    let direct_shapes;
    let shapes = if program.uses_first_user_pair() {
        direct_shapes = program.direct_buffers(request, srt.bytes)?;
        direct_shapes.as_slice()
    } else {
        program.buffers()
    };
    let mut descriptors: Vec<[u32; 4]> = srt.bytes[..shapes.len() * 16]
        .chunks_exact(16)
        .map(|descriptor| std::array::from_fn(|i| word(descriptor, i * 4)))
        .collect();
    let mut full_ranges = vec![root];
    let mut ranges = Vec::with_capacity(shapes.len());
    for (&shape, descriptor) in shapes.iter().zip(&mut descriptors) {
        let full = shape.validate(*descriptor)?;
        if program == Program::SceneCounters {
            descriptor[2] = request.user_data[2];
        }
        let start = if program == Program::PackedClear {
            // The original shader indexes from two records per SGPR2 unit.
            // The private BO begins at the first writable record.
            descriptor[2] = request.user_data[3];
            full.start + u64::from(request.user_data[2]) * 16
        } else {
            full.start
        };
        let end = start + u64::from(shape.visible_bytes);
        if end > full.end {
            return Err("work-list writes extend beyond the checked V# backing".into());
        }
        ranges.push(start..end);
        full_ranges.push(full);
    }
    if let Some(scalars) = scalars {
        let scalar_words = program.scalar_words();
        if scalar_words == 0 {
            return Err("initial work-list shader has no scalar span".into());
        }
        let scalar_offset = shapes.len() * 16;
        let address = address([
            word(srt.bytes, scalar_offset),
            word(srt.bytes, scalar_offset + 4),
        ]);
        let range = checked_range(address, (scalar_words * 4) as u64, 8)?;
        snapshot(scalars, &range)?;
        if !words(scalars.bytes).eq(CONSTANTS[..scalar_words].iter().copied()) {
            return Err("work-list allocator constants differ from the verified layout".into());
        }
        full_ranges.push(range);
    } else if program.scalar_words() != 0 {
        return Err("work-list allocator requires its scalar span".into());
    }
    if let Some(address) = args_address {
        full_ranges.push(checked_range(address, ARGS_BYTES as u64, 4)?);
    }
    for (i, range) in full_ranges.iter().enumerate() {
        if full_ranges[i + 1..]
            .iter()
            .any(|other| ranges_overlap(range, other))
        {
            return Err("work-list root, scalars, arguments or V# ranges overlap".into());
        }
    }
    Ok(Plan {
        ranges,
        descriptors,
    })
}

/// Describe the measured direct dispatch. Runtime input snapshots are checked at execution.
pub fn validate(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: Option<GuestSpan<'_>>,
) -> Result<Vec<Range<u64>>, String> {
    let program = Program::from_code(shader)?;
    Ok(plan(program, request, srt, scalars, None)?.ranges)
}

/// Verify the exact indirect consumer and, when supplied, its freshly published zero-work arguments.
pub fn check_indirect(
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: GuestSpan<'_>,
    args_address: u64,
    ordered_args: Option<GuestSpan<'_>>,
) -> Result<Vec<Range<u64>>, String> {
    let program = Program::from_code(shader)?;
    let plan = plan(program, request, srt, Some(scalars), Some(args_address))?;
    if let Some(args) = ordered_args {
        snapshot(args, &(args_address..args_address + ARGS_BYTES as u64))?;
        if !words(args.bytes).eq([0, 1, 1]) {
            return Err("ordered work-list indirect arguments do not describe zero work".into());
        }
    }
    Ok(plan.ranges)
}

fn allocation_increment(record: u32) -> Option<u32> {
    (1..=0x7fff_ffff).contains(&record).then(|| record + 15)
}

fn allocation_end(storage: &[GuestSpan<'_>]) -> Option<u32> {
    words(storage[1].bytes)
        .filter_map(allocation_increment)
        .try_fold(word(storage[0].bytes, 0), u32::checked_add)
}

fn fold_records(storage: &[GuestSpan<'_>]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let [_, records, counts] = storage else {
        return Err("ACE fold requires its list and both index planes".into());
    };
    let mut records = records.bytes.to_vec();
    let mut counts = counts.bytes.to_vec();
    let mut seen = vec![false; records.len() / 4];
    for entry in words(storage[0].bytes) {
        let index = (entry & 0x1fff_ffff) as usize;
        let Some(previously_seen) = seen.get_mut(index) else {
            return Err("ACE fold list index is outside the declared buffers".into());
        };
        if std::mem::replace(previously_seen, true) {
            return Err("ACE fold list contains a repeated index".into());
        }
        let shift = entry >> 29;
        let count_offset = index * ACE_FOLD_STRIDE as usize;
        let record_offset = index * 4;
        let count = word(&counts, count_offset).min(0x1ffff);
        let old_record = word(&records, record_offset);
        let allocation = if old_record & 0x8000_0000 == 0 {
            0x7fff
        } else {
            old_record & 0x7fff
        };
        let folded = count.div_ceil(1 << shift);
        counts[count_offset..count_offset + 4].copy_from_slice(&folded.to_le_bytes());
        let packed = allocation | (count << 15);
        records[record_offset..record_offset + 4].copy_from_slice(&packed.to_le_bytes());
    }
    Ok((records, counts))
}

fn verify_allocation(previous: &[GuestSpan<'_>], output: &[Vec<u8>]) -> bool {
    if allocation_end(previous) != Some(word(&output[0], 0)) {
        return false;
    }
    let mut successful = Vec::new();
    let mut failed = false;
    for (before, after) in words(previous[1].bytes).zip(words(&output[1])) {
        match allocation_increment(before) {
            None if before != after => return false,
            None => {}
            Some(_) if after == u32::MAX => failed = true,
            Some(increment) => successful.push((after, increment)),
        }
    }
    // Atomic lane ordering is not specified. A successful result stores
    // old_cursor >> 4, strictly increasing because every increment is >= 16.
    // Sorting the successful tokens recovers their only possible order. The
    // rejected allocations must occur after all successful allocations.
    successful.sort_unstable_by_key(|&(token, _)| token);
    let mut cursor = word(previous[0].bytes, 0);
    for (token, increment) in successful {
        if cursor > ACE_ALLOCATION_LIMIT || token != (0x8000_0000 | (cursor >> 4)) {
            return false;
        }
        cursor += increment;
    }
    !failed || cursor > ACE_ALLOCATION_LIMIT
}

fn validate_runtime(program: Program, storage: &[GuestSpan<'_>]) -> Result<(), String> {
    if matches!(program, Program::Coalesce | Program::Build) {
        // The entire arena is one positive/free boundary-tag block. Its next
        // boundary is outside the arena, at the start of bucket 1024. The
        // backward pass sees no allocated tag and cannot emit a work item.
        let arena = storage[0].bytes;
        if word(arena, 0) != SINGLE_FREE_BLOCK || word(arena, ARENA_END_TAG) != SINGLE_FREE_BLOCK {
            return Err("work-list arena is outside the verified single-free-block state".into());
        }
    }
    if program == Program::Coalesce {
        let buckets = storage[1].bytes;
        if word(buckets, 0) != 0 || words(&buckets[4..]).any(|head| head != u32::MAX) {
            return Err("work-list table is outside the verified single-free-block state".into());
        }
    }
    if program == Program::AceAllocate && allocation_end(storage).is_none() {
        return Err("ACE allocation counter would wrap".into());
    }
    if program == Program::AceFold {
        fold_records(storage)?;
    }
    Ok(())
}

fn verify_result(
    program: Program,
    previous: &[GuestSpan<'_>],
    output: &[Vec<u8>],
) -> Result<(), String> {
    let matches = match program {
        Program::Init => {
            words(&output[0]).eq([0x800, 0].into_iter().cycle().take(1024))
                && words(&output[1]).eq([0])
        }
        Program::AceCounters | Program::SceneCounters | Program::PackedClear => {
            output[0].iter().all(|&byte| byte == 0)
        }
        Program::AceArgs => words(&output[0]).eq([0, 1, 1]),
        Program::TileListArguments => output.iter().zip(previous).all(|(actual, before)| {
            words(&actual[..ARGS_BYTES]).eq([0, 1, 1])
                && actual[ARGS_BYTES..TILE_LIST_SECOND_ARGS]
                    == before.bytes[ARGS_BYTES..TILE_LIST_SECOND_ARGS]
                && words(&actual[TILE_LIST_SECOND_ARGS..]).eq([0, 1, 1])
        }),
        Program::ScalarZero => words(&output[0]).eq([0]),
        Program::InitDrawRecords => output[0]
            .chunks_exact(DRAW_RECORD_STRIDE as usize)
            .zip(previous[0].bytes.chunks_exact(DRAW_RECORD_STRIDE as usize))
            .all(|(actual, before)| {
                words(&actual[..16]).eq([0, 1, 0, 0]) && actual[16..] == before[16..]
            }),
        Program::AceAllocate => verify_allocation(previous, output),
        Program::AceFold => {
            let (records, counts) = fold_records(previous)?;
            output[0] == previous[0].bytes && output[1] == records && output[2] == counts
        }
        Program::Coalesce => output
            .iter()
            .zip(previous)
            .all(|(actual, before)| actual == before.bytes),
        Program::Build => {
            output[0] == previous[0].bytes
                && words(&output[1]).eq([0, 1, 1])
                && output[2] == previous[2].bytes
        }
        Program::Indirect => false,
    };
    if !matches {
        return Err("native work-list output differs from the verified dispatch result".into());
    }
    Ok(())
}

fn lower(program: Program, shader: &[u8]) -> Result<rdna2::Lowered, String> {
    let words: Vec<_> = words(shader).collect();
    let lowered = rdna2::lower(&words)?;
    rdna2::verify(&words, &lowered)?;
    let (_, _, [rsrc1, _]) = program.launch();
    let allocation = ((rsrc1 & 0x3f) + 1) * 4;
    if lowered.vgprs > allocation
        || lowered.mads != 0
        || lowered.pc_relocs != 0
        || lowered.image_sample_adjustments != 0
    {
        return Err("native work-list shader differs from its verified register allocation".into());
    }
    Ok(lowered)
}

/// Run the measured direct program using privately rebound, guard-checked buffers.
/// Returns verified storage snapshots; the caller publishes them in guest queue order.
pub fn execute(
    device: &Device,
    request: &Request,
    shader: &[u8],
    srt: GuestSpan<'_>,
    scalars: Option<GuestSpan<'_>>,
    storage: &[GuestSpan<'_>],
) -> Result<Vec<Vec<u8>>, String> {
    let program = Program::from_code(shader)?;
    let plan = plan(program, request, srt, scalars, None)?;
    if storage.len() != plan.ranges.len() {
        return Err("work-list dispatch needs each exact ordered buffer snapshot".into());
    }
    for (span, range) in storage.iter().zip(&plan.ranges) {
        snapshot(*span, range)?;
    }
    validate_runtime(program, storage)?;
    let lowered = lower(program, shader)?;
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    let mut buffers = Vec::with_capacity(storage.len());
    for span in storage {
        let bytes = span.bytes.len();
        let mut buffer = device.alloc((bytes + 2 * GUARD_BYTES) as u64, DOMAIN_GTT)?;
        checked_range(buffer.va, buffer.size, GUARD_BYTES as u64)?;
        let native = buffer.try_bytes()?;
        native.fill(GUARD);
        native[GUARD_BYTES..GUARD_BYTES + bytes].copy_from_slice(span.bytes);
        buffers.push(buffer);
    }
    let scalar = scalars
        .map(|span| -> Result<_, String> {
            let mut buffer = device.alloc(span.bytes.len() as u64, DOMAIN_GTT)?;
            checked_range(buffer.va, buffer.size, 8)?;
            buffer.try_bytes()?[..span.bytes.len()].copy_from_slice(span.bytes);
            Ok(buffer)
        })
        .transpose()?;
    let root_bytes = program.descriptor_offset() + srt.bytes.len();
    let mut root = device.alloc(root_bytes as u64, DOMAIN_GTT)?;
    checked_range(root.va, root.size, 8)?;
    let table = &mut root.try_dwords()?[program.descriptor_offset() / 4..];
    for (i, (descriptor, buffer)) in plan.descriptors.into_iter().zip(&buffers).enumerate() {
        let native_va = buffer.va + GUARD_BYTES as u64;
        let [_, high, count, flags] = descriptor;
        table[4 * i..4 * i + 4].copy_from_slice(&[
            native_va as u32,
            (high & 0xffff_0000) | (native_va >> 32) as u32,
            count,
            flags,
        ]);
    }
    if let Some(scalar) = &scalar {
        let pointer = buffers.len() * 4;
        table[pointer..pointer + 2].copy_from_slice(&[scalar.va as u32, (scalar.va >> 32) as u32]);
    }

    let mut code = device.alloc((lowered.code.len() * 4 + 256) as u64, DOMAIN_GTT)?;
    code.try_dwords()?[..lowered.code.len()].copy_from_slice(&lowered.code);
    let mut stream = pm4::Stream::default();
    pm4::Dispatch {
        code_va: code.va,
        rsrc1: request.rsrc1 & !0x3ff | (pm4::rsrc1(lowered.vgprs, false) & 0x3f),
        rsrc2: request.rsrc2,
        rsrc3: request.rsrc3,
        threads: request.threads,
        groups: request.groups,
        user_data: program.bind_user_data(request, root.va),
        wave32: false,
    }
    .emit(&mut stream);
    stream.pad();
    let mut ib = device.alloc((stream.dw.len() * 4) as u64, DOMAIN_GTT)?;
    ib.try_dwords()?[..stream.dw.len()].copy_from_slice(&stream.dw);
    let mut bos = vec![&ib, &code, &root];
    bos.extend(scalar.iter());
    bos.extend(buffers.iter());
    let completion = context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &bos, TIMEOUT);
    let reset = context.query_reset_flags()?;
    let completion = completion?;
    if reset != 0 || matches!(completion, Wait::TimedOut) {
        return Err(format!(
            "native work-list dispatch did not complete cleanly ({completion:?}, reset {reset:#x})"
        ));
    }
    let mut output = Vec::with_capacity(storage.len());
    for (span, buffer) in storage.iter().zip(&mut buffers) {
        let bytes = buffer.try_bytes()?;
        let end = GUARD_BYTES + span.bytes.len();
        if bytes[..GUARD_BYTES]
            .iter()
            .chain(&bytes[end..])
            .any(|&value| value != GUARD)
        {
            return Err("native work-list dispatch modified its allocation guards".into());
        }
        output.push(bytes[GUARD_BYTES..end].to_vec());
    }
    verify_result(program, storage, &output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const ARGS: u64 = 0x10e13f3ac0;
    const SCALAR: u64 = 0x10e13f3a60;
    const ARENA_VA: u64 = 0x10e1a5e200;
    const TABLE_VA: u64 = 0x10e1a5d200;
    const LIST_VA: u64 = 0x10e1a5ce00;
    const EXTRA_VA: u64 = 0x10e1bbc600;

    fn span(address: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va: address,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn tile_list_arguments_keep_both_holes_and_authenticate_full_views() {
        let shader: [u32; 16] = [
            0x7e000280, 0x7e020281, 0x7e040281, 0xf40c0000, 0xfa000000, 0xbf8cc07f, 0xe07c0000,
            0x80010000, 0xe07c0020, 0x80010000, 0xe07c0000, 0x80000000, 0xe07c0020, 0x80000000,
            0xbf810000, 0,
        ];
        let shader = shader.map(u32::to_le_bytes).concat();
        let program = Program::from_code(&shader).unwrap();
        assert_eq!(program, Program::TileListArguments);
        let lowered = lower(program, &shader).unwrap();
        assert_eq!((lowered.code.len(), lowered.vgprs), (32, 3));

        let root = 0x104aebfec0_u64;
        let first = 0x10dd563d00_u64;
        let second = 0x10e0f8ebc0_u64;
        let descriptor = |base: u64| [base as u32, 0x10000 | (base >> 32) as u32, 64, 0x30005004];
        let srt_bytes = |first, second| {
            [descriptor(first), descriptor(second)]
                .concat()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let descriptors = srt_bytes(first, second);
        let srt = span(root, &descriptors);
        let request = Request {
            groups: [1, 1, 1],
            threads: [1, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c0040,
            rsrc2: 4,
            rsrc3: 0,
            user_data: [root as u32, (root >> 32) as u32, 2, 3, 4, 5],
        };
        let bytes = TILE_LIST_VISIBLE_BYTES as u64;
        assert_eq!(
            validate(&request, &shader, srt, None).unwrap(),
            [first..first + bytes, second..second + bytes]
        );
        assert_eq!(
            program.bind_user_data(&request, root),
            request.user_data[..2]
        );
        let aliased = srt_bytes(first, first + bytes);
        assert!(validate(&request, &shader, span(root, &aliased), None).is_err());
        let mut wrong_view = descriptors;
        wrong_view[24] = 44;
        assert!(validate(&request, &shader, span(root, &wrong_view), None).is_err());
        let mut wrong_launch = request;
        wrong_launch.groups[0] = 2;
        assert!(
            validate(
                &wrong_launch,
                &shader,
                span(root, &srt_bytes(first, second)),
                None
            )
            .is_err()
        );

        let before_first = [0x15; TILE_LIST_VISIBLE_BYTES];
        let before_second = [0x42; TILE_LIST_VISIBLE_BYTES];
        let before = [span(first, &before_first), span(second, &before_second)];
        let args = [0_u32, 1, 1].map(u32::to_le_bytes).concat();
        let mut output = [before_first.to_vec(), before_second.to_vec()];
        for buffer in &mut output {
            buffer[..ARGS_BYTES].copy_from_slice(&args);
            buffer[TILE_LIST_SECOND_ARGS..].copy_from_slice(&args);
        }
        verify_result(program, &before, &output).unwrap();
        output[1][ARGS_BYTES] ^= 1;
        assert!(verify_result(program, &before, &output).is_err());
    }

    #[test]
    fn packed_clear_keeps_the_masked_tail_and_rejects_wrapped_guest_indices() {
        let root = 0x104ba9c738_u64;
        let arena = 0xfb98d50000_u64;
        let descriptor = [arena as u32, 0x000800fb, 0x40000000, 0x00045fac]
            .map(u32::to_le_bytes)
            .concat();
        let srt = span(root, &descriptor);
        let request = Request {
            groups: [7, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c0040,
            rsrc2: 0x88,
            rsrc3: 0,
            user_data: [root as u32, (root >> 32) as u32, 0x4c, 400, 0, 0],
        };
        let verified = plan(Program::PackedClear, &request, srt, None, None).unwrap();
        assert_eq!(verified.ranges, [arena + 0x4c0..arena + 0x1140]);
        assert_eq!(verified.descriptors[0][2], 400);

        let mut wrapped = request;
        wrapped.user_data[2] = 0x20000000;
        assert!(plan(Program::PackedClear, &wrapped, srt, None, None).is_err());
        let mut excess_wave = request;
        excess_wave.groups[0] = 8;
        assert!(plan(Program::PackedClear, &excess_wave, srt, None, None).is_err());
    }

    struct Capture {
        request: Request,
        srt: Vec<u8>,
        scalars: Vec<u8>,
        shader: Vec<u8>,
        buffers: Vec<Vec<u8>>,
    }

    impl Capture {
        fn open(index: usize) -> Self {
            let root = PathBuf::from(std::env::var_os("NEO_WORKLIST_CAPTURE").unwrap());
            let (name, program, srt_address, shader) = [
                (
                    "compute-21-00104bbc00d0-05a9",
                    Program::Init,
                    0x104bbdb3f0u64,
                    "6ab6344b391575db",
                ),
                (
                    "compute-22-00104bbc00d0-05fc",
                    Program::Coalesce,
                    0x104bbd9488,
                    "fd95496c880dedf7",
                ),
                (
                    "compute-23-00104bbc00d0-0628",
                    Program::Build,
                    0x104bbd9450,
                    "c438fb1232f4148a",
                ),
                (
                    "compute-24-00104bbc00d0-0658",
                    Program::Indirect,
                    0x104bbd9408,
                    "33fe0755e36247a1",
                ),
                (
                    "compute-25-00104bbc00d0-0682",
                    Program::Coalesce,
                    0x104bbd93e0,
                    "fd95496c880dedf7",
                ),
            ][index];
            let dir = root.join(name);
            let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
            let (groups, threads, [rsrc1, rsrc2]) = program.launch();
            let global = if index == 0 { 0x01416cd0 } else { 0x0e715a90 };
            Self {
                request: Request {
                    groups: if index == 3 { [0; 3] } else { [groups, 1, 1] },
                    threads: [threads, 1, 1],
                    initiator: 0x41,
                    rsrc1,
                    rsrc2,
                    rsrc3: 0,
                    user_data: [
                        global,
                        0x10,
                        srt_address as u32,
                        (srt_address >> 32) as u32,
                        0,
                        0,
                    ],
                },
                srt: read("cs-srt.bin"),
                scalars: if index == 0 {
                    vec![]
                } else {
                    read("cs-constants.bin")
                },
                shader: read(&format!("CS_{shader}.bin")),
                buffers: (0..program.buffers().len())
                    .map(|i| read(&format!("buffer-{i}-before.storage.bin")))
                    .collect(),
            }
        }

        fn root(&self) -> GuestSpan<'_> {
            span(
                address([self.request.user_data[2], self.request.user_data[3]]),
                &self.srt,
            )
        }

        fn constants(&self) -> Option<GuestSpan<'_>> {
            (!self.scalars.is_empty()).then(|| span(SCALAR, &self.scalars))
        }

        fn ranges(&self) -> Vec<Range<u64>> {
            validate(&self.request, &self.shader, self.root(), self.constants()).unwrap()
        }

        fn inputs(&self, ranges: &[Range<u64>]) -> Vec<GuestSpan<'_>> {
            self.buffers
                .iter()
                .zip(ranges)
                .map(|(data, range)| span(range.start, data))
                .collect()
        }

        fn consume(&self, args: Option<&[u8]>) -> Result<Vec<Range<u64>>, String> {
            check_indirect(
                &self.request,
                &self.shader,
                self.root(),
                self.constants().unwrap(),
                ARGS,
                args.map(|data| span(ARGS, data)),
            )
        }

        fn execute(&self, device: &Device) -> Vec<Vec<u8>> {
            execute(
                device,
                &self.request,
                &self.shader,
                self.root(),
                self.constants(),
                &self.inputs(&self.ranges()),
            )
            .unwrap()
        }
    }

    #[test]
    fn one_free_block_guard_preserves_arbitrary_interiors() {
        let mut arena = vec![0x7b; ARENA_BYTES];
        for offset in [0, ARENA_END_TAG] {
            arena[offset..offset + 4].copy_from_slice(&SINGLE_FREE_BLOCK.to_le_bytes());
        }
        let mut table = [0xff; 4096];
        table[..4].fill(0);
        validate_runtime(
            Program::Coalesce,
            &[span(ARENA_VA, &arena), span(TABLE_VA, &table)],
        )
        .unwrap();
        table[4] = 0;
        assert!(
            validate_runtime(
                Program::Coalesce,
                &[span(ARENA_VA, &arena), span(TABLE_VA, &table)]
            )
            .is_err()
        );
        arena[ARENA_END_TAG + 3] = 0x80;
        assert!(validate_runtime(Program::Build, &[span(ARENA_VA, &arena)]).is_err());
    }

    #[test]
    fn ace_initializers_bind_only_the_written_prefix() {
        let root = 0x104c7ffff0u64;
        let destination = 0x10e13f3ac0u64;
        let counters = Request {
            groups: [10, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c0000,
            rsrc2: 0x86,
            rsrc3: 0,
            user_data: [root as u32, (root >> 32) as u32, 0x247, 0, 0, 0],
        };
        let encode_descriptor = |base: u64, stride: u32, records, flags| {
            [
                base as u32,
                ((base >> 32) as u32) | stride << 16,
                records,
                flags,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
        };
        let counter_srt = encode_descriptor(destination, 4, 0x247, 0x00014204);
        let plan_counters = plan(
            Program::AceCounters,
            &counters,
            span(root, &counter_srt),
            None,
            None,
        )
        .unwrap();
        assert_eq!(plan_counters.ranges, [destination..destination + 0x247 * 4]);
        assert_eq!(plan_counters.descriptors[0][2], counters.user_data[2]);
        assert_eq!(
            Program::AceCounters.bind_user_data(&counters, destination),
            [destination as u32, (destination >> 32) as u32, 0x247]
        );
        let wrong_count = encode_descriptor(destination, 4, 0x246, 0x00014204);
        let wrong_format = encode_descriptor(destination, 4, 0x247, 0x00016204);
        let overlapping = encode_descriptor(root - 16, 4, 0x247, 0x00014204);
        for invalid in [&wrong_count, &wrong_format, &overlapping] {
            assert!(
                plan(
                    Program::AceCounters,
                    &counters,
                    span(root, invalid),
                    None,
                    None
                )
                .is_err()
            );
        }
        let extra_wave = Request {
            groups: [11, 1, 1],
            ..counters
        };
        assert!(
            plan(
                Program::AceCounters,
                &extra_wave,
                span(root, &counter_srt),
                None,
                None
            )
            .is_err()
        );
        verify_result(Program::AceCounters, &[], &[vec![0; 0x247 * 4]]).unwrap();

        let args = Request {
            groups: [1, 1, 1],
            threads: [1, 1, 1],
            rsrc2: 4,
            ..counters
        };
        let args_srt = encode_descriptor(destination, 32, 1, 0x00005204);
        let plan_args = plan(Program::AceArgs, &args, span(root, &args_srt), None, None).unwrap();
        assert_eq!(plan_args.ranges, [destination..destination + 12]);
        assert_eq!(
            Program::AceArgs.bind_user_data(&args, destination),
            [destination as u32, (destination >> 32) as u32]
        );
        let modified_addressing = encode_descriptor(destination, 32, 1, 0x00805204);
        assert!(
            plan(
                Program::AceArgs,
                &args,
                span(root, &modified_addressing),
                None,
                None
            )
            .is_err()
        );
        let expected = [0u32, 1, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert!(verify_result(Program::AceArgs, &[], &[vec![0; 12]]).is_err());
        verify_result(Program::AceArgs, &[], &[expected]).unwrap();
    }

    #[test]
    fn ace_allocator_accepts_only_legal_atomic_outcomes() {
        let before = (ACE_ALLOCATION_LIMIT - 15).to_le_bytes();
        let records = [1u32, 17, 0, 0x8000_0032].map(u32::to_le_bytes).concat();
        let storage = [span(ARENA_VA, &before), span(LIST_VA, &records)];
        validate_runtime(Program::AceAllocate, &storage).unwrap();
        let tag = 0x8000_0000 | ((ACE_ALLOCATION_LIMIT - 15) >> 4);
        let new_counter = (ACE_ALLOCATION_LIMIT + 33).to_le_bytes().to_vec();
        for (a, b) in [(tag, u32::MAX), (u32::MAX, tag)] {
            let new_records = [a, b, 0, 0x8000_0032].map(u32::to_le_bytes).concat();
            verify_result(
                Program::AceAllocate,
                &storage,
                &[new_counter.clone(), new_records],
            )
            .unwrap();
        }
        let impossible = [tag, tag + 1, 0, 0x8000_0032]
            .map(u32::to_le_bytes)
            .concat();
        assert!(verify_result(Program::AceAllocate, &storage, &[new_counter, impossible]).is_err());
        let near_wrap = (u32::MAX - 15).to_le_bytes();
        assert!(
            validate_runtime(
                Program::AceAllocate,
                &[span(ARENA_VA, &near_wrap), storage[1]]
            )
            .is_err()
        );
    }

    #[test]
    fn ace_fold_proves_distinct_sparse_indices_and_preserves_padding() {
        let row_one_width_one = (1u32 << 29) | 1;
        let row_two_width_seven = (7u32 << 29) | 2;
        let list = [row_two_width_seven, row_one_width_one]
            .map(u32::to_le_bytes)
            .concat();
        let records = [0x1234_5678u32, 0x8000_0123, 13]
            .map(u32::to_le_bytes)
            .concat();
        let mut raw = vec![0x5a; 48];
        raw[0x10..0x14].copy_from_slice(&0x30000u32.to_le_bytes());
        raw[0x20..0x24].copy_from_slice(&5u32.to_le_bytes());
        let storage = [
            span(LIST_VA, &list),
            span(TABLE_VA, &records),
            span(ARENA_VA, &raw),
        ];
        validate_runtime(Program::AceFold, &storage).unwrap();
        let expected_records = [0x1234_5678u32, 0xffff_8123, 0x0002_ffff]
            .map(u32::to_le_bytes)
            .concat();
        let mut expected_raw = raw.clone();
        expected_raw[0x10..0x14].copy_from_slice(&65536u32.to_le_bytes());
        expected_raw[0x20..0x24].copy_from_slice(&1u32.to_le_bytes());
        let mut output = [list.clone(), expected_records, expected_raw];
        verify_result(Program::AceFold, &storage, &output).unwrap();
        output[2][0x14] ^= 1;
        assert!(verify_result(Program::AceFold, &storage, &output).is_err());
        let duplicate = [row_one_width_one, 1].map(u32::to_le_bytes).concat();
        let oob = [row_one_width_one, 3].map(u32::to_le_bytes).concat();
        for invalid in [&duplicate, &oob] {
            assert!(
                validate_runtime(
                    Program::AceFold,
                    &[span(LIST_VA, invalid), storage[1], storage[2]]
                )
                .is_err()
            );
        }
    }

    #[test]
    fn indirect_record_initializer_preserves_half_of_every_record() {
        let root = 0x104b_abee_40u64;
        let records = DRAW_RECORD_GROUPS * DRAW_RECORD_THREADS;
        let bytes = (records * DRAW_RECORD_STRIDE) as usize;
        let request = Request {
            groups: [DRAW_RECORD_GROUPS, 1, 1],
            threads: [DRAW_RECORD_THREADS, 1, 1],
            initiator: 0x41,
            rsrc1: 0x402c_0001,
            rsrc2: 0x86,
            rsrc3: 0,
            user_data: [root as u32, (root >> 32) as u32, 32, 0, 0, 0],
        };
        let descriptor = [
            ARENA_VA as u32,
            ((ARENA_VA >> 32) as u32) | (1 << 16),
            bytes as u32,
            0x3000_5004,
        ]
        .map(u32::to_le_bytes)
        .concat();
        let planned = plan(
            Program::InitDrawRecords,
            &request,
            span(root, &descriptor),
            None,
            None,
        )
        .unwrap();
        assert_eq!(planned.ranges, [ARENA_VA..ARENA_VA + bytes as u64]);
        let mut bad_stride = request;
        bad_stride.user_data[2] = 16;
        assert!(
            plan(
                Program::InitDrawRecords,
                &bad_stride,
                span(root, &descriptor),
                None,
                None
            )
            .is_err()
        );

        let before: Vec<_> = (0..bytes).map(|index| (index / 32 % 251) as u8).collect();
        let pattern = [0u32, 1, 0, 0].map(u32::to_le_bytes).concat();
        let mut output = before.clone();
        for record in output.chunks_exact_mut(32) {
            record[..16].copy_from_slice(&pattern);
        }
        let storage = [span(ARENA_VA, &before)];
        verify_result(Program::InitDrawRecords, &storage, &[output.clone()]).unwrap();
        output[bytes - 1] ^= 1;
        assert!(verify_result(Program::InitDrawRecords, &storage, &[output]).is_err());
    }

    #[test]
    #[ignore = "requires the actual local allocator captures; CPU validation only"]
    fn captured_worklist_validates_typed_ranges_and_direct_lowering() {
        let expected = [
            vec![0x10dc022800..0x10dc023800, 0x10d22bfaa0..0x10d22bfaa4],
            vec![
                ARENA_VA..ARENA_VA + ARENA_BYTES as u64,
                TABLE_VA..TABLE_VA + 4096,
            ],
            vec![
                ARENA_VA..ARENA_VA + ARENA_BYTES as u64,
                ARGS..ARGS + 12,
                LIST_VA..LIST_VA + 1024,
            ],
        ];
        for index in [0, 1, 2, 4] {
            let capture = Capture::open(index);
            let ranges = capture.ranges();
            let expected_index = if index == 4 { 1 } else { index };
            assert_eq!(ranges, expected[expected_index]);
            let program = Program::from_code(&capture.shader).unwrap();
            validate_runtime(program, &capture.inputs(&ranges)).unwrap();
            let lowering = lower(program, &capture.shader).unwrap();
            eprintln!(
                "{program:?} {} VGPR / {} optimized DWORDs",
                lowering.vgprs,
                lowering.code.len()
            );
        }
        let indirect = Capture::open(3);
        let mut ranges = expected[1].clone();
        ranges.extend([EXTRA_VA..EXTRA_VA + 40000, LIST_VA..LIST_VA + 1024]);
        assert_eq!(indirect.consume(None).unwrap(), ranges);
        let zero = [0u32, 1, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(indirect.consume(Some(&zero)).unwrap(), ranges);
        assert!(indirect.consume(Some(&[0; 12])).is_err());
        let mut nonzero = zero;
        nonzero[0] = 1;
        assert!(indirect.consume(Some(&nonzero)).is_err());
    }

    #[test]
    #[ignore = "requires exclusive Raphael hardware and the actual local allocator captures"]
    fn captured_worklist_native_produces_and_consumes_ordered_zero_arguments() {
        let node = std::env::var("NEO_WORKLIST_RENDER_NODE").expect("selected Raphael render node");
        let device = Device::open(&node).unwrap();
        Capture::open(0).execute(&device);
        let mut coalesce = Capture::open(1).execute(&device);
        let mut build = Capture::open(2);
        build.buffers[0] = std::mem::take(&mut coalesce[0]);
        let mut published = build.execute(&device);
        Capture::open(3).consume(Some(&published[1])).unwrap();
        let mut last = Capture::open(4);
        last.buffers[0] = std::mem::take(&mut published[0]);
        last.buffers[1] = std::mem::take(&mut coalesce[1]);
        last.execute(&device);
    }
}
