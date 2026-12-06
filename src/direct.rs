//! Direct drive: run the guest's own draws and dispatches on the GFX10.3 ring.
//!
//! The guest's memory is wrapped in place (userptr) and mapped at the guest's own GPU virtual
//! addresses inside one sparse reservation, so every descriptor, table and pointer the guest
//! wrote resolves on the GPU without translation. A draw or dispatch is the guest's register
//! state with the program addresses replaced by RDNA 2 lowerings of the guest's shaders.
//!
//! Work is batched into one indirect buffer until the caller needs its effects in guest memory
//! (`flush`). Nothing here inspects what a shader reads: selection stays on the GPU.

use crate::isa::rdna2;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{c_int, c_ulong, c_void};
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::null_mut;
use std::time::{Duration, Instant};

type DevH = *mut c_void;
type BoH = *mut c_void;
type VaH = *mut c_void;
type CtxH = *mut c_void;

#[repr(C)]
struct BoAllocRequest {
    alloc_size: u64,
    phys_alignment: u64,
    preferred_heap: u32,
    flags: u64,
}

#[repr(C)]
struct BoListEntry {
    bo_handle: u32,
    bo_priority: u32,
}

#[repr(C)]
struct CsChunk {
    chunk_id: u32,
    length_dw: u32,
    chunk_data: u64,
}

#[repr(C)]
struct CsChunkIb {
    _pad: u32,
    flags: u32,
    va_start: u64,
    ib_bytes: u32,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
}

#[repr(C)]
struct CsFence {
    context: CtxH,
    ip_type: u32,
    ip_instance: u32,
    ring: u32,
    fence: u64,
}

#[repr(C)]
struct GemUserptr {
    addr: u64,
    size: u64,
    flags: u32,
    handle: u32,
}

#[repr(C)]
struct GemVa {
    handle: u32,
    _pad: u32,
    operation: u32,
    flags: u32,
    va_address: u64,
    offset_in_bo: u64,
    map_size: u64,
}

#[repr(C)]
struct GemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

unsafe extern "C" {
    fn amdgpu_device_initialize2(
        fd: c_int,
        deduplicate: bool,
        major: *mut u32,
        minor: *mut u32,
        dev: *mut DevH,
    ) -> c_int;
    fn amdgpu_device_get_fd(dev: DevH) -> c_int;
    fn amdgpu_device_deinitialize(dev: DevH) -> c_int;
    fn amdgpu_bo_alloc(dev: DevH, req: *mut BoAllocRequest, bo: *mut BoH) -> c_int;
    fn amdgpu_bo_cpu_map(bo: BoH, cpu: *mut *mut c_void) -> c_int;
    fn amdgpu_bo_export(bo: BoH, ty: u32, handle: *mut u32) -> c_int;
    fn amdgpu_va_range_alloc(
        dev: DevH,
        ty: u32,
        size: u64,
        align: u64,
        base_required: u64,
        va: *mut u64,
        handle: *mut VaH,
        flags: u64,
    ) -> c_int;
    fn amdgpu_bo_va_op(bo: BoH, offset: u64, size: u64, addr: u64, flags: u64, ops: u32) -> c_int;
    fn amdgpu_bo_va_op_raw(
        dev: DevH,
        bo: BoH,
        offset: u64,
        size: u64,
        addr: u64,
        flags: u64,
        ops: u32,
    ) -> c_int;
    fn amdgpu_cs_ctx_create(dev: DevH, ctx: *mut CtxH) -> c_int;
    fn amdgpu_cs_query_reset_state2(ctx: CtxH, flags: *mut u64) -> c_int;
    fn amdgpu_bo_list_create_raw(dev: DevH, n: u32, entries: *const BoListEntry, handle: *mut u32) -> c_int;
    fn amdgpu_bo_list_destroy_raw(dev: DevH, handle: u32) -> c_int;
    fn amdgpu_cs_submit_raw2(
        dev: DevH,
        ctx: CtxH,
        bo_list: u32,
        n: c_int,
        chunks: *mut CsChunk,
        seq: *mut u64,
    ) -> c_int;
    fn amdgpu_cs_query_fence_status(f: *mut CsFence, timeout_ns: u64, flags: u64, expired: *mut u32) -> c_int;
    fn drmCommandWriteRead(fd: c_int, index: c_ulong, data: *mut c_void, size: c_ulong) -> c_int;
    fn drmIoctl(fd: c_int, request: c_ulong, arg: *mut c_void) -> c_int;
    fn drmPrimeFDToHandle(fd: c_int, prime_fd: c_int, handle: *mut u32) -> c_int;
}

const PAGE: u64 = 4096;
const DOMAIN_GTT: u32 = 2;
const CREATE_CPU_ACCESS: u64 = 1;
const VM_RWX: u64 = (1 << 1) | (1 << 2) | (1 << 3);
const VM_PRT: u64 = 1 << 4;
const VA_OP_MAP: u32 = 1;
const VA_OP_REPLACE: u32 = 4;
const DRM_AMDGPU_GEM_VA: c_ulong = 0x08;
const DRM_AMDGPU_GEM_USERPTR: c_ulong = 0x11;
const USERPTR_REGISTER: u32 = 8;
const USERPTR_VALIDATE: u32 = 4;
// DRM_IOW(0x09, struct drm_gem_close)
const DRM_IOCTL_GEM_CLOSE: c_ulong = 0x4008_6409;
const CHUNK_ID_IB: u32 = 1;
const IP_GFX: u32 = 0;

/// The guest address window kept sparse. The library's own buffers are allocated below it.
pub const GUEST_LO: u64 = 0x8_0000_0000;
pub const GUEST_HI: u64 = 0x1000_0000_0000;
/// Guest ranges are wrapped in pieces of at most this size, cut at multiples of it.
const CHUNK: u64 = 256 << 20;
const UDMABUF_CREATE: c_ulong = 0x4018_7542;
/// The kernel's default size limit for one buffer made from a memory file.
const BACKING_CHUNK: u64 = 64 << 20;
const IB_DWORDS: usize = 1 << 19;
const HEAP_BYTES: u64 = 64 << 20;
const FENCE_MARKER: u32 = 0xd1ec_7f1e;

static READ_SURFACE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/direct_read_surface.bin"));

fn check(r: c_int, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed: {r} ({})", std::io::Error::from_raw_os_error(r.abs())))
    }
}

struct OwnBo {
    va: u64,
    size: u64,
    cpu: *mut u8,
    kms: u32,
}

/// One register write in the numbering of a SET_*_REG packet (dword offset in its bank).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Reg {
    pub offset: u32,
    pub value: u32,
}

/// A guest program for one stage. `pgm_lo` is the SH register that holds its address.
pub struct Program<'a> {
    pub pgm_lo: u32,
    pub guest_va: u64,
    pub hash: u64,
    pub code: &'a [u32],
    pub wave32: bool,
}

pub enum Launch {
    Auto { vertices: u32 },
    Indexed { index_va: u64, max_indices: u32, count: u32 },
    /// The four DRAW_INDIRECT body dwords as the guest wrote them, with its SET_BASE address.
    Indirect { base: u64, body: [u32; 4] },
    IndexedIndirect { base: u64, body: [u32; 4], index_va: u64, max_indices: u32 },
}

pub struct Draw<'a> {
    pub context: &'a [Reg],
    pub shader: &'a [Reg],
    pub uconfig: &'a [Reg],
    pub programs: &'a [Program<'a>],
    pub primitive_type: u32,
    pub index_type: u32,
    pub instances: u32,
    pub initiator: u32,
    pub launch: Launch,
}

pub enum ComputeLaunch {
    Direct { counts: [u32; 3], initiator: u32 },
    Indirect { args_va: u64, initiator: u32 },
}

pub struct Dispatch<'a> {
    pub program: Program<'a>,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub start: [u32; 3],
    /// (register offset from COMPUTE_USER_DATA_0, value)
    pub user: &'a [Reg],
    pub launch: ComputeLaunch,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub draws: u64,
    pub dispatches: u64,
    pub submits: u64,
    pub lowered: u64,
    pub guest_bytes: u64,
    pub guest_buffers: u64,
    pub gpu_ns: u64,
    pub backing_bytes: u64,
    pub backing_buffers: u64,
}

struct Lowered {
    va: u64,
    vgprs: u32,
    /// The program's shader-local memory takes twice the bytes the guest asked for.
    local_memory_spread: bool,
}

/// What launches cost on this GPU, learned as they run, so that work is cut into submissions the
/// kernel does not take for a hang (it resets the GPU when one runs longer than its limit).
/// `NEO_DIRECT_PROFILE=<submissions>`: the GPU writes its clock after every launch and ordering
/// point, and the time between two readings is charged to what ran between them. A report goes
/// to stderr every that many submissions.
struct Profile {
    va: u64,
    cpu: *mut u64,
    /// What each clock reading of the submission being built comes after.
    keys: Vec<u64>,
    /// The launch emitted last, not yet followed by a reading.
    pending: Option<u64>,
    totals: HashMap<u64, (u64, u64)>,
    labels: HashMap<u64, String>,
    submits: u64,
    wall_ns: u64,
    every: u64,
}

const PROFILE_SLOTS: usize = 16384;
const PROFILE_START: u64 = 0;
const PROFILE_SYNC: u64 = 1;

#[derive(Default)]
struct Pace {
    /// Nanoseconds per unit of work by program: a unit is a thread for a dispatch with known
    /// counts and a launch for everything else.
    rates: HashMap<u64, f64>,
    /// Launches in the submission being built, as (program, units).
    launches: Vec<(u64, f64)>,
    /// What they are expected to take.
    estimate_ns: f64,
    target_ns: f64,
}

/// The memory file behind the guest's shared memory, given to the GPU as buffers of its own:
/// the GPU then follows the guest's views of the file without pinning host mappings at each
/// submission, and whatever the host does to those mappings cannot fail a submission.
struct Backing {
    memfd: c_int,
    size: u64,
    inode: u64,
    maker: std::fs::File,
    /// Imported buffers by chunk index.
    chunks: BTreeMap<u64, u32>,
    /// Views now mapped for the GPU: guest address to (size, chunk index, offset in the chunk).
    mapped: BTreeMap<u64, (u64, u64, u64)>,
}

pub struct Direct {
    dev: DevH,
    fd: c_int,
    _file: OwnedFd,
    ctx: CtxH,
    guest: BTreeMap<u64, (u64, u32)>,
    backing: Option<Backing>,
    follow_host: bool,
    sync_seq: u32,
    /// Whether anything was launched since the last `sync`.
    unsynced: bool,
    guard: Option<(unsafe extern "C" fn() -> bool, unsafe extern "C" fn())>,
    /// Reads a count that moves when the host's mappings change, and the count they were last
    /// read at.
    epoch: Option<unsafe extern "C" fn() -> u64>,
    synced_epoch: Option<u64>,
    own: Vec<OwnBo>,
    ib: OwnBo,
    marker: OwnBo,
    heap: Vec<(OwnBo, u64)>,
    shaders: HashMap<(u64, u64), Result<Lowered, String>>,
    stream: Vec<u32>,
    work: bool,
    emitted: [HashMap<u32, u32>; 3],
    /// Every register the guest stream has set, replayed when a new indirect buffer starts.
    shadow: [BTreeMap<u32, u32>; 3],
    /// Stateful packets (index base, instance count and the like) by key, replayed the same way.
    sticky: BTreeMap<u32, Vec<u32>>,
    /// The surface reader: its code address and the indices in `own` of its parameter block and
    /// its output buffer.
    reader: Option<(u64, usize, usize)>,
    launched_at_flush: u64,
    launch_limit: u64,
    /// The compute units that run programs with shader-local memory (`NEO_DIRECT_LDS_CUS`, a
    /// hexadecimal mask). A unit whose local memory is unreliable is left out of it.
    lds_cus: u32,
    /// Compute programs keep to the reliable half of each row of shader-local memory (see
    /// `rdna2::Quirks::spread_local_memory`); `NEO_DIRECT_LDS_SPREAD=0` turns it off.
    spread_local_memory: bool,
    /// Programs reported as using too much shader-local memory to spread.
    unspread: HashSet<u64>,
    pace: Pace,
    profile: Option<Profile>,
    /// The key `pace_launch` was last asked about.
    pace_last: u64,
    /// The programs bound for draws, by stage register, as one key for `pace`.
    bound: BTreeMap<u32, u64>,
    /// Start of the register packet that may still be extended, with its bank and first offset.
    run: Option<(usize, usize, u32)>,
    pub stats: Stats,
    pub trace: bool,
}

// The handles are plain kernel objects; the owner serializes all use.
unsafe impl Send for Direct {}

const BANK_CONTEXT: usize = 0;
const BANK_SH: usize = 1;
const BANK_UCONFIG: usize = 2;

const IT_NOP: u32 = 0x10;
const IT_SET_BASE: u32 = 0x11;
const IT_WRITE_DATA: u32 = 0x37;
const IT_DMA_DATA: u32 = 0x50;
const IT_INDEX_BUFFER_SIZE: u32 = 0x13;
const IT_DISPATCH_DIRECT: u32 = 0x15;
const IT_DISPATCH_INDIRECT: u32 = 0x16;
const IT_DRAW_INDIRECT: u32 = 0x24;
const IT_DRAW_INDEX_INDIRECT: u32 = 0x25;
const IT_INDEX_BASE: u32 = 0x26;
const IT_DRAW_INDEX_2: u32 = 0x27;
const IT_DRAW_INDEX_AUTO: u32 = 0x2d;
const IT_NUM_INSTANCES: u32 = 0x2f;
const IT_SET_CONTEXT_REG: u32 = 0x69;
const IT_SET_SH_REG: u32 = 0x76;
const IT_SET_UCONFIG_REG: u32 = 0x79;
const IT_SET_UCONFIG_REG_INDEX: u32 = 0x7a;
const IT_SET_SH_REG_INDEX: u32 = 0x9b;

const UC_VGT_PRIMITIVE_TYPE: u32 = 0x242;
const UC_VGT_INDEX_TYPE: u32 = 0x243;

const SH_PS: u32 = 0x08;
const SH_VS: u32 = 0x48;
const SH_GS: u32 = 0x88;
const SH_ES: u32 = 0xc8;
const SH_HS: u32 = 0x108;
const SH_LS: u32 = 0x148;
const SH_COMPUTE_START_X: u32 = 0x204;
const SH_COMPUTE_NUM_THREAD_X: u32 = 0x207;
const SH_COMPUTE_PGM_LO: u32 = 0x20c;
const SH_COMPUTE_PGM_RSRC1: u32 = 0x212;
const SH_COMPUTE_RESOURCE_LIMITS: u32 = 0x215;
const SH_COMPUTE_STATIC_THREAD_MGMT_SE0: u32 = 0x216;
const SH_COMPUTE_TMPRING_SIZE: u32 = 0x218;
const SH_COMPUTE_STATIC_THREAD_MGMT_SE2: u32 = 0x219;
const SH_COMPUTE_PGM_RSRC3: u32 = 0x228;
const SH_COMPUTE_USER_DATA_0: u32 = 0x240;

/// `NEO_DIRECT_SHADING_RATE=2` (or `2x1`, `1x2`): pixel shaders run once per block of that many
/// pixels, with every size and coordinate unchanged; edges keep their full resolution. The
/// value has the X rate in bit 0 and the Y rate in bit 4, 0 when off.
fn shading_rate() -> u32 {
    static RATE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| match std::env::var("NEO_DIRECT_SHADING_RATE").as_deref() {
        Ok("2") | Ok("2x2") => 0x11,
        Ok("2x1") => 0x01,
        Ok("1x2") => 0x10,
        _ => 0,
    })
}

const HOST_DEFAULTS: &[(usize, u32, u32)] = &[
    (BANK_SH, 0x030, 7), // SPI_SHADER_REQ_CTRL_PS
    (BANK_SH, 0x032, 0),
    (BANK_SH, 0x033, 0),
    (BANK_SH, 0x034, 0),
    (BANK_SH, 0x035, 0),
    (BANK_SH, 0x070, 0), // SPI_SHADER_REQ_CTRL_VS
    (BANK_SH, 0x072, 0),
    (BANK_SH, 0x073, 0),
    (BANK_SH, 0x074, 0),
    (BANK_SH, 0x075, 0),
    (BANK_SH, 0x0b2, 0),
    (BANK_SH, 0x0b3, 0),
    (BANK_SH, 0x0b4, 0),
    (BANK_SH, 0x0b5, 0),
    (BANK_SH, 0x132, 0),
    (BANK_SH, 0x133, 0),
    (BANK_SH, 0x134, 0),
    (BANK_SH, 0x135, 0),
    (BANK_SH, 0x224, 0), // COMPUTE_USER_ACCUM_0..3
    (BANK_SH, 0x225, 0),
    (BANK_SH, 0x226, 0),
    (BANK_SH, 0x227, 0),
    (BANK_SH, 0x27d, 0), // COMPUTE_DISPATCH_TUNNEL
    (BANK_CONTEXT, 0x00e, 0x0000_0002), // DB_DFSM_CONTROL
    (BANK_CONTEXT, CX_DB_RMI_L2_CACHE_CONTROL, 0x0015_0055),
    (BANK_CONTEXT, 0x020, 0), // TA_BC_BASE_ADDR
    (BANK_CONTEXT, 0x021, 0),
    (BANK_CONTEXT, CX_CB_RMI_GL2_CACHE_CONTROL, 0x0044_0044),
    (BANK_CONTEXT, 0x1d4, 0x0000_00ff), // SX_PS_DOWNCONVERT_CONTROL
    (BANK_CONTEXT, 0x20c, 0x0000_0041), // PA_SU_SMALL_PRIM_FILTER_CNTL
    (BANK_CONTEXT, 0x286, 0x4280_0000), // VGT_HOS_MAX_TESS_LEVEL
    (BANK_CONTEXT, 0x2ab, 0x0000_0001), // VGT_ESGS_RING_ITEMSIZE
    (BANK_CONTEXT, 0x2d4, 0xd818_1e0c), // VGT_TESS_DISTRIBUTION
    (BANK_CONTEXT, 0x312, 0x03ff_0054), // PA_SC_BINNER_CNTL_1
    (BANK_CONTEXT, 0x314, 0x0000_0200), // PA_SC_NGG_MODE_CNTL
    (BANK_CONTEXT, 0x316, 0x0000_000e), // VGT_VERTEX_REUSE_BLOCK_CNTL
    (BANK_CONTEXT, 0x20e, 0x0000_0078), // PA_CL_NGG_CNTL
    (BANK_CONTEXT, 0x212, 0x0000_0200), // PA_CL_VRS_CNTL
    (BANK_CONTEXT, 0x103, 0xffff_ffff), // VGT_MULTI_PRIM_IB_RESET_INDX
    (BANK_CONTEXT, 0x280, 0x0008_0008), // PA_SU_POINT_SIZE
    (BANK_CONTEXT, 0x281, 0xffff_0000), // PA_SU_POINT_MINMAX
    (BANK_CONTEXT, 0x1b5, 0x0000_086b), // SPI_INTERP_CONTROL_0
    (BANK_CONTEXT, 0x2f9, 0x0000_002d), // PA_SU_VTX_CNTL
    (BANK_CONTEXT, 0x206, 0x0000_043f), // PA_CL_VTE_CNTL
    (BANK_CONTEXT, 0x20a, 0x3f80_0000), // PA_SU_LINE_STIPPLE_SCALE
    // Rasterizer and color-pipe setup the guest's GPU has built in and its streams never write.
    (BANK_CONTEXT, 0x081, 0x8000_0000), // PA_SC_WINDOW_SCISSOR_TL, no window offset
    (BANK_CONTEXT, 0x082, 0x4000_4000), // PA_SC_WINDOW_SCISSOR_BR
    (BANK_CONTEXT, 0x083, 0x0000_ffff), // PA_SC_CLIPRECT_RULE
    (BANK_CONTEXT, 0x109, 0x0000_0418), // CB_DCC_CONTROL
    (BANK_CONTEXT, 0x201, 0x0013_0000), // DB_EQAA
    (BANK_CONTEXT, 0x202, 0x00cc_0010), // CB_COLOR_CONTROL: normal mode, copy
    (BANK_CONTEXT, 0x20b, 0xc000_0000), // PA_SU_PRIM_FILTER_CNTL
    (BANK_CONTEXT, 0x292, 0x0000_0022), // PA_SC_MODE_CNTL_0
    (BANK_CONTEXT, 0x293, 0x7602_01bc), // PA_SC_MODE_CNTL_1
    (BANK_CONTEXT, 0x2dc, 0x0001_8700), // DB_ALPHA_TO_MASK
    (BANK_CONTEXT, 0x311, 0x19fc_0120), // PA_SC_BINNER_CNTL_0: binning disabled
    (BANK_UCONFIG, 0x07b, 0x0000_0020), // CP_COHER_START_DELAY
    (BANK_UCONFIG, 0x249, 0),           // GE_MIN_VTX_INDX
    (BANK_UCONFIG, 0x24a, 0),           // GE_INDX_OFFSET
    (BANK_UCONFIG, 0x259, 0xffff_ffff), // GE_MAX_VTX_INDX
    (BANK_UCONFIG, 0x25a, 0),           // VGT_INSTANCE_BASE_ID
    (BANK_UCONFIG, 0x25f, 0),           // GE_STEREO_CNTL
    (BANK_UCONFIG, 0x260, 0x0000_07fe), // GE_PC_ALLOC: all 1023 parameter cache lines
    (BANK_UCONFIG, 0x262, 0),           // GE_USER_VGPR_EN
    (BANK_UCONFIG, 0x380, 0),           // TA_CS_BC_BASE_ADDR
    (BANK_UCONFIG, 0x381, 0),
];
/// Cache policies of this GPU's memory interface, which no guest value replaces.
const CX_DB_RMI_L2_CACHE_CONTROL: u32 = 0x01f;
const CX_CB_RMI_GL2_CACHE_CONTROL: u32 = 0x104;

/// The value this GPU needs in a register for what the guest's value asks of its own GPU.
fn host_value(bank: usize, offset: u32, value: u32) -> u32 {
    const CX_VGT_SHADER_STAGES_EN: u32 = 0x2d5;
    match (bank, offset) {
        (BANK_CONTEXT, CX_VGT_SHADER_STAGES_EN) => {
            let mut stages = value;
            // The guest's primitive generator runs its merged program without naming an ES
            // stage. Here that program is the ES stage: the real one, or the domain shader
            // when tessellation feeds it.
            const PRIMGEN_EN: u32 = 1 << 13;
            const HS_EN: u32 = 1 << 2;
            const ES_EN: u32 = 3 << 3;
            if stages & PRIMGEN_EN != 0 && stages & ES_EN == 0 {
                stages |= if stages & HS_EN != 0 { 1 << 3 } else { 2 << 3 };
            }
            // MAX_PRIMGRP_IN_WAVE, which this GPU wants at 2.
            if stages & (0xf << 15) == 0 {
                stages |= 2 << 15;
            }
            stages
        }
        _ => value,
    }
}

/// Checks that a command stream is a whole number of well-formed packets, because a stream that
/// is not hangs the ring and resets the GPU.
fn well_formed(stream: &[u32]) -> Result<(), String> {
    let mut at = 0;
    while at < stream.len() {
        let header = stream[at];
        let size = match header >> 30 {
            // A NOP whose count is all ones is a single DWORD.
            3 if header & 0x3fff_ff00 == 0x3fff_1000 => 1,
            3 => 2 + ((header >> 16) & 0x3fff) as usize,
            2 => 1,
            _ => return Err(format!("command stream DWORD {at:#x} is not a packet header: {header:#010x}")),
        };
        if at + size > stream.len() {
            return Err(format!("the packet at command stream DWORD {at:#x} ({header:#010x}) runs past the end"));
        }
        at += size;
    }
    Ok(())
}

fn pkt3(op: u32, body: usize, compute: bool) -> u32 {
    (3 << 30) | (((body as u32 - 1) & 0x3fff) << 16) | (op << 8) | ((compute as u32) << 1)
}

/// The stage RSRC1 register that sizes the VGPR allocation of the program at `pgm_lo`.
fn rsrc1_of(pgm_lo: u32) -> u32 {
    match pgm_lo {
        // The merged NGG program is addressed through the ES registers and sized by the GS ones.
        SH_ES => SH_GS + 2,
        SH_COMPUTE_PGM_LO => SH_COMPUTE_PGM_RSRC1,
        other => other + 2,
    }
}

fn sh_allowed(offset: u32) -> bool {
    // Each stage's program, resource and user data registers, and the user data addresses that
    // the GS and HS stages take ahead of them. RSRC3 and RSRC4 stay this GPU's own.
    matches!(offset, 0x82 | 0x83 | 0x102 | 0x103)
        || [SH_PS, SH_VS, SH_GS, SH_ES, SH_HS, SH_LS]
            .iter()
            .any(|&base| (base..base + 0x24).contains(&offset))
}

fn uconfig_allowed(offset: u32) -> bool {
    (0x240..0x280).contains(&offset) && offset != UC_VGT_PRIMITIVE_TYPE && offset != UC_VGT_INDEX_TYPE
}

impl Direct {
    pub fn open(node: &str) -> Result<Direct, String> {
        let file: OwnedFd = OpenOptions::new()
            .read(true)
            .write(true)
            .open(node)
            .map_err(|e| format!("{node}: {e}"))?
            .into();
        let (mut major, mut minor, mut dev) = (0, 0, null_mut());
        // A device of its own: the process may already drive this GPU through another device,
        // and handles and address space belong to the file a device was opened on.
        check(
            unsafe { amdgpu_device_initialize2(file.as_raw_fd(), false, &mut major, &mut minor, &mut dev) },
            "device init",
        )?;
        let fd = unsafe { amdgpu_device_get_fd(dev) };
        let mut ctx = null_mut();
        check(unsafe { amdgpu_cs_ctx_create(dev, &mut ctx) }, "ctx create")?;

        // Reserve the guest window before any allocation so the allocator stays out of it.
        let (mut va, mut handle) = (0u64, null_mut());
        check(
            unsafe {
                amdgpu_va_range_alloc(dev, 0, GUEST_HI - GUEST_LO, PAGE, GUEST_LO, &mut va, &mut handle, 0)
            },
            "guest window reservation",
        )?;
        if va != GUEST_LO {
            return Err(format!("guest window reserved at {va:#x}"));
        }
        check(
            unsafe {
                amdgpu_bo_va_op_raw(dev, null_mut(), 0, GUEST_HI - GUEST_LO, GUEST_LO, VM_PRT, VA_OP_MAP)
            },
            "guest window sparse map",
        )?;

        let mut direct = Direct {
            dev,
            fd,
            _file: file,
            ctx,
            guest: BTreeMap::new(),
            backing: None,
            follow_host: false,
            sync_seq: 0,
            unsynced: false,
            guard: None,
            epoch: None,
            synced_epoch: None,
            own: Vec::new(),
            ib: OwnBo { va: 0, size: 0, cpu: null_mut(), kms: 0 },
            marker: OwnBo { va: 0, size: 0, cpu: null_mut(), kms: 0 },
            heap: Vec::new(),
            shaders: HashMap::new(),
            stream: Vec::with_capacity(IB_DWORDS),
            work: false,
            emitted: Default::default(),
            shadow: Default::default(),
            sticky: BTreeMap::new(),
            reader: None,
            launched_at_flush: 0,
            pace: Pace {
                target_ns: std::env::var("NEO_DIRECT_SUBMIT_MS")
                    .ok()
                    .and_then(|value| value.parse::<f64>().ok())
                    .unwrap_or(300.0)
                    * 1e6,
                ..Default::default()
            },
            profile: None,
            pace_last: 0,
            bound: BTreeMap::new(),
            launch_limit: std::env::var("NEO_DIRECT_LAUNCHES_PER_SUBMIT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(8192),
            spread_local_memory: std::env::var("NEO_DIRECT_LDS_SPREAD").map_or(true, |value| value != "0"),
            unspread: HashSet::new(),
            lds_cus: std::env::var("NEO_DIRECT_LDS_CUS")
                .ok()
                .and_then(|value| u32::from_str_radix(value.trim_start_matches("0x"), 16).ok())
                .filter(|&mask| mask != 0)
                .unwrap_or(u32::MAX),
            run: None,
            stats: Stats::default(),
            trace: std::env::var_os("NEO_DIRECT_TRACE").is_some(),
        };
        direct.ib = direct.alloc((IB_DWORDS * 4) as u64)?;
        direct.marker = direct.alloc(PAGE)?;
        if let Some(every) = std::env::var("NEO_DIRECT_PROFILE").ok().and_then(|value| value.parse::<u64>().ok()) {
            let bo = direct.alloc((PROFILE_SLOTS * 8) as u64)?;
            direct.profile = Some(Profile {
                va: bo.va,
                cpu: bo.cpu.cast(),
                keys: Vec::new(),
                pending: None,
                totals: HashMap::new(),
                labels: HashMap::from([(PROFILE_SYNC, "ordering point".to_string())]),
                submits: 0,
                wall_ns: 0,
                every: every.max(1),
            });
            direct.own.push(bo);
        }
        Ok(direct)
    }

    fn alloc(&mut self, size: u64) -> Result<OwnBo, String> {
        let size = size.next_multiple_of(PAGE);
        let mut request = BoAllocRequest {
            alloc_size: size,
            phys_alignment: PAGE,
            preferred_heap: DOMAIN_GTT,
            flags: CREATE_CPU_ACCESS,
        };
        let mut bo = null_mut();
        check(unsafe { amdgpu_bo_alloc(self.dev, &mut request, &mut bo) }, "bo alloc")?;
        let (mut va, mut handle) = (0u64, null_mut());
        check(
            unsafe { amdgpu_va_range_alloc(self.dev, 0, size, 1 << 16, 0, &mut va, &mut handle, 0) },
            "bo VA alloc",
        )?;
        if va < GUEST_HI && va + size > GUEST_LO {
            return Err(format!("own buffer landed in the guest window at {va:#x}"));
        }
        check(unsafe { amdgpu_bo_va_op(bo, 0, size, va, VM_RWX, VA_OP_MAP) }, "bo VA map")?;
        let mut cpu = null_mut();
        check(unsafe { amdgpu_bo_cpu_map(bo, &mut cpu) }, "bo cpu map")?;
        let mut kms = 0;
        check(unsafe { amdgpu_bo_export(bo, 1, &mut kms) }, "bo export")?;
        unsafe { std::ptr::write_bytes(cpu.cast::<u8>(), 0, size as usize) };
        Ok(OwnBo { va, size, cpu: cpu.cast(), kms })
    }

    fn gem_va(&self, handle: u32, operation: u32, flags: u64, va: u64, size: u64) -> Result<(), String> {
        self.gem_va_at(handle, operation, flags, va, size, 0)
    }

    fn gem_va_at(&self, handle: u32, operation: u32, flags: u64, va: u64, size: u64, offset: u64) -> Result<(), String> {
        let mut args = GemVa {
            handle,
            _pad: 0,
            operation,
            flags: flags as u32,
            va_address: va,
            offset_in_bo: offset,
            map_size: size,
        };
        check(
            unsafe {
                drmCommandWriteRead(
                    self.fd,
                    DRM_AMDGPU_GEM_VA,
                    (&raw mut args).cast(),
                    size_of::<GemVa>() as c_ulong,
                )
            },
            "guest VA op",
        )
    }

    /// Makes exactly these committed guest ranges visible to the GPU at their own addresses.
    /// Every other address in the guest window reads zero and discards writes.
    ///
    /// # Safety
    /// Each range must stay mapped read-write in this process until a later call drops it.
    pub unsafe fn sync_memory(&mut self, ranges: &[(u64, u64)]) -> Result<(), String> {
        // Commands not yet submitted run with the mapping current at their submission.
        let mut wanted = BTreeMap::new();
        for &(start, size) in ranges {
            let end = start + size;
            if start < GUEST_LO || end > GUEST_HI || start % PAGE != 0 || size % PAGE != 0 {
                continue;
            }
            let mut at = start;
            while at < end {
                let stop = end.min((at / CHUNK + 1) * CHUNK);
                wanted.insert(at, stop - at);
                at = stop;
            }
        }
        let stale: Vec<u64> = self
            .guest
            .iter()
            .filter(|&(va, &(size, _))| wanted.get(va) != Some(&size))
            .map(|(&va, _)| va)
            .collect();
        for va in stale {
            let (size, handle) = self.guest.remove(&va).unwrap();
            self.gem_va(0, VA_OP_REPLACE, VM_PRT, va, size)?;
            let mut close = GemClose { handle, pad: 0 };
            unsafe { drmIoctl(self.fd, DRM_IOCTL_GEM_CLOSE, (&raw mut close).cast()) };
        }
        let mut failed = 0u64;
        for (&va, &size) in &wanted {
            if self.guest.contains_key(&va) {
                continue;
            }
            let mut args = GemUserptr { addr: va, size, flags: USERPTR_REGISTER, handle: 0 };
            let r = unsafe {
                drmCommandWriteRead(
                    self.fd,
                    DRM_AMDGPU_GEM_USERPTR,
                    (&raw mut args).cast(),
                    size_of::<GemUserptr>() as c_ulong,
                )
            };
            if r != 0 {
                failed += size;
                if self.trace {
                    eprintln!("direct: userptr {va:#x}+{size:#x} failed: {r}");
                }
                continue;
            }
            if let Err(error) = self.gem_va(args.handle, VA_OP_REPLACE, VM_RWX, va, size) {
                let mut close = GemClose { handle: args.handle, pad: 0 };
                unsafe { drmIoctl(self.fd, DRM_IOCTL_GEM_CLOSE, (&raw mut close).cast()) };
                return Err(format!("{error} at {va:#x}+{size:#x}"));
            }
            self.guest.insert(va, (size, args.handle));
        }
        self.stats.guest_buffers = self.guest.len() as u64;
        self.stats.guest_bytes = self.guest.values().map(|&(size, _)| size).sum();
        if failed != 0 && self.trace {
            eprintln!("direct: {failed:#x} guest bytes could not be wrapped");
        }
        Ok(())
    }

    /// From now on every submission runs with all writable host mappings inside the guest window
    /// wrapped, as the host has them at that moment.
    pub fn follow_host_memory(&mut self) {
        self.follow_host = true;
    }

    /// `hold` keeps the host's mappings from changing until `release`, when it returns true.
    /// Both run around each submission, which the kernel refuses if a wrapped mapping changes
    /// while it pins guest memory.
    pub fn set_memory_guard(&mut self, hold: unsafe extern "C" fn() -> bool, release: unsafe extern "C" fn()) {
        self.guard = Some((hold, release));
    }

    /// Gives the GPU the memory file behind the guest's shared memory. Views of that file inside
    /// the guest window are then mapped from buffers made of the file itself, whatever access the
    /// host has to them; only other writable host mappings are still wrapped where they lie.
    pub fn set_backing(&mut self, memfd: c_int, size: u64) -> Result<(), String> {
        use std::os::unix::fs::MetadataExt;
        if size == 0 || size % PAGE != 0 {
            return Err(format!("a memory file of {size:#x} bytes cannot back guest memory"));
        }
        let inode = std::fs::metadata(format!("/proc/self/fd/{memfd}"))
            .map_err(|e| format!("guest memory file: {e}"))?
            .ino();
        let maker = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/udmabuf")
            .map_err(|e| format!("/dev/udmabuf: {e}"))?;
        let mut backing = Backing { memfd, size, inode, maker, chunks: BTreeMap::new(), mapped: BTreeMap::new() };
        // One buffer now shows whether the kernel accepts this file at all.
        let probe = Self::import_chunk(self.fd, &backing, 0)?;
        backing.chunks.insert(0, probe);
        self.backing = Some(backing);
        Ok(())
    }

    /// Makes one chunk of the memory file a buffer of this device.
    fn import_chunk(fd: c_int, backing: &Backing, index: u64) -> Result<u32, String> {
        let offset = index * BACKING_CHUNK;
        let mut create = UdmabufCreate {
            memfd: backing.memfd as u32,
            flags: 1, // close on exec
            offset,
            size: BACKING_CHUNK.min(backing.size - offset),
        };
        let buffer = unsafe { drmIoctl(backing.maker.as_raw_fd(), UDMABUF_CREATE, (&raw mut create).cast()) };
        if buffer < 0 {
            return Err(format!(
                "a buffer of the guest memory file at {offset:#x} was refused: {}",
                std::io::Error::last_os_error()
            ));
        }
        let buffer = unsafe { OwnedFd::from_raw_fd(buffer) };
        let mut handle = 0;
        check(
            unsafe { drmPrimeFDToHandle(fd, buffer.as_raw_fd(), &mut handle) },
            "guest memory file import",
        )?;
        Ok(handle)
    }

    /// Unmaps the views of the memory file that are gone or changed, and returns the wanted ones
    /// split at chunk boundaries.
    fn drop_stale_views(&mut self, views: &[(u64, u64, u64)]) -> Result<BTreeMap<u64, (u64, u64, u64)>, String> {
        let mut wanted = BTreeMap::new();
        let Some(backing) = self.backing.as_ref() else { return Ok(wanted) };
        for &(start, size, offset) in views {
            if offset % PAGE != 0 || offset + size > backing.size {
                continue;
            }
            let mut done = 0;
            while done < size {
                let at = offset + done;
                let chunk = at / BACKING_CHUNK;
                let within = at % BACKING_CHUNK;
                let bytes = (size - done).min(BACKING_CHUNK - within);
                wanted.insert(start + done, (bytes, chunk, within));
                done += bytes;
            }
        }
        let stale: Vec<(u64, u64)> = backing
            .mapped
            .iter()
            .filter(|&(va, view)| wanted.get(va) != Some(view))
            .map(|(&va, &(size, _, _))| (va, size))
            .collect();
        for (va, size) in stale {
            self.gem_va(0, VA_OP_REPLACE, VM_PRT, va, size)?;
            self.backing.as_mut().unwrap().mapped.remove(&va);
        }
        Ok(wanted)
    }

    fn map_views(&mut self, wanted: BTreeMap<u64, (u64, u64, u64)>) -> Result<(), String> {
        for (va, view) in wanted {
            let backing = self.backing.as_ref().unwrap();
            if backing.mapped.contains_key(&va) {
                continue;
            }
            let (size, chunk, within) = view;
            let handle = match backing.chunks.get(&chunk) {
                Some(&handle) => handle,
                None => {
                    let handle = Self::import_chunk(self.fd, backing, chunk)?;
                    self.backing.as_mut().unwrap().chunks.insert(chunk, handle);
                    handle
                }
            };
            self.gem_va_at(handle, VA_OP_REPLACE, VM_RWX, va, size, within)
                .map_err(|error| format!("{error} for the view at {va:#x}+{size:#x}"))?;
            self.backing.as_mut().unwrap().mapped.insert(va, view);
        }
        let backing = self.backing.as_ref().unwrap();
        self.stats.backing_buffers = backing.chunks.len() as u64;
        self.stats.backing_bytes = backing.mapped.values().map(|&(size, _, _)| size).sum();
        Ok(())
    }

    /// Makes the host's mappings inside the guest window the GPU's: views of the guest memory
    /// file through buffers of the file, every other writable mapping wrapped where it lies.
    ///
    /// # Safety
    /// Those mappings must stay guest memory that the GPU may read and write.
    pub unsafe fn sync_host_memory(&mut self) -> Result<(), String> {
        let maps = std::fs::read_to_string("/proc/self/maps").map_err(|e| format!("/proc/self/maps: {e}"))?;
        let inode = self.backing.as_ref().map(|backing| backing.inode);
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut views: Vec<(u64, u64, u64)> = Vec::new();
        for line in maps.lines() {
            let mut fields = line.split_ascii_whitespace();
            let (Some(span), Some(access), Some(offset), Some(_device), Some(node)) =
                (fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            let Some((lo, hi)) = span.split_once('-') else { continue };
            let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else { continue };
            if lo < GUEST_LO || hi > GUEST_HI {
                continue;
            }
            if inode.is_some()
                && node.parse::<u64>().ok() == inode
                && fields.next().is_some_and(|path| path.starts_with("/memfd:"))
            {
                let Ok(offset) = u64::from_str_radix(offset, 16) else { continue };
                match views.last_mut() {
                    Some((start, size, first)) if *start + *size == lo && *first + *size == offset => *size += hi - lo,
                    _ => views.push((lo, hi - lo, offset)),
                }
                continue;
            }
            if !access.starts_with("rw") {
                continue;
            }
            match ranges.last_mut() {
                Some((start, size)) if *start + *size == lo => *size += hi - lo,
                _ => ranges.push((lo, hi - lo)),
            }
        }
        // Pinning allocates whatever the host has not touched yet: refuse a window that could not
        // fit in memory rather than exhaust the machine.
        let bytes: u64 = ranges.iter().map(|&(_, size)| size).sum::<u64>()
            + self.backing.as_ref().map_or(0, |backing| backing.chunks.len() as u64 * BACKING_CHUNK);
        let limit = std::env::var("NEO_DIRECT_MAX_GUEST_GIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(20) << 30;
        if bytes > limit {
            return Err(format!("{} MiB of guest memory for the GPU exceeds the {} MiB limit", bytes >> 20, limit >> 20));
        }
        // A range that changed hands between the two kinds is unmapped by its old owner first.
        let wanted = self.drop_stale_views(&views)?;
        unsafe { self.sync_memory(&ranges)? };
        if self.backing.is_some() {
            self.map_views(wanted)?;
        }
        Ok(())
    }

    /// `epoch` returns a count that moves after every change to the host's mappings. With it the
    /// mappings are read again only when the count has moved.
    pub fn set_memory_epoch(&mut self, epoch: unsafe extern "C" fn() -> u64) {
        self.epoch = Some(epoch);
        self.synced_epoch = None;
    }

    /// Wraps host memory for the GPU. `validate` makes the kernel pin it once now, which fails
    /// where the memory is not there or cannot be written.
    fn userptr(&self, va: u64, size: u64, validate: bool) -> Option<u32> {
        let flags = USERPTR_REGISTER | if validate { USERPTR_VALIDATE } else { 0 };
        let mut args = GemUserptr { addr: va, size, flags, handle: 0 };
        let r = unsafe {
            drmCommandWriteRead(
                self.fd,
                DRM_AMDGPU_GEM_USERPTR,
                (&raw mut args).cast(),
                size_of::<GemUserptr>() as c_ulong,
            )
        };
        (r == 0).then_some(args.handle)
    }

    fn close(&self, handle: u32) {
        let mut close = GemClose { handle, pad: 0 };
        unsafe { drmIoctl(self.fd, DRM_IOCTL_GEM_CLOSE, (&raw mut close).cast()) };
    }

    /// Wraps as much of a range as the kernel can pin, halving it around what it cannot.
    fn wrap_valid(&mut self, va: u64, size: u64, dropped: &mut Vec<(u64, u64)>) {
        if let Some(handle) = self.userptr(va, size, true) {
            if self.gem_va(handle, VA_OP_REPLACE, VM_RWX, va, size).is_ok() {
                self.guest.insert(va, (size, handle));
                return;
            }
            self.close(handle);
        }
        if size <= 4 * PAGE {
            match dropped.last_mut() {
                Some((start, bytes)) if *start + *bytes == va => *bytes += size,
                _ => dropped.push((va, size)),
            }
            return;
        }
        let half = (size / 2).next_multiple_of(PAGE);
        self.wrap_valid(va, half, dropped);
        self.wrap_valid(va + half, size - half, dropped);
    }

    /// Finds the wrapped guest memory that the kernel can no longer pin and leaves it out, so the
    /// GPU reads zero there. Returns the number of buffers it had to wrap again.
    fn repair_guest(&mut self) -> u64 {
        let chunks: Vec<(u64, u64, u32)> = self.guest.iter().map(|(&va, &(size, handle))| (va, size, handle)).collect();
        let mut dropped = Vec::new();
        let mut rewrapped = 0u64;
        for (va, size, handle) in chunks {
            if let Some(probe) = self.userptr(va, size, true) {
                self.close(probe);
                continue;
            }
            rewrapped += 1;
            self.guest.remove(&va);
            let _ = self.gem_va(0, VA_OP_REPLACE, VM_PRT, va, size);
            self.close(handle);
            self.wrap_valid(va, size, &mut dropped);
        }
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        for &(va, size) in dropped.iter().take(16) {
            let host: Vec<&str> = maps
                .lines()
                .filter(|line| {
                    let mut ends = line.split(' ').next().unwrap_or("").split('-');
                    let lo = u64::from_str_radix(ends.next().unwrap_or(""), 16).unwrap_or(u64::MAX);
                    let hi = u64::from_str_radix(ends.next().unwrap_or(""), 16).unwrap_or(0);
                    lo < va + size && hi > va
                })
                .take(4)
                .collect();
            eprintln!("direct: guest memory {va:#x}+{size:#x} cannot be pinned and is left out; host mappings: {host:?}");
        }
        self.stats.guest_buffers = self.guest.len() as u64;
        self.stats.guest_bytes = self.guest.values().map(|&(size, _)| size).sum();
        rewrapped
    }

    fn place_code(&mut self, code: &[u32]) -> Result<u64, String> {
        let bytes = (code.len() as u64 * 4 + 256).next_multiple_of(256);
        if bytes > HEAP_BYTES {
            return Err("program exceeds the code heap".into());
        }
        if self.heap.last().is_none_or(|(bo, used)| used + bytes > bo.size) {
            let bo = self.alloc(HEAP_BYTES)?;
            self.heap.push((bo, 0));
        }
        let (bo, used) = self.heap.last_mut().unwrap();
        let va = bo.va + *used;
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), bo.cpu.add(*used as usize).cast::<u32>(), code.len());
        }
        *used += bytes;
        Ok(va)
    }

    fn program(&mut self, program: &Program<'_>) -> Result<(u64, u32), String> {
        self.program_for(program, rdna2::Quirks::default()).map(|(va, vgprs, _)| (va, vgprs))
    }

    /// The lowered program's address and VGPR count, and whether its shader-local memory was
    /// spread. A program is lowered once, for the quirks of its first use.
    fn program_for(&mut self, program: &Program<'_>, quirks: rdna2::Quirks) -> Result<(u64, u32, bool), String> {
        let key = (program.guest_va, program.hash);
        if !self.shaders.contains_key(&key) {
            let lowered = rdna2::lower_permissive_for(program.code, quirks).and_then(|lowered| {
                let va = self.place_code(&lowered.code)?;
                Ok(Lowered { va, vgprs: lowered.vgprs, local_memory_spread: lowered.local_memory_spread })
            });
            if let Err(error) = &lowered {
                eprintln!(
                    "direct: program {:016x} at {:#x} ({} dwords) does not lower: {error}",
                    program.hash,
                    program.guest_va,
                    program.code.len()
                );
            }
            self.stats.lowered += 1;
            self.shaders.insert(key, lowered);
        }
        match &self.shaders[&key] {
            Ok(lowered) => Ok((lowered.va, lowered.vgprs, lowered.local_memory_spread)),
            Err(error) => Err(format!("program {:016x}: {error}", program.hash)),
        }
    }

    fn set(&mut self, bank: usize, offset: u32, value: u32) {
        if bank == BANK_CONTEXT && (offset == CX_DB_RMI_L2_CACHE_CONTROL || offset == CX_CB_RMI_GL2_CACHE_CONTROL) {
            return;
        }
        self.shadow[bank].insert(offset, value);
        self.emit(bank, offset, value);
    }

    fn emit(&mut self, bank: usize, offset: u32, value: u32) {
        let value = host_value(bank, offset, value);
        if self.emitted[bank].insert(offset, value) == Some(value) {
            return;
        }
        let op = [IT_SET_CONTEXT_REG, IT_SET_SH_REG, IT_SET_UCONFIG_REG][bank];
        // Extend the previous packet when this register directly follows its last one.
        if let Some((start, run_bank, first)) = self.run {
            let count = self.stream.len() - start - 2;
            if run_bank == bank && first + count as u32 == offset && count < 0x1000 {
                self.stream.push(value);
                self.stream[start] = pkt3(op, count + 2, false);
                return;
            }
        }
        self.run = Some((self.stream.len(), bank, offset));
        self.stream.extend([pkt3(op, 2, false), offset, value]);
    }

    fn raw(&mut self, words: &[u32]) {
        self.run = None;
        self.stream.extend_from_slice(words);
    }

    fn set_sh_indexed(&mut self, offset: u32, index: u32, value: u32) {
        self.raw(&[pkt3(IT_SET_SH_REG_INDEX, 2, false), offset | index << 28, value]);
    }

    /// Has the GPU write its clock once everything emitted so far has left the pipeline.
    fn profile_stamp(&mut self, key: u64) {
        let Some(profile) = &mut self.profile else { return };
        if profile.keys.len() >= PROFILE_SLOTS || self.stream.is_empty() {
            return;
        }
        let at = profile.va + 8 * profile.keys.len() as u64;
        profile.keys.push(key);
        // RELEASE_MEM at the bottom of the pipe, writing the 64-bit GPU clock.
        self.raw(&[0xc006_4900, 0x0000_0528, 0x6300_0000, at as u32, (at >> 32) as u32, 0, 0, 0]);
    }

    /// A reading after the launch emitted last, if none followed it yet.
    fn profile_close(&mut self) {
        if let Some(key) = self.profile.as_mut().and_then(|profile| profile.pending.take()) {
            self.profile_stamp(key);
        }
    }

    /// Called where a launch is about to be emitted into the stream.
    fn profile_open(&mut self, label: impl FnOnce() -> String) {
        let key = self.pace_last;
        let Some(profile) = &mut self.profile else { return };
        profile.labels.entry(key).or_insert_with(label);
        if profile.keys.is_empty() {
            self.profile_stamp(PROFILE_START);
        }
        if let Some(profile) = &mut self.profile {
            profile.pending = Some(key);
        }
    }

    fn profile_collect(&mut self, wall_ns: u64) {
        let Some(profile) = &mut self.profile else { return };
        let mut last = 0u64;
        for (slot, &key) in profile.keys.iter().enumerate() {
            let now = unsafe { profile.cpu.add(slot).read_volatile() };
            if slot != 0 && last != 0 && now >= last {
                let total = profile.totals.entry(key).or_default();
                total.0 += now - last;
                total.1 += 1;
            }
            last = now;
        }
        profile.keys.clear();
        profile.pending = None;
        profile.submits += 1;
        profile.wall_ns += wall_ns;
        if profile.submits < profile.every {
            return;
        }
        let ticks: u64 = profile.totals.values().map(|total| total.0).sum();
        let mut rows: Vec<(u64, u64, u64)> = profile.totals.iter().map(|(&key, &(ticks, count))| (ticks, count, key)).collect();
        rows.sort_unstable_by(|a, b| b.cmp(a));
        eprintln!(
            "direct profile: {} submissions, {:.1} ms waited, {} clock ticks in {} readings",
            profile.submits,
            profile.wall_ns as f64 / 1e6,
            ticks,
            rows.iter().map(|row| row.1).sum::<u64>()
        );
        for &(row_ticks, count, key) in rows.iter().take(40) {
            eprintln!(
                "direct profile: {:5.1}% {:7} x {:9.0} ticks  {}",
                row_ticks as f64 * 100.0 / ticks.max(1) as f64,
                count,
                row_ticks as f64 / count.max(1) as f64,
                profile.labels.get(&key).map_or("?", String::as_str)
            );
        }
        profile.totals.clear();
        profile.submits = 0;
        profile.wall_ns = 0;
    }

    /// Accounts for a launch that is about to be emitted. A program not yet timed runs in a
    /// submission of its own: the caller flushes right after emitting it when this returns true.
    /// Otherwise the submission being built is cut first if the launch would take it past the
    /// target duration.
    fn pace_launch(&mut self, program: u64, units: f64) -> Result<bool, String> {
        self.profile_close();
        self.pace_last = program;
        let units = units.max(1.0);
        let Some(&rate) = self.pace.rates.get(&program) else {
            if self.work {
                self.flush()?;
            }
            self.pace.launches.push((program, units));
            return Ok(true);
        };
        let estimate = rate * units;
        if self.work && self.pace.estimate_ns + estimate > self.pace.target_ns {
            self.flush()?;
        }
        self.pace.estimate_ns += estimate;
        self.pace.launches.push((program, units));
        Ok(false)
    }

    /// Learns from a submission that took `elapsed_ns`.
    fn pace_learn(&mut self, elapsed_ns: f64) {
        // A submission's duration is only known to about this much, so a rate measured over few
        // units says little about many: it is taken as the upper bound the measurement allows.
        const NOISE_NS: f64 = 300e3;
        let launches = std::mem::take(&mut self.pace.launches);
        let estimate = std::mem::take(&mut self.pace.estimate_ns);
        let Some(&(first, _)) = launches.first() else { return };
        let net = elapsed_ns;
        if launches.iter().all(|&(program, _)| program == first) {
            let units: f64 = launches.iter().map(|&(_, units)| units).sum();
            let measured = (elapsed_ns + NOISE_NS) / units;
            let rate = self.pace.rates.entry(first).or_insert(measured);
            // Slower than expected counts at once, faster only gradually.
            *rate = if measured > *rate { measured } else { *rate * 0.9 + measured * 0.1 };
        } else if estimate > 0.0 && (net > estimate * 1.5 || net < estimate * 0.5) {
            // Slower than expected counts at once, faster only gradually.
            let scale = if net > estimate { (net / estimate).min(8.0) } else { 0.9 };
            let mut seen = std::collections::HashSet::new();
            for (program, _) in launches {
                if seen.insert(program) {
                    if let Some(rate) = self.pace.rates.get_mut(&program) {
                        *rate *= scale;
                    }
                }
            }
        }
    }

    fn room(&mut self, dwords: usize) -> Result<(), String> {
        // The kernel gives one submission a few seconds before it resets the GPU, so a long
        // stretch of launches goes out in several.
        let launched = self.stats.draws + self.stats.dispatches - self.launched_at_flush;
        if self.stream.len() + dwords + 160 > IB_DWORDS || launched >= self.launch_limit {
            self.flush()?;
        }
        if self.stream.is_empty() {
            self.begin();
        }
        Ok(())
    }

    /// Starts an indirect buffer from the context's clear state and the allocation limits that
    /// belong to this GPU, not to the guest.
    fn begin(&mut self) {
        // The submission before this one ended with everything written out.
        self.unsynced = false;
        self.emitted = Default::default();
        self.raw(&[0xc001_2800, 0x8000_0000, 0x8000_0000]); // CONTEXT_CONTROL
        self.raw(&[0xc000_1200, 0]); // CLEAR_STATE
        // CU enable masks and wave limits for each stage, in the form the kernel masks.
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), 0x007, 0x003f_0003]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), 0x001, 0]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), 0x041, 0x0000_ffff]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), 0x101, 0x0000_ffff]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), 0x107, 0xffff_003f]);
        self.set_sh_indexed(0x046, 3, 0x003f_ffff);
        self.set_sh_indexed(0x087, 3, 0x003f_ffff);
        self.set_sh_indexed(0x081, 3, 0x0000_ffff);
        self.raw(&[pkt3(IT_SET_SH_REG, 3, false), SH_COMPUTE_STATIC_THREAD_MGMT_SE0, u32::MAX, 0]);
        self.raw(&[pkt3(IT_SET_SH_REG, 3, false), SH_COMPUTE_STATIC_THREAD_MGMT_SE2, 0, 0]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), SH_COMPUTE_RESOURCE_LIMITS, 0]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), SH_COMPUTE_TMPRING_SIZE, 0]);
        self.raw(&[pkt3(IT_SET_SH_REG, 2, false), SH_COMPUTE_PGM_RSRC3, 0]);
        // What a desktop driver programs once per context (taken from a RADV trace on this GPU).
        // The guest's own values, replayed next, replace all but the cache policies.
        for &(bank, offset, value) in HOST_DEFAULTS {
            self.emit(bank, offset, value);
        }
        for bank in 0..3 {
            let values: Vec<(u32, u32)> = self.shadow[bank].iter().map(|(&offset, &value)| (offset, value)).collect();
            for (offset, value) in values {
                self.emit(bank, offset, value);
            }
        }
        let packets: Vec<Vec<u32>> = self.sticky.values().cloned().collect();
        for packet in packets {
            self.raw(&packet);
        }
        self.emit_shading_rate();
        self.sync();
    }

    /// The depth stage overrides every draw's shading rate (DB_VRS_OVERRIDE_CNTL), as a desktop
    /// driver does for its own 2x2 option.
    fn emit_shading_rate(&mut self) {
        let rate = shading_rate();
        if rate != 0 {
            self.raw(&[pkt3(IT_SET_CONTEXT_REG, 2, false), 0x019, 1 | (rate & 1) << 4 | (rate >> 4 & 1) << 6]);
        }
    }

    /// One guest register write, passed through.
    pub fn set_reg(&mut self, bank: usize, offset: u32, value: u32) -> Result<(), String> {
        if bank > BANK_UCONFIG {
            return Err(format!("register bank {bank} does not exist"));
        }
        self.room(8)?;
        self.set(bank, offset, value);
        Ok(())
    }

    /// A packet whose effect is state that later launches use. The latest one per key is kept.
    pub fn sticky(&mut self, key: u32, words: &[u32]) -> Result<(), String> {
        self.room(words.len() + 8)?;
        self.sticky.insert(key, words.to_vec());
        self.raw(words);
        Ok(())
    }

    /// A guest packet passed through as it is. `work` marks one that launches GPU work.
    pub fn packet(&mut self, words: &[u32], work: bool) -> Result<(), String> {
        let alone = if work {
            let program = self.bound.values().fold(0x6472_6177u64, |key, &hash| {
                key.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(hash)
            });
            self.pace_launch(program, 1.0)?
        } else {
            false
        };
        self.room(words.len() + 24)?;
        if work && self.profile.is_some() {
            let bound: Vec<String> = self.bound.values().map(|hash| format!("{hash:016x}")).collect();
            self.profile_open(|| format!("draw {}", bound.join(" ")));
        }
        self.raw(words);
        if work {
            self.work = true;
            self.unsynced = true;
            self.stats.draws += 1;
        }
        if alone {
            self.flush()?;
        }
        Ok(())
    }

    /// Points a stage at the re-encoded form of a guest program. `rsrc1` is the guest's value.
    pub fn bind(&mut self, program: &Program<'_>, rsrc1: u32) -> Result<(), String> {
        let (va, vgprs) = self.program(program)?;
        self.bound.insert(program.pgm_lo, program.hash);
        self.room(24)?;
        self.set(BANK_SH, program.pgm_lo, (va >> 8) as u32);
        self.set(BANK_SH, program.pgm_lo + 1, (va >> 40) as u32);
        self.set(BANK_SH, rsrc1_of(program.pgm_lo), with_vgprs(rsrc1, vgprs, program.wave32));
        Ok(())
    }

    /// The guest reset its queue: registers return to the cleared state.
    pub fn reset_state(&mut self) {
        self.shadow = Default::default();
        self.sticky.clear();
        if !self.stream.is_empty() {
            self.sync();
            self.begin();
        }
    }

    /// The guest cleared its context registers, or put back a set it had saved: they return to
    /// the cleared state and then take `values`, as (offset, value). The other banks keep theirs.
    pub fn reset_context(&mut self, values: &[(u32, u32)]) -> Result<(), String> {
        self.shadow[BANK_CONTEXT].clear();
        if self.stream.is_empty() {
            // The next submission starts from the cleared state and replays these.
            for &(offset, value) in values {
                if offset != CX_DB_RMI_L2_CACHE_CONTROL && offset != CX_CB_RMI_GL2_CACHE_CONTROL {
                    self.shadow[BANK_CONTEXT].insert(offset, value);
                }
            }
            return Ok(());
        }
        let sticky: usize = self.sticky.values().map(Vec::len).sum();
        self.room((values.len() + HOST_DEFAULTS.len()) * 3 + sticky + 8)?;
        self.emitted[BANK_CONTEXT].clear();
        self.raw(&[0xc000_1200, 0]); // CLEAR_STATE
        for &(bank, offset, value) in HOST_DEFAULTS {
            if bank == BANK_CONTEXT {
                self.emit(bank, offset, value);
            }
        }
        self.emit_shading_rate();
        for &(offset, value) in values {
            self.set(BANK_CONTEXT, offset, value);
        }
        let packets: Vec<Vec<u32>> = self.sticky.values().cloned().collect();
        for packet in packets {
            self.raw(&packet);
        }
        Ok(())
    }

    /// Orders everything emitted so far before what follows: outstanding shaders finish, color
    /// and depth pixels and their metadata are written out to memory, and every cache level is
    /// invalidated. The command processor waits for that before it goes on, as a reader of a
    /// surface that was just drawn must.
    pub fn sync(&mut self) {
        if self.stream.is_empty() || !self.unsynced {
            return;
        }
        self.profile_close();
        self.sync_seq = self.sync_seq.wrapping_add(1).max(1);
        let at = self.marker.va + 8;
        let (lo, hi) = (at as u32, (at >> 32) as u32);
        self.raw(&[
            0xc000_4600,
            0x407, // CS_PARTIAL_FLUSH
            0xc000_4600,
            0x410, // PS_PARTIAL_FLUSH
            0xc000_4600,
            0x2e, // FLUSH_AND_INV_CB_META
            0xc000_4600,
            0x2c, // FLUSH_AND_INV_DB_META
            0xc006_4900, // RELEASE_MEM: flush and invalidate CB and DB data, GL2 writeback
            0x0070_3514,
            0x2300_0000,
            lo,
            hi,
            self.sync_seq,
            0,
            0,
            0xc005_3c00, // WAIT_REG_MEM until that flush has written its sequence number
            0x13,
            lo,
            hi,
            self.sync_seq,
            u32::MAX,
            4,
            0xc006_5800, // ACQUIRE_MEM over the whole address space
            0,
            0xffff_ffff,
            0x01ff_ffff,
            0,
            0,
            10,
            0x0000_c3b1,
            0xc000_4200, // PFP_SYNC_ME
            0,
        ]);
        self.unsynced = false;
        self.profile_stamp(PROFILE_SYNC);
    }

    /// Passes through a guest packet that makes the pipeline write memory, such as a dump of the
    /// depth sample counters: the next ordering point waits for it like for a draw.
    pub fn event(&mut self, words: &[u32]) -> Result<(), String> {
        self.room(words.len() + 8)?;
        self.raw(words);
        self.work = true;
        self.unsynced = true;
        Ok(())
    }

    /// A point the guest's stream orders its work at.
    pub fn barrier(&mut self) -> Result<(), String> {
        self.room(48)?;
        self.sync();
        Ok(())
    }

    fn bind_programs(&mut self, programs: &[Program<'_>]) -> Result<Vec<(u32, u32, u32, bool)>, String> {
        programs
            .iter()
            .map(|program| {
                let (va, vgprs) = self.program(program)?;
                Ok((program.pgm_lo, (va >> 8) as u32, vgprs | ((va >> 40) as u32) << 16, program.wave32))
            })
            .collect()
    }

    pub fn draw(&mut self, draw: &Draw<'_>) -> Result<(), String> {
        let bound = self.bind_programs(draw.programs)?;
        self.room(2 * (draw.context.len() + draw.shader.len() + draw.uconfig.len()) + 64)?;
        for reg in draw.context {
            self.set(BANK_CONTEXT, reg.offset, reg.value);
        }
        for reg in draw.shader {
            if !sh_allowed(reg.offset) {
                continue;
            }
            let mut value = reg.value;
            for &(pgm_lo, lo, packed, wave32) in &bound {
                if reg.offset == pgm_lo {
                    value = lo;
                } else if reg.offset == pgm_lo + 1 {
                    value = packed >> 16;
                } else if reg.offset == rsrc1_of(pgm_lo) {
                    value = with_vgprs(value, packed & 0xffff, wave32);
                }
            }
            self.set(BANK_SH, reg.offset, value);
        }
        for &(pgm_lo, lo, packed, _) in &bound {
            self.set(BANK_SH, pgm_lo, lo);
            self.set(BANK_SH, pgm_lo + 1, packed >> 16);
        }
        for reg in draw.uconfig {
            if uconfig_allowed(reg.offset) {
                self.set(BANK_UCONFIG, reg.offset, reg.value);
            }
        }
        self.raw(&[
            pkt3(IT_SET_UCONFIG_REG_INDEX, 2, false),
            UC_VGT_PRIMITIVE_TYPE | 1 << 28,
            draw.primitive_type,
        ]);
        let indexed = matches!(draw.launch, Launch::Indexed { .. } | Launch::IndexedIndirect { .. });
        if indexed {
            self.raw(&[
                pkt3(IT_SET_UCONFIG_REG_INDEX, 2, false),
                UC_VGT_INDEX_TYPE | 2 << 28,
                draw.index_type,
            ]);
        }
        self.raw(&[pkt3(IT_NUM_INSTANCES, 1, false), draw.instances.max(1)]);
        match draw.launch {
            Launch::Auto { vertices } => {
                self.raw(&[pkt3(IT_DRAW_INDEX_AUTO, 2, false), vertices, draw.initiator]);
            }
            Launch::Indexed { index_va, max_indices, count } => {
                self.raw(&[
                    pkt3(IT_DRAW_INDEX_2, 5, false),
                    max_indices,
                    index_va as u32,
                    (index_va >> 32) as u32,
                    count,
                    draw.initiator,
                ]);
            }
            Launch::Indirect { base, body } => {
                self.raw(&[pkt3(IT_SET_BASE, 3, false), 1, base as u32, (base >> 32) as u32]);
                self.raw(&[pkt3(IT_DRAW_INDIRECT, 4, false), body[0], body[1], body[2], body[3]]);
            }
            Launch::IndexedIndirect { base, body, index_va, max_indices } => {
                self.raw(&[pkt3(IT_INDEX_BASE, 2, false), index_va as u32, (index_va >> 32) as u32]);
                self.raw(&[pkt3(IT_INDEX_BUFFER_SIZE, 1, false), max_indices]);
                self.raw(&[pkt3(IT_SET_BASE, 3, false), 1, base as u32, (base >> 32) as u32]);
                self.raw(&[pkt3(IT_DRAW_INDEX_INDIRECT, 4, false), body[0], body[1], body[2], body[3]]);
            }
        }
        self.work = true;
        self.unsynced = true;
        self.stats.draws += 1;
        Ok(())
    }

    pub fn dispatch(&mut self, dispatch: &Dispatch<'_>) -> Result<(), String> {
        // Shader-local memory is counted in units of 512 bytes, and a workgroup can have 32 KiB.
        const LOCAL_UNITS: u32 = 64;
        let local_units = dispatch.rsrc2 >> 15 & 0x1ff;
        let quirks = rdna2::Quirks { spread_local_memory: self.spread_local_memory && local_units * 2 <= LOCAL_UNITS };
        if self.spread_local_memory && !quirks.spread_local_memory && self.unspread.insert(dispatch.program.hash) {
            eprintln!(
                "direct: program {:016x} uses {} bytes of shader-local memory, too much to keep off the unreliable words",
                dispatch.program.hash,
                local_units * 512
            );
        }
        let (va, vgprs, spread) = self.program_for(&dispatch.program, quirks)?;
        let rsrc2 = if spread { dispatch.rsrc2 & !(0x1ff << 15) | (local_units * 2) << 15 } else { dispatch.rsrc2 };
        let alone = match dispatch.launch {
            ComputeLaunch::Direct { counts, initiator } => {
                let mut threads = counts.iter().map(|&count| f64::from(count)).product::<f64>();
                // Counts are in threads when the initiator says so, in groups otherwise.
                if initiator & (1 << 5) == 0 {
                    threads *= dispatch.threads.iter().map(|&count| f64::from(count)).product::<f64>();
                }
                self.pace_launch(dispatch.program.hash, threads)?
            }
            // The counts are the GPU's to read: each such launch is one unit of its own kind.
            ComputeLaunch::Indirect { .. } => self.pace_launch(dispatch.program.hash ^ 0x696e_6469_7265_6374, 1.0)?,
        };
        self.room(96)?;
        if self.profile.is_some() {
            let hash = dispatch.program.hash;
            let indirect = matches!(dispatch.launch, ComputeLaunch::Indirect { .. });
            self.profile_open(|| format!("dispatch {hash:016x}{}", if indirect { " indirect" } else { "" }));
        }
        for axis in 0..3 {
            self.set(BANK_SH, SH_COMPUTE_START_X + axis as u32, dispatch.start[axis]);
        }
        for axis in 0..3 {
            self.set(BANK_SH, SH_COMPUTE_NUM_THREAD_X + axis as u32, dispatch.threads[axis]);
        }
        self.set(BANK_SH, SH_COMPUTE_PGM_LO, (va >> 8) as u32);
        self.set(BANK_SH, SH_COMPUTE_PGM_LO + 1, (va >> 40) as u32);
        self.set(
            BANK_SH,
            SH_COMPUTE_PGM_RSRC1,
            with_vgprs(dispatch.rsrc1, vgprs, dispatch.program.wave32),
        );
        self.set(BANK_SH, SH_COMPUTE_PGM_RSRC1 + 1, rsrc2);
        // A program with shader-local memory (LDS_SIZE) runs on the compute units trusted with it.
        let local = local_units != 0;
        self.set(BANK_SH, SH_COMPUTE_STATIC_THREAD_MGMT_SE0, if local { self.lds_cus } else { u32::MAX });
        for reg in dispatch.user {
            if reg.offset < 16 {
                self.set(BANK_SH, SH_COMPUTE_USER_DATA_0 + reg.offset, reg.value);
            }
        }
        match dispatch.launch {
            ComputeLaunch::Direct { counts, initiator } => {
                self.raw(&[pkt3(IT_DISPATCH_DIRECT, 4, true), counts[0], counts[1], counts[2], initiator]);
            }
            ComputeLaunch::Indirect { args_va, initiator } => {
                self.raw(&[pkt3(IT_SET_BASE, 3, true), 1, args_va as u32, (args_va >> 32) as u32]);
                self.raw(&[pkt3(IT_DISPATCH_INDIRECT, 2, true), 0, initiator]);
            }
        }
        self.work = true;
        self.unsynced = true;
        self.stats.dispatches += 1;
        if alone {
            self.flush()?;
        }
        Ok(())
    }

    /// Writes words to GPU memory in command order. The caller orders it after earlier work
    /// with `sync` when that work must be complete first.
    pub fn write_words(&mut self, va: u64, words: &[u32]) -> Result<(), String> {
        // The write goes to memory past the GPU's caches: what earlier launches still hold in
        // them is written out and dropped first, or it would hide or overwrite these words.
        self.room(48)?;
        self.sync();
        for (index, chunk) in words.chunks(0x1000).enumerate() {
            self.room(chunk.len() + 8)?;
            let at = va + (index * 0x1000 * 4) as u64;
            // WRITE_DATA to memory with write confirmation, on the ME.
            self.raw(&[pkt3(IT_WRITE_DATA, 3 + chunk.len(), false), (5 << 8) | (1 << 20) | (1 << 30), at as u32, (at >> 32) as u32]);
            self.raw(chunk);
        }
        self.work = true;
        Ok(())
    }

    /// Copies GPU memory in command order, after all earlier work and before all later work.
    pub fn copy(&mut self, source: u64, target: u64, bytes: u64) -> Result<(), String> {
        const STEP: u64 = 1 << 20;
        let mut done = 0;
        while done < bytes {
            let count = (bytes - done).min(STEP);
            self.room(64)?;
            if done == 0 {
                self.sync();
            }
            let (from, to) = (source + done, target + done);
            // DMA_DATA, address to address, synchronized with the command stream.
            self.raw(&[
                pkt3(IT_DMA_DATA, 6, false),
                1 << 31,
                from as u32,
                (from >> 32) as u32,
                to as u32,
                (to >> 32) as u32,
                count as u32,
            ]);
            done += count;
        }
        self.work = true;
        Ok(())
    }

    /// Runs everything emitted so far and returns once its effects are in guest memory.
    pub fn flush(&mut self) -> Result<(), String> {
        if !self.work {
            self.stream.clear();
            self.run = None;
            return Ok(());
        }
        self.sync();
        self.profile_close();
        let (lo, hi) = (self.marker.va as u32, (self.marker.va >> 32) as u32);
        self.raw(&[
            0xc006_4900, // RELEASE_MEM: bottom of pipe, GL2 writeback, 32-bit marker
            0x0070_3514,
            0x2300_0000,
            lo,
            hi,
            FENCE_MARKER,
            0,
            0,
            0xc005_3c00, // WAIT_REG_MEM on the marker
            0x13,
            lo,
            hi,
            FENCE_MARKER,
            u32::MAX,
            4,
            0xc000_4200, // PFP_SYNC_ME
            0,
        ]);
        if let Err(error) = well_formed(&self.stream) {
            self.stream.clear();
            self.run = None;
            self.work = false;
            return Err(error);
        }
        while self.stream.len() % 8 != 0 {
            self.stream.push(0xffff_1000);
        }
        let _ = IT_NOP;
        let dwords = self.stream.len();
        unsafe {
            std::ptr::copy_nonoverlapping(self.stream.as_ptr(), self.ib.cpu.cast::<u32>(), dwords);
            self.marker.cpu.cast::<u32>().write_volatile(0);
        }
        self.stream.clear();
        self.run = None;
        self.work = false;
        self.launched_at_flush = self.stats.draws + self.stats.dispatches;

        let ib = CsChunkIb {
            _pad: 0,
            flags: 0,
            va_start: self.ib.va,
            ib_bytes: (dwords * 4) as u32,
            ip_type: IP_GFX,
            ip_instance: 0,
            ring: 0,
        };
        let mut seq = 0;
        let mut started = Instant::now();
        let mut r = 0;
        let mut buffers = 0;
        let mut repaired = false;
        for attempt in 0..8 {
            // The owner of the mappings may itself be waiting for this submission, so the hold is
            // only tried for a while; without it a changed mapping costs another attempt.
            let mut held = false;
            if let Some((hold, _)) = self.guard {
                let deadline = Instant::now() + Duration::from_millis(20);
                loop {
                    held = unsafe { hold() };
                    if held || Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
            let guard = self.guard;
            let release = move |held: bool| {
                if let (true, Some((_, release))) = (held, guard) {
                    unsafe { release() };
                }
            };
            if self.follow_host && !repaired {
                // The count is read first: a change during the reading is then seen next time.
                let now = self.epoch.map(|epoch| unsafe { epoch() });
                if now.is_none() || now != self.synced_epoch || attempt != 0 {
                    if let Err(error) = unsafe { self.sync_host_memory() } {
                        release(held);
                        return Err(error);
                    }
                    self.synced_epoch = now;
                }
            }
            let mut entries = vec![
                BoListEntry { bo_handle: self.ib.kms, bo_priority: 0 },
                BoListEntry { bo_handle: self.marker.kms, bo_priority: 0 },
            ];
            entries.extend(self.own.iter().map(|bo| BoListEntry { bo_handle: bo.kms, bo_priority: 0 }));
            entries.extend(self.heap.iter().map(|(bo, _)| BoListEntry { bo_handle: bo.kms, bo_priority: 0 }));
            entries.extend(self.guest.values().map(|&(_, handle)| BoListEntry { bo_handle: handle, bo_priority: 0 }));
            if let Some(backing) = &self.backing {
                entries.extend(backing.chunks.values().map(|&handle| BoListEntry { bo_handle: handle, bo_priority: 0 }));
            }
            buffers = entries.len();
            let mut list = 0;
            if let Err(error) = check(
                unsafe { amdgpu_bo_list_create_raw(self.dev, entries.len() as u32, entries.as_ptr(), &mut list) },
                "bo list",
            ) {
                release(held);
                return Err(error);
            }
            let mut chunk = CsChunk { chunk_id: CHUNK_ID_IB, length_dw: 8, chunk_data: &raw const ib as u64 };
            started = Instant::now();
            r = unsafe { amdgpu_cs_submit_raw2(self.dev, self.ctx, list, 1, &mut chunk, &mut seq) };
            unsafe { amdgpu_bo_list_destroy_raw(self.dev, list) };
            release(held);
            // The kernel pins all wrapped guest memory at each submission and refuses the whole
            // submission when part of it went away or lost write access since it was wrapped.
            if r != -14 {
                break;
            }
            // While the host's mappings are followed, they may simply have changed under the
            // submission: the next attempt reads them again.
            if !self.follow_host || attempt >= 5 {
                if repaired {
                    break;
                }
                self.repair_guest();
                repaired = true;
            }
        }
        check(r, "cs submit")?;
        let submitted = started.elapsed();
        let mut fence = CsFence { context: self.ctx, ip_type: IP_GFX, ip_instance: 0, ring: 0, fence: seq };
        let mut expired = 0;
        let timeout = Duration::from_secs(120).as_nanos() as u64;
        if let Err(error) = check(
            unsafe { amdgpu_cs_query_fence_status(&mut fence, timeout, 0, &mut expired) },
            "fence wait",
        ) {
            // The kernel gave up on the submission: say what it held.
            let mut programs: Vec<(u64, f64, usize)> = Vec::new();
            for &(program, units) in &self.pace.launches {
                match programs.iter_mut().find(|entry| entry.0 == program) {
                    Some(entry) => {
                        entry.1 += units;
                        entry.2 += 1;
                    }
                    None => programs.push((program, units, 1)),
                }
            }
            let held: Vec<String> = programs
                .iter()
                .take(6)
                .map(|&(program, units, count)| {
                    format!(
                        "{count} of {program:016x} ({units} units at {:.0} ns)",
                        self.pace.rates.get(&program).copied().unwrap_or(f64::NAN)
                    )
                })
                .collect();
            return Err(format!(
                "{error} after {:.1} s; the submission held {} launches expected to take {:.0} ms: {}",
                started.elapsed().as_secs_f64(),
                self.pace.launches.len(),
                self.pace.estimate_ns / 1e6,
                held.join(", ")
            ));
        }
        let elapsed = started.elapsed();
        self.stats.submits += 1;
        self.stats.gpu_ns += elapsed.as_nanos() as u64;
        self.pace_learn(elapsed.as_nanos() as f64);
        self.profile_collect(elapsed.as_nanos() as u64);
        let mut reset = 0u64;
        unsafe { amdgpu_cs_query_reset_state2(self.ctx, &mut reset) };
        let marker = unsafe { self.marker.cpu.cast::<u32>().read_volatile() };
        if self.trace {
            eprintln!(
                "direct: submit {} dwords, {} buffers: ioctl {:.1} ms, done {:.1} ms, marker {marker:#x}, reset {reset:#x}",
                dwords,
                buffers,
                submitted.as_secs_f64() * 1e3,
                elapsed.as_secs_f64() * 1e3
            );
        }
        if expired == 0 {
            return Err(format!("native submission of {dwords} dwords timed out"));
        }
        if reset != 0 || marker != FENCE_MARKER {
            return Err(format!(
                "native submission of {dwords} dwords did not complete (marker {marker:#x}, reset flags {reset:#x})"
            ));
        }
        Ok(())
    }

    /// Runs everything pending, then copies a surface of 32-bit elements out in row order.
    /// `sw_mode` is the tile mode number its producer used; the layout is this GPU's own.
    pub fn read_surface(
        &mut self,
        base_va: u64,
        width: u32,
        height: u32,
        sw_mode: u32,
        meta: Option<(u64, u32)>,
        out: &mut [u32],
    ) -> Result<(), String> {
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err(format!("surface of {width}x{height} cannot be read"));
        }
        if out.len() < width as usize * height as usize {
            return Err("surface output is too small".into());
        }
        let groups = width.div_ceil(64);
        let pitch = groups * 64;
        let bytes = pitch as u64 * height as u64 * 4;
        if self.reader.is_none_or(|(_, _, output)| self.own[output].size < bytes) {
            let mut code = vec![0u32; READ_SURFACE.len() / 4];
            for (word, bytes) in code.iter_mut().zip(READ_SURFACE.chunks_exact(4)) {
                *word = u32::from_le_bytes(bytes.try_into().unwrap());
            }
            let va = match self.reader {
                Some((va, _, _)) => va,
                None => self.place_code(&code)?,
            };
            let params = self.alloc(PAGE)?;
            let output = self.alloc(bytes)?;
            self.own.push(params);
            self.own.push(output);
            self.reader = Some((va, self.own.len() - 2, self.own.len() - 1));
        }
        let (code_va, params, output) = self.reader.unwrap();
        let address = base_va >> 8;
        // Wider elements are read a channel at a time: bits 8.. of the mode name the image format
        // to read through and bits 20.. the channel that lands in the output word.
        let format = match (sw_mode >> 8) & 0x1ff {
            0 => 20,
            other => other,
        };
        let channel = match (sw_mode >> 20) & 7 {
            0 => 4,
            other => other,
        };
        let table = [
            address as u32,
            ((address >> 32) as u32 & 0xff) | (format << 20) | (((width - 1) & 3) << 30),
            ((width - 1) >> 2) | ((height - 1) << 14),
            0x200 | channel | ((sw_mode & 0x1f) << 20) | (9 << 28),
            0,
            7 << 20,
            // Compressed color is read through its metadata, as the producer wrote it.
            meta.map_or(0, |(va, bits)| (bits & 0x00ff_8000) | ((va >> 8) as u32 & 0xff) << 24),
            meta.map_or(0, |(va, _)| (va >> 16) as u32),
            self.own[output].va as u32,
            (self.own[output].va >> 32) as u32,
            pitch,
            0,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(table.as_ptr(), self.own[params].cpu.cast::<u32>(), table.len());
        }
        // The copy is work like any other; its cost is learned per element.
        let _ = self.pace_launch(0x7265_6164_6261_636b, f64::from(width) * f64::from(height))?;
        self.room(96)?;
        self.sync();
        for axis in 0..3 {
            self.set(BANK_SH, SH_COMPUTE_START_X + axis, 0);
        }
        self.set(BANK_SH, SH_COMPUTE_NUM_THREAD_X, 64);
        self.set(BANK_SH, SH_COMPUTE_NUM_THREAD_X + 1, 1);
        self.set(BANK_SH, SH_COMPUTE_NUM_THREAD_X + 2, 1);
        self.set(BANK_SH, SH_COMPUTE_PGM_LO, (code_va >> 8) as u32);
        self.set(BANK_SH, SH_COMPUTE_PGM_LO + 1, (code_va >> 40) as u32);
        // 16 VGPRs with the default float mode; two user SGPRs and workgroup id X, Y.
        self.set(BANK_SH, SH_COMPUTE_PGM_RSRC1, 3 | (0xc0 << 12) | (1 << 21) | (1 << 23) | (1 << 30));
        self.set(BANK_SH, SH_COMPUTE_PGM_RSRC1 + 1, (2 << 1) | (1 << 7) | (1 << 8));
        self.set(BANK_SH, SH_COMPUTE_USER_DATA_0, self.own[params].va as u32);
        self.set(BANK_SH, SH_COMPUTE_USER_DATA_0 + 1, (self.own[params].va >> 32) as u32);
        self.raw(&[pkt3(IT_DISPATCH_DIRECT, 4, true), groups, height, 1, 1]);
        self.work = true;
        self.unsynced = true;
        self.flush()?;
        let rows = unsafe {
            std::slice::from_raw_parts(self.own[output].cpu.cast::<u32>(), pitch as usize * height as usize)
        };
        for (row, target) in rows.chunks_exact(pitch as usize).zip(out.chunks_exact_mut(width as usize)) {
            target.copy_from_slice(&row[..width as usize]);
        }
        Ok(())
    }

    /// The last indirect buffer as submitted, for diagnostics.
    pub fn last_ib(&self, dwords: usize) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.ib.cpu.cast::<u32>(), dwords.min(IB_DWORDS)) }
    }
}

fn with_vgprs(rsrc1: u32, vgprs: u32, wave32: bool) -> u32 {
    let granule = if wave32 { 8 } else { 4 };
    let need = vgprs.max(1).div_ceil(granule) - 1;
    (rsrc1 & !0x3f) | (rsrc1 & 0x3f).max(need.min(0x3f))
}

impl Drop for Direct {
    fn drop(&mut self) {
        // Closing the DRM file releases every buffer, mapping and context of this device.
        unsafe { amdgpu_device_deinitialize(self.dev) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest_compute::FILL_SHADER;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn memfd_create(name: *const std::ffi::c_char, flags: u32) -> c_int;
        fn ftruncate(fd: c_int, length: i64) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, arg: c_int) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    }

    /// Needs the idle iGPU: `cargo test --lib direct::tests::backing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn backing_file_views_run_at_guest_addresses() {
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        direct.trace = true;
        const FILE: u64 = 192 << 20;
        const BASE: u64 = 0x30_0000_0000;
        const VIEW: u64 = 8 << 20;
        // The view starts 2 MiB below the file's second chunk and so spans two buffers.
        const OFFSET: u64 = (64 << 20) - (2 << 20);
        let memfd = unsafe { memfd_create(c"DirectBackingTest".as_ptr(), 2) }; // allow sealing
        assert!(memfd >= 0);
        assert_eq!(unsafe { ftruncate(memfd, FILE as i64) }, 0);
        assert_eq!(unsafe { fcntl(memfd, 1033, 2) }, 0, "F_ADD_SEALS F_SEAL_SHRINK");
        // A whole-file alias the test reads results through, as the emulator has one.
        let alias = unsafe { mmap(null_mut(), FILE as usize, 3, 0x1, memfd, 0) };
        assert_ne!(alias as isize, -1);
        let view = unsafe { mmap(BASE as *mut c_void, VIEW as usize, 3, 0x1 | 0x100000, memfd, OFFSET as i64) };
        assert_eq!(view as u64, BASE, "fixed guest view");
        let words = unsafe { std::slice::from_raw_parts_mut((alias as u64 + OFFSET) as *mut u32, (VIEW / 4) as usize) };
        // Program in the first chunk, output in the second.
        words[0x400..0x400 + FILL_SHADER.len()].copy_from_slice(FILL_SHADER);
        let output = BASE + (3 << 20);
        direct.set_backing(memfd, FILE).unwrap();
        direct.follow_host_memory();
        // The GPU keeps its view when the host loses access to its own.
        assert_eq!(unsafe { mprotect(BASE as *mut c_void, VIEW as usize, 0) }, 0);
        let user = [
            Reg { offset: 0, value: output as u32 },
            Reg { offset: 1, value: (output >> 32) as u32 },
        ];
        direct
            .dispatch(&Dispatch {
                program: Program {
                    pgm_lo: SH_COMPUTE_PGM_LO,
                    guest_va: BASE + 0x1000,
                    hash: 1,
                    code: FILL_SHADER,
                    wave32: false,
                },
                rsrc1: crate::guest_compute::FILL_RSRC1,
                rsrc2: crate::guest_compute::FILL_RSRC2,
                threads: [64, 1, 1],
                start: [0; 3],
                user: &user,
                launch: ComputeLaunch::Direct { counts: [4, 1, 1], initiator: crate::guest_compute::FILL_INITIATOR },
            })
            .unwrap();
        direct.flush().unwrap();
        let out = &words[(3 << 20) / 4..(3 << 20) / 4 + 256];
        for (i, &value) in out.iter().enumerate() {
            assert_eq!(value, 3 * i as u32 + 7, "output {i}");
        }
        // Ordered writes cross the chunk boundary.
        let edge = BASE + (2 << 20) - 4;
        direct.write_words(edge, &[0x1111_2222, 0x3333_4444]).unwrap();
        direct.flush().unwrap();
        assert_eq!(&words[(2 << 20) / 4 - 1..(2 << 20) / 4 + 1], &[0x1111_2222, 0x3333_4444]);
        println!("direct backing: {:?}", direct.stats);
    }

    /// Needs the idle iGPU: `cargo test --lib direct::tests::fill -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn fill_runs_from_guest_memory_at_guest_addresses() {
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        direct.trace = true;
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 1 << 20;
        // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        // Program at +0x1000, output at +0x10000.
        words[0x400..0x400 + FILL_SHADER.len()].copy_from_slice(FILL_SHADER);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let user = [
            Reg { offset: 0, value: output as u32 },
            Reg { offset: 1, value: (output >> 32) as u32 },
        ];
        direct
            .dispatch(&Dispatch {
                program: Program {
                    pgm_lo: SH_COMPUTE_PGM_LO,
                    guest_va: BASE + 0x1000,
                    hash: 1,
                    code: FILL_SHADER,
                    wave32: false,
                },
                rsrc1: crate::guest_compute::FILL_RSRC1,
                rsrc2: crate::guest_compute::FILL_RSRC2,
                threads: [64, 1, 1],
                start: [0; 3],
                user: &user,
                launch: ComputeLaunch::Direct { counts: [4, 1, 1], initiator: crate::guest_compute::FILL_INITIATOR },
            })
            .unwrap();
        direct.flush().unwrap();
        let out = &words[0x4000..0x4000 + 256];
        for (i, &value) in out.iter().enumerate() {
            assert_eq!(value, 3 * i as u32 + 7, "output {i}");
        }
        assert_eq!(words[0x4000 + 256], 0);
        // Ordered writes and copies land in guest memory.
        direct.write_words(BASE + 0x30000, &[0x1111_2222, 0x3333_4444, 0x5555_6666]).unwrap();
        direct.copy(BASE + 0x30000, BASE + 0x31000, 12).unwrap();
        direct.copy(BASE + 0x10000, BASE + 0x32000, 1024).unwrap();
        direct.flush().unwrap();
        assert_eq!(&words[0xc000..0xc003], &[0x1111_2222, 0x3333_4444, 0x5555_6666]);
        assert_eq!(&words[0xc400..0xc403], &[0x1111_2222, 0x3333_4444, 0x5555_6666]);
        for i in 0..256 {
            assert_eq!(words[0xc800 + i], 3 * i as u32 + 7, "copied output {i}");
        }
        // A linear 128x16 surface of 32-bit elements at +0x20000 reads back in row order.
        for i in 0..128 * 16 {
            words[0x8000 + i] = 0x1000_0000 + i as u32;
        }
        let mut rows = vec![0u32; 100 * 16];
        direct.read_surface(BASE + 0x20000, 100, 16, 0, None, &mut rows).unwrap();
        for y in 0..16 {
            for x in 0..100 {
                assert_eq!(rows[y * 100 + x], 0x1000_0000 + (y * 128 + x) as u32, "element {x},{y}");
            }
        }
        println!("direct fill: {:?}", direct.stats);
    }

    /// Hardware probe, needs the idle iGPU:
    /// `cargo test --lib direct::tests::lds_atomics -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn lds_atomics_return_in_lane_order() {
        static PROBE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lds_order_probe.bin"));
        let code: Vec<u32> = PROBE.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let user = [
            Reg { offset: 0, value: output as u32 },
            Reg { offset: 1, value: (output >> 32) as u32 },
        ];
        const GROUPS: u32 = 512;
        for (name, group, limits) in [
            ("one wave a group", 64u32, 0u32),
            ("four waves a group", 256, 0),
            ("four waves, SIMD_DEST_CNTL", 256, 1 << 22),
            ("four waves, FORCE_SIMD_DIST", 256, 1 << 23),
            ("four waves, both", 256, 3 << 22),
            ("four waves, one group a CU", 256, 1 << 12),
            ("four waves, WAVES_PER_SH 4", 256, 4),
        ] {
            let mut wrong = 0;
            let mut sample = String::new();
            for round in 0..4 {
                words[0x4000..0x4000 + (GROUPS * 256) as usize].fill(0xdead_beef);
                direct.set_reg(BANK_SH, SH_COMPUTE_RESOURCE_LIMITS, limits).unwrap();
                direct
                    .dispatch(&Dispatch {
                        program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 77, code: &code, wave32: false },
                        rsrc1: 0x402c_0084,
                        rsrc2: (2 << 1) | (1 << 7) | (1 << 15),
                        threads: [group, 1, 1],
                        start: [0; 3],
                        user: &user,
                        launch: ComputeLaunch::Direct { counts: [GROUPS, 1, 1], initiator: 0x41 },
                    })
                    .unwrap();
                direct.flush().unwrap();
                for g in 0..GROUPS {
                    for t in 0..group {
                        let got = words[0x4000 + (g * 256 + t) as usize];
                        if got != t % 64 {
                            wrong += 1;
                            if sample.len() < 300 {
                                sample += &format!(" r{round} g{g} t{t}={got}");
                            }
                        }
                    }
                }
            }
            println!("{name}: {wrong} of {} ranks out of lane order;{sample}", 4 * GROUPS * group);
        }
    }

    /// Hardware probe: every atomic add to shader-local memory must arrive. Prints how many words
    /// ended with a wrong count, by the word's place in a 128-byte row:
    /// `cargo test --lib direct::tests::lds_atomic_adds -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn lds_atomic_adds_all_arrive() {
        static PROBE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lds_atomic_probe.bin"));
        let code: Vec<u32> = PROBE.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let number = |name: &str, default: u32| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let (repeats, rounds, threads) = (number("NEO_DIRECT_REPEAT", 50), number("NEO_DIRECT_ROUNDS", 16), number("NEO_DIRECT_THREADS", 1024));
        const GROUPS: u32 = 64;
        for (shift, step) in [(0u32, 1u32), (0, 33), (2, 1), (4, 33), (6, 1), (10, 1)] {
            let mut expected = vec![0u32; 1024];
            for t in 0..threads {
                for round in 0..rounds {
                    expected[(((t >> shift) + round * step) % 1024) as usize] += 1;
                }
            }
            let mut wrong = [0u32; 32];
            let mut samples = String::new();
            for _ in 0..repeats {
                let user: Vec<Reg> = [output as u32, (output >> 32) as u32, rounds, step, shift].iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
                words[0x4000..0x4000 + (GROUPS * 1024) as usize].fill(0xdead_beef);
                direct
                    .dispatch(&Dispatch {
                        program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 79, code: &code, wave32: false },
                        rsrc1: 0x402c_0087,
                        rsrc2: (5 << 1) | (1 << 7) | (8 << 15),
                        threads: [threads, 1, 1],
                        start: [0; 3],
                        user: &user,
                        launch: ComputeLaunch::Direct { counts: [GROUPS, 1, 1], initiator: 0x41 },
                    })
                    .unwrap();
                direct.flush().unwrap();
                for g in 0..GROUPS {
                    for t in 0..threads.min(1024) {
                        let got = words[0x4000 + (g * 1024 + t) as usize];
                        if got != expected[t as usize] {
                            wrong[(t % 32) as usize] += 1;
                            if samples.len() < 200 {
                                samples += &format!(" word {t}: {got} for {}", expected[t as usize]);
                            }
                        }
                    }
                }
            }
            println!("{threads} threads, shift {shift}, step {step}: wrong words by place in a row {wrong:?};{samples}");
        }
    }

    /// Hardware probe: the accesses to shader-local memory that add the thread's place in its
    /// wave must go to offset + the low half of M0 + 4 * place, natively and as rebuilt for
    /// `Quirks::spread_local_memory` (run with and without `NEO_DIRECT_LDS_SPREAD=0`):
    /// `cargo test --lib direct::tests::lds_addtid -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn lds_addtid_accesses_land() {
        static PROBE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lds_addtid_probe.bin"));
        let code: Vec<u32> = PROBE.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        // The high half of M0 must not count.
        const M0: u32 = 0x0003_0040;
        let user: Vec<Reg> = [output as u32, (output >> 32) as u32, M0].iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
        words[0x4000..0x4000 + 1088].fill(0xdead_beef);
        direct
            .dispatch(&Dispatch {
                program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 80, code: &code, wave32: false },
                rsrc1: 0x402c_0087,
                rsrc2: (3 << 1) | (8 << 15),
                threads: [64, 1, 1],
                start: [0; 3],
                user: &user,
                launch: ComputeLaunch::Direct { counts: [1, 1, 1], initiator: 0x41 },
            })
            .unwrap();
        direct.flush().unwrap();
        let first = ((M0 & 0xffff) + 0x20) / 4;
        let mut wrong = String::new();
        for word in 0..1024u32 {
            let expected = if (first..first + 64).contains(&word) { 0x1000 + word - first } else { u32::MAX };
            let got = words[0x4000 + word as usize];
            if got != expected && wrong.len() < 400 {
                wrong += &format!(" word {word}: {got:#x} for {expected:#x};");
            }
        }
        for thread in 0..64u32 {
            let got = words[0x4000 + 1024 + thread as usize];
            if got != 0x1000 + thread && wrong.len() < 800 {
                wrong += &format!(" thread {thread} read {got:#x};");
            }
        }
        assert!(wrong.is_empty(), "{wrong}");
    }

    /// Hardware probe: shader-local memory must return what was written to it. Prints, for each
    /// record position within a 128-byte row and each of its four dwords, how many reads came
    /// back wrong: `cargo test --lib direct::tests::lds_memory -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn lds_memory_reads_back() {
        static WIDE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lds_memory_probe.bin"));
        static PAIRS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lds_memory_probe_b64.bin"));
        let pairs = std::env::var("NEO_DIRECT_PROBE").is_ok_and(|v| v == "b64");
        println!("{} accesses", if pairs { "paired 64-bit" } else { "128-bit" });
        let code: Vec<u32> = if pairs { PAIRS } else { WIDE }.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let number = |name: &str, default: u32| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let (repeats, rounds) = (number("NEO_DIRECT_REPEAT", 200), number("NEO_DIRECT_ROUNDS", 28));
        const GROUPS: u32 = 128;
        let mut wrong = [[0u32; 4]; 8];
        let mut bits = [[0u32; 4]; 8];
        let mut reads = 0u64;
        for repeat in 0..repeats {
            let distance = [0u32, 2, 6, 16, 64, 126][repeat as usize % 6];
            let user: Vec<Reg> =
                [output as u32, (output >> 32) as u32, rounds, distance].iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
            words[0x4000..0x4000 + (GROUPS * 64 * 8) as usize].fill(0xdead_beef);
            direct
                .dispatch(&Dispatch {
                    program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 78, code: &code, wave32: false },
                    rsrc1: 0x402c_0087,
                    rsrc2: (4 << 1) | (1 << 7) | (4 << 15),
                    threads: [64, 1, 1],
                    start: [0; 3],
                    user: &user,
                    launch: ComputeLaunch::Direct { counts: [GROUPS, 1, 1], initiator: 0x41 },
                })
                .unwrap();
            direct.flush().unwrap();
            for g in 0..GROUPS {
                for t in 0..64u32 {
                    let slot = (2 * t + distance) & 126;
                    for k in 0..8u32 {
                        let got = words[0x4000 + ((g * 64 + t) * 8 + k) as usize];
                        reads += u64::from(rounds);
                        if got != 0 {
                            let position = ((slot + k / 4) % 8) as usize;
                            wrong[position][(k % 4) as usize] += 1;
                            bits[position][(k % 4) as usize] |= got;
                        }
                    }
                }
            }
        }
        println!("{reads} dwords read");
        for position in 0..8 {
            println!("record {position} of a row: wrong reads {:?}, bits {:x?}", wrong[position], bits[position]);
        }
    }

    /// Hardware probe: with SCRATCH_EN and COMPUTE_TMPRING_SIZE set, every wave alive at one time
    /// gets its own piece of the scratch ring, as a byte offset in the SGPR after the workgroup
    /// ID: `cargo test --lib direct::tests::scratch_offsets -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn scratch_offsets_are_per_wave() {
        static PROBE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scratch_offset_probe.bin"));
        let code: Vec<u32> = PROBE.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let output = BASE + 0x10000;
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let user = [Reg { offset: 0, value: output as u32 }, Reg { offset: 1, value: (output >> 32) as u32 }];
        const GROUPS: u32 = 256;
        for ring in [0x20500u32, 0x1040] {
            words[0x4000..0x4000 + (GROUPS * 64) as usize].fill(0xdead_beef);
            direct.set_reg(BANK_SH, SH_COMPUTE_TMPRING_SIZE, ring).unwrap();
            direct
                .dispatch(&Dispatch {
                    program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 79, code: &code, wave32: false },
                    rsrc1: 0x402c_0084,
                    rsrc2: 1 | (2 << 1) | (1 << 7),
                    threads: [64, 1, 1],
                    start: [0; 3],
                    user: &user,
                    launch: ComputeLaunch::Direct { counts: [GROUPS, 1, 1], initiator: 0x41 },
                })
                .unwrap();
            direct.flush().unwrap();
            let mut offsets = BTreeMap::new();
            let mut uneven = 0;
            for g in 0..GROUPS as usize {
                let wave = &words[0x4000 + g * 64..0x4000 + g * 64 + 64];
                uneven += usize::from(wave.iter().any(|&w| w != wave[0]));
                *offsets.entry(wave[0]).or_insert(0u32) += 1;
            }
            println!("ring {ring:#x}: {} distinct offsets, {uneven} waves with unequal lanes: {:x?}", offsets.len(), offsets.iter().take(12).collect::<Vec<_>>());
        }
    }

    /// Hardware probe: which high dwords of a flat address select shader-local memory and
    /// scratch on this GPU: `cargo test --lib direct::tests::flat_windows -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn flat_windows_reach_local_memory_and_scratch() {
        static PROBE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flat_aperture_probe.bin"));
        let code: Vec<u32> = PROBE.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 4 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        words[0x400..0x400 + code.len()].copy_from_slice(&code);
        let (output, scratch) = (BASE + 0x10000, BASE + 0x100000);
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        const GROUPS: u32 = 16;
        // The probe goes through the same lowering as guest programs, which moves the PS5's
        // windows (0x8000_0000 and 0x7000_0000) to this GPU's. An address in neither window
        // would hang the GPU, so `NEO_DIRECT_LDS_HIGH` and `NEO_DIRECT_SCRATCH_HIGH` (hexadecimal)
        // try one other candidate at a time.
        let number = |name: &str| std::env::var(name).ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        for highs in [[0x2000_0000, 0x8000_0000, 0x1000_0000, 0x7000_0000], [number("NEO_DIRECT_LDS_HIGH"), 0, number("NEO_DIRECT_SCRATCH_HIGH"), 0]] {
            let user: Vec<Reg> = [output as u32, (output >> 32) as u32, scratch as u32, (scratch >> 32) as u32, highs[0], highs[1], highs[2], highs[3]]
                .iter()
                .enumerate()
                .map(|(offset, &value)| Reg { offset: offset as u32, value })
                .collect();
            words[0x4000..0x4000 + (GROUPS * 64 * 4) as usize].fill(0xdead_beef);
            direct.set_reg(BANK_SH, SH_COMPUTE_TMPRING_SIZE, 0x1040).unwrap();
            direct
                .dispatch(&Dispatch {
                    program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + 0x1000, hash: 80, code: &code, wave32: false },
                    rsrc1: 0x402c_0085,
                    rsrc2: 1 | (8 << 1) | (1 << 7) | (2 << 15),
                    threads: [64, 1, 1],
                    start: [0; 3],
                    user: &user,
                    launch: ComputeLaunch::Direct { counts: [GROUPS, 1, 1], initiator: 0x41 },
                })
                .unwrap();
            direct.flush().unwrap();
            let mut hits = [0u32; 4];
            for g in 0..GROUPS {
                for t in 0..64u32 {
                    let got = &words[0x4000 + ((g * 64 + t) * 4) as usize..][..4];
                    for k in 0..4 {
                        hits[k] += u32::from(got[k] == t + if k % 2 == 0 { 100 } else { 1000 });
                    }
                }
            }
            println!(
                "of {} threads: LDS through {:#x}: {}, through {:#x}: {}; scratch through {:#x}: {}, through {:#x}: {} (first thread read {:x?})",
                GROUPS * 64, highs[0], hits[0], highs[1], hits[1], highs[2], hits[2], highs[3], hits[3], &words[0x4000..0x4004]
            );
        }
    }

    /// Runs a dumped guest radix-scatter program (`NEO_DIRECT_SCATTER=<program-9164....bin>`) over
    /// records whose keys are all equal, where every pass must leave the order as it is:
    /// `cargo test --lib direct::tests::guest_scatter -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn guest_scatter_keeps_equal_keys_in_order() {
        let Ok(path) = std::env::var("NEO_DIRECT_SCATTER") else {
            println!("NEO_DIRECT_SCATTER is not set");
            return;
        };
        let code: Vec<u32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let limits: u32 = std::env::var("NEO_DIRECT_LIMITS").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 16 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        const CODE: u64 = 0x1000;
        const HEADER: u64 = 0x10000;
        const PREFIX: u64 = 0x20000;
        const COUNTERS: u64 = 0x30000;
        const SCRATCH: u64 = 0x100000;
        const A: u64 = 0x400000;
        const B: u64 = 0x800000;
        words[(CODE / 4) as usize..(CODE / 4) as usize + code.len()].copy_from_slice(&code);
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let at = |offset: u64| (BASE + offset) as u32;
        let high = (BASE >> 32) as u32;
        for n in [585u32, 2669, 21010] {
            let blocks = n.div_ceil(512);
            words[(SCRATCH / 4) as usize..(SCRATCH / 4) as usize + (blocks * 256) as usize].fill(0);
            words[(COUNTERS / 4) as usize..(COUNTERS / 4) as usize + 16].fill(0);
            for pass in 0..8usize {
                for digit in 0..256usize {
                    words[(PREFIX / 4) as usize + pass * 256 + digit] = if digit == 0 { 0 } else { n };
                }
            }
            let header = [
                at(PREFIX), high | 4 << 16, 0x800, 0x5204,
                at(COUNTERS), high | 4 << 16, 16, 0x5204,
                at(SCRATCH), high,
            ];
            words[(HEADER / 4) as usize..(HEADER / 4) as usize + header.len()].copy_from_slice(&header);
            for i in 0..n as usize {
                words[(A / 4) as usize + i * 4..(A / 4) as usize + i * 4 + 4].copy_from_slice(&[0, 0, i as u32, 0]);
            }
            words[(B / 4) as usize..(B / 4) as usize + n as usize * 4].fill(0xeeee_eeee);
            let mut report = format!("{n} records, limits {limits:#x}:");
            for pass in 0..8u32 {
                let (source, target) = if pass % 2 == 0 { (A, B) } else { (B, A) };
                // Each pass is judged alone: it starts from records in order and a blank target.
                for i in 0..n as usize {
                    words[(source / 4) as usize + i * 4..(source / 4) as usize + i * 4 + 4].copy_from_slice(&[0, 0, i as u32, 0]);
                }
                words[(target / 4) as usize..(target / 4) as usize + n as usize * 4].fill(0xeeee_eeee);
                let user = [
                    at(HEADER), high, at(source), high, at(target), high, n, blocks, pass << 28 | 0x0800_0200,
                ];
                let user: Vec<Reg> = user.iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
                direct.set_reg(BANK_SH, SH_COMPUTE_RESOURCE_LIMITS, limits).unwrap();
                // NEO_DIRECT_SH=<offset>=<value>,... (hex) sets further SH registers the way a guest would.
                for pair in std::env::var("NEO_DIRECT_SH").unwrap_or_default().split(',').filter(|pair| !pair.is_empty()) {
                    let (offset, value) = pair.split_once('=').unwrap();
                    direct.set_reg(BANK_SH, u32::from_str_radix(offset, 16).unwrap(), u32::from_str_radix(value, 16).unwrap()).unwrap();
                }
                direct
                    .dispatch(&Dispatch {
                        program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + CODE, hash: 0x9164, code: &code, wave32: false },
                        rsrc1: 0x402c_0084,
                        rsrc2: 0x0003_0012,
                        threads: [256, 1, 1],
                        start: [0; 3],
                        user: &user,
                        launch: ComputeLaunch::Direct { counts: [blocks, 1, 1], initiator: 0x41 },
                    })
                    .unwrap();
                direct.flush().unwrap();
                let out = &words[(target / 4) as usize..(target / 4) as usize + n as usize * 4];
                let moved: Vec<String> = (0..n as usize)
                    .filter(|&i| out[i * 4 + 2] != i as u32)
                    .take(12)
                    .map(|i| format!("{i}<-{:#x}", out[i * 4 + 2]))
                    .collect();
                let count = (0..n as usize).filter(|&i| out[i * 4 + 2] != i as u32).count();
                report += &format!("\n  pass {pass}: {count} out of place {}", moved.join(" "));
            }
            println!("{report}");
        }
    }

    /// Runs the guest's radix sort for large record sets from dumped programs
    /// (`NEO_DIRECT_RADIX=<directory with program-<hash>.bin>`, `NEO_DIRECT_RADIX_SET=<clear>,<count>,<prefix>,<scatter>`
    /// as hashes) over records a guest run left behind (`NEO_DIRECT_KEYS`), and checks the result:
    /// `cargo test --lib direct::tests::guest_radix -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn guest_radix_sort_orders_records() {
        let Ok(dir) = std::env::var("NEO_DIRECT_RADIX") else {
            println!("NEO_DIRECT_RADIX is not set");
            return;
        };
        let set = std::env::var("NEO_DIRECT_RADIX_SET").unwrap_or_else(|_| "4e11eb71ba9bf478,21f90973eed7c571,b696f772790d801c,6e001b22877e7fed".into());
        let codes: Vec<Vec<u32>> = set
            .split(',')
            .map(|hash| std::fs::read(format!("{dir}/program-{hash}.bin")).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
            .collect();
        let number = |name: &str| std::env::var(name).ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
        // Threads of a group in the count and scatter stages, and their resource words.
        let threads = number("NEO_DIRECT_THREADS").unwrap_or(1024);
        let count_rsrc = [number("NEO_DIRECT_COUNT_RSRC1").unwrap_or(0x402c_0081), number("NEO_DIRECT_COUNT_RSRC2").unwrap_or(0x0008_0092)];
        let scatter_rsrc = [number("NEO_DIRECT_SCATTER_RSRC1").unwrap_or(0x402c_0086), number("NEO_DIRECT_SCATTER_RSRC2").unwrap_or(0x0009_0012)];
        let repeats = number("NEO_DIRECT_REPEAT").unwrap_or(1);
        let each = std::env::var("NEO_DIRECT_EACH").is_ok();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 32 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        const CODE: u64 = 0x1000;
        const HEADER: u64 = 0x20000;
        const SCRATCH: u64 = 0x100000;
        const A: u64 = 0x800000;
        const B: u64 = 0x1000000;
        let mut code_at = Vec::new();
        let mut at_word = (CODE / 4) as usize;
        for code in &codes {
            code_at.push(BASE + at_word as u64 * 4);
            words[at_word..at_word + code.len()].copy_from_slice(code);
            at_word = (at_word + code.len() + 63) & !63;
        }
        assert!(at_word as u64 * 4 <= HEADER);
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let at = |offset: u64| (BASE + offset) as u32;
        let high = (BASE >> 32) as u32;
        let records: Vec<u32> = match std::env::var("NEO_DIRECT_KEYS") {
            Ok(path) => std::fs::read(path).unwrap()[256..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(),
            Err(_) => {
                let mut seed = 0x1234_5678u32;
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed
                };
                (0..79304u32).flat_map(|i| [next(), next() & 0x3fff_ffff, i, 0]).collect()
            }
        };
        // Every record gets its place in the input as its payload, so that each one is distinct.
        let records: Vec<u32> = records.chunks_exact(4).enumerate().flat_map(|(i, r)| [r[0], r[1], i as u32, 0]).collect();
        let n = (records.len() / 4) as u32;
        let per_block = threads * 2;
        let blocks = n.div_ceil(per_block);
        // The guest's sort header: the digit table and the pass counters as buffers, the per-block
        // table's address, then the digit table and the counters themselves.
        let table = HEADER + 0x28;
        let counters = table + 0x800 * 4;
        let header = [at(table), high | 4 << 16, 0x800, 0x5204, at(counters), high | 4 << 16, 16, 0x5204, at(SCRATCH), high];
        let mut expected: Vec<[u32; 4]> = records.chunks_exact(4).map(|r| [r[0], r[1], r[2], r[3]]).collect();
        expected.sort_by_key(|r| (r[1], r[0]));
        let mut failed = 0;
        for round in 0..repeats {
            words[(HEADER / 4) as usize..(HEADER / 4) as usize + header.len()].copy_from_slice(&header);
            words[(counters / 4) as usize..(counters / 4) as usize + 16].fill(0);
            words[(A / 4) as usize..(A / 4) as usize + records.len()].copy_from_slice(&records);
            let mut launch = |index: usize, rsrc: [u32; 2], threads: u32, groups: u32, initiator: u32, user: &[u32]| {
                let user: Vec<Reg> = user.iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
                direct
                    .dispatch(&Dispatch {
                        program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: code_at[index], hash: 0x7ad1_0000 + index as u64, code: &codes[index], wave32: false },
                        rsrc1: rsrc[0],
                        rsrc2: rsrc[1],
                        threads: [threads, 1, 1],
                        start: [0; 3],
                        user: &user,
                        launch: ComputeLaunch::Direct { counts: [groups, 1, 1], initiator },
                    })
                    .unwrap();
                if each {
                    direct.flush().unwrap();
                } else {
                    direct.barrier().unwrap();
                }
            };
            launch(0, [0x402c_0041, 0x92], 64, 2048, 0x61, &[at(table), high | 4 << 16, 0x800, 0x5204, 0, 0, 0, 0, 1, 0x10, 0x40, 2]);
            let stage = |source: u64, target: u64, pass: u32| {
                [at(HEADER), high, at(source), high, at(target), high, n, blocks, pass << 28 | 0x0800_0000 | per_block, 0, 0x40, 2]
            };
            launch(1, count_rsrc, threads, blocks, 0x41, &stage(A, B, 0));
            let mut counts = vec![0u32; 0x800];
            for record in records.chunks_exact(4) {
                let key = u64::from(record[1]) << 32 | u64::from(record[0]);
                for pass in 0..8 {
                    counts[pass * 256 + (key >> (pass * 8)) as usize % 256] += 1;
                }
            }
            let check = |what: &str, want: &[u32], got: &[u32]| {
                if !each {
                    return;
                }
                let wrong: Vec<String> = (0..0x800)
                    .filter(|&i| got[i] != want[i])
                    .map(|i| format!("pass {} digit {:#x}: {} for {}", i / 256, i % 256, got[i], want[i]))
                    .collect();
                if !wrong.is_empty() {
                    println!("  round {round} {what}: {} wrong: {}", wrong.len(), wrong[..wrong.len().min(6)].join("; "));
                }
            };
            check("counts", &counts, &words[(table / 4) as usize..(table / 4) as usize + 0x800]);
            if each {
                // The later stages start from correct counts.
                words[(table / 4) as usize..(table / 4) as usize + 0x800].copy_from_slice(&counts);
            }
            launch(2, [0x402c_0042, 0x8084], 256, 8, 0x41, &stage(A, B, 0));
            let mut starts = vec![0u32; 0x800];
            for pass in 0..8 {
                let mut sum = 0;
                for digit in 0..256 {
                    starts[pass * 256 + digit] = sum;
                    sum += counts[pass * 256 + digit];
                }
            }
            check("starts", &starts, &words[(table / 4) as usize..(table / 4) as usize + 0x800]);
            if each {
                words[(table / 4) as usize..(table / 4) as usize + 0x800].copy_from_slice(&starts);
            }
            for pass in 0..8u32 {
                let (source, target) = if pass % 2 == 0 { (A, B) } else { (B, A) };
                launch(3, scatter_rsrc, threads, blocks, 0x41, &stage(source, target, pass));
                if !each {
                    continue;
                }
                // Each pass against a stable partition of its input by its digit.
                let records = |at: u64| -> Vec<[u32; 4]> {
                    words[(at / 4) as usize..(at / 4) as usize + n as usize * 4].chunks_exact(4).map(|r| [r[0], r[1], r[2], r[3]]).collect()
                };
                let (input, output) = (records(source), records(target));
                let digit = |r: &[u32; 4]| ((u64::from(r[1]) << 32 | u64::from(r[0])) >> (pass * 8)) as usize & 0xff;
                let mut order: Vec<usize> = (0..n as usize).collect();
                order.sort_by_key(|&i| digit(&input[i]));
                let mut shown = 0;
                let mut wrong = 0;
                for (slot, &from) in order.iter().enumerate() {
                    if output[slot] == input[from] {
                        continue;
                    }
                    wrong += 1;
                    if shown < 12 {
                        shown += 1;
                        let went = output.iter().position(|r| *r == input[from]);
                        let holds = input.iter().position(|r| *r == output[slot]);
                        println!(
                            "  round {round} pass {pass}: slot {slot} lacks record {from} (block {} thread {} half {} digit {:#x}), which went to {went:?}; the slot holds input record {holds:?}",
                            from as u32 / per_block, from as u32 % per_block % threads, from as u32 % per_block / threads, digit(&input[from])
                        );
                    }
                }
                if wrong != 0 {
                    println!("  round {round} pass {pass}: {wrong} slots wrong");
                    // Later passes start from what a correct pass leaves.
                    for (slot, &from) in order.iter().enumerate() {
                        words[(target / 4) as usize + slot * 4..(target / 4) as usize + slot * 4 + 4].copy_from_slice(&input[from]);
                    }
                }
            }
            direct.flush().unwrap();
            let out: Vec<[u32; 4]> = words[(A / 4) as usize..(A / 4) as usize + records.len()].chunks_exact(4).map(|r| [r[0], r[1], r[2], r[3]]).collect();
            let wrong = out.iter().zip(expected.iter()).filter(|(a, b)| a != b).count();
            let order = (1..out.len()).filter(|&i| (out[i - 1][1], out[i - 1][0]) > (out[i][1], out[i][0])).count();
            let mut present = out.clone();
            present.sort_unstable();
            present.dedup();
            if wrong != 0 || repeats == 1 {
                println!("round {round}: {n} records in {blocks} blocks: {wrong} not where a stable sort puts them, {order} order violations, {} distinct records", present.len());
            }
            failed += u32::from(wrong != 0);
        }
        println!("{failed} of {repeats} sorts wrong");
    }

    /// Runs a dumped guest bitonic-sort program (`NEO_DIRECT_BITONIC=<program-01c4....bin>`) with the
    /// pass schedule the guest uses and checks the order of the result:
    /// `cargo test --lib direct::tests::guest_bitonic -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn guest_bitonic_sort_orders_records() {
        let Ok(path) = std::env::var("NEO_DIRECT_BITONIC") else {
            println!("NEO_DIRECT_BITONIC is not set");
            return;
        };
        let code: Vec<u32> = std::fs::read(path).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let node = crate::amdgpu::default_render_node().unwrap();
        let mut direct = Direct::open(&node).unwrap();
        const BASE: u64 = 0x20_0000_0000;
        const SIZE: u64 = 16 << 20;
        let mapped = unsafe { mmap(BASE as *mut c_void, SIZE as usize, 3, 0x2 | 0x20 | 0x100000, -1, 0) };
        assert_eq!(mapped as u64, BASE, "fixed guest mapping");
        let words = unsafe { std::slice::from_raw_parts_mut(BASE as *mut u32, (SIZE / 4) as usize) };
        const CODE: u64 = 0x1000;
        let data_at: u64 = 0x400000 + std::env::var("NEO_DIRECT_OFFSET").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        words[(CODE / 4) as usize..(CODE / 4) as usize + code.len()].copy_from_slice(&code);
        unsafe { direct.sync_memory(&[(BASE, SIZE)]).unwrap() };
        let key = |r: &[u32]| (r[1], r[0], r[3] & 0x3fff_ffff, r[2]);
        let each = std::env::var("NEO_DIRECT_EACH").is_ok();
        let number = |name: &str| std::env::var(name).ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
        let rsrc1 = number("NEO_DIRECT_RSRC1").unwrap_or(0x402c_0084);
        let repeats = number("NEO_DIRECT_REPEAT").unwrap_or(1);
        let mut failed = 0;
        let mut changed = [[0u32; 4]; 8];
        let mut flipped = [[0u32; 4]; 8];
        for round in 0..repeats {
        for (name, n, order) in [("in order", 585u32, 0u32), ("in order", 2669, 0), ("in order", 15575, 0), ("shuffled", 585, 1), ("shuffled", 15575, 1), ("random keys", 15575, 2)] {
            let mut seed = 0x1234_5678u32;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            };
            let mut ids: Vec<u32> = (0..n).collect();
            if order != 0 {
                for i in (1..n as usize).rev() {
                    ids.swap(i, next() as usize % (i + 1));
                }
            }
            let data = (data_at / 4) as usize;
            for (i, &id) in ids.iter().enumerate() {
                let code = if order == 2 { [next(), next() & 0xffff] } else { [0, 0] };
                words[data + i * 4..data + i * 4 + 4].copy_from_slice(&[code[0], code[1], id, 0]);
            }
            // NEO_DIRECT_KEYS=<keys-....bin> sorts records a guest run left behind instead (256 bytes
            // of header, then the records).
            let mut n = n;
            if let Ok(path) = std::env::var("NEO_DIRECT_KEYS") {
                let records: Vec<u32> = std::fs::read(path).unwrap()[256..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                n = (records.len() / 4) as u32;
                words[data..data + records.len()].copy_from_slice(&records);
            }
            let padded = n.next_power_of_two().max(128);
            let groups = padded / 128;
            let mut passes = vec![[1u32, 1, 28, 0]];
            let mut level = 7;
            while (1u32 << level) < padded {
                passes.push([1 << level, 1 << level, 7, level - 6]);
                passes.push([1 << level, 1 << (level - 7), level - 6, 0]);
                level += 1;
            }
            let first_only = std::env::var("NEO_DIRECT_FIRST_ONLY").is_ok();
            if first_only {
                passes.truncate(1);
            }
            let input = words[data..data + n as usize * 4].to_vec();
            for pass in &passes {
                let user = [(BASE + data_at) as u32, (BASE >> 32) as u32, n, pass[0], pass[1], pass[2], pass[3]];
                let user: Vec<Reg> = user.iter().enumerate().map(|(offset, &value)| Reg { offset: offset as u32, value }).collect();
                direct
                    .dispatch(&Dispatch {
                        program: Program { pgm_lo: SH_COMPUTE_PGM_LO, guest_va: BASE + CODE, hash: 0x01c4, code: &code, wave32: false },
                        rsrc1,
                        rsrc2: 0x0002_008e,
                        threads: [64, 1, 1],
                        start: [0; 3],
                        user: &user,
                        launch: ComputeLaunch::Direct { counts: [groups, 1, 1], initiator: 0x41 },
                    })
                    .unwrap();
                if each {
                    direct.flush().unwrap();
                } else {
                    direct.barrier().unwrap();
                }
            }
            direct.flush().unwrap();
            let out = &words[data..data + n as usize * 4];
            if first_only && order == 0 {
                // Records in order stay where they are: every difference is a fault.
                for (i, (a, b)) in input.iter().zip(out.iter()).enumerate() {
                    if a != b {
                        changed[i / 4 % 8][i % 4] += 1;
                        flipped[i / 4 % 8][i % 4] |= a ^ b;
                    }
                }
            }
            let bad: Vec<usize> = (1..n as usize).filter(|&i| key(&out[(i - 1) * 4..i * 4]) >= key(&out[i * 4..i * 4 + 4])).collect();
            let mut seen: Vec<u32> = (0..n as usize).map(|i| out[i * 4 + 2]).collect();
            seen.sort_unstable();
            seen.dedup();
            if repeats == 1 || !bad.is_empty() || seen.len() != n as usize {
                println!("{n} records {name}: {} order violations {:?}, {} of {n} records present", bad.len(), &bad[..bad.len().min(10)], seen.len());
            }
            failed += u32::from(!bad.is_empty() || seen.len() != n as usize);
        }
        let _ = round;
        }
        println!("{failed} of {} sorts wrong", repeats * 6);
        if std::env::var("NEO_DIRECT_FIRST_ONLY").is_ok() {
            for position in 0..8 {
                println!("record {position} of a row: changed dwords {:?}, bits {:x?}", changed[position], flipped[position]);
            }
        }
    }
}
