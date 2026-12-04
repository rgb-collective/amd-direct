//! Thin wrapper over libdrm_amdgpu: the same userspace interface RADV and RadeonSI sit on.
//! Struct layouts were checked against /usr/include/libdrm with offsetof.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr::null_mut;
use std::time::Duration;

type DevH = *mut c_void;
type BoH = *mut c_void;
type CtxH = *mut c_void;
type VaH = *mut c_void;

#[repr(C)]
struct BoAllocRequest {
    alloc_size: u64,
    phys_alignment: u64,
    preferred_heap: u32,
    flags: u64,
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
struct BoListEntry {
    bo_handle: u32,
    bo_priority: u32,
}

unsafe extern "C" {
    fn amdgpu_device_initialize(
        fd: c_int,
        major: *mut u32,
        minor: *mut u32,
        dev: *mut DevH,
    ) -> c_int;
    fn amdgpu_device_deinitialize(dev: DevH) -> c_int;
    fn amdgpu_get_marketing_name(dev: DevH) -> *const c_char;
    fn amdgpu_query_info(dev: DevH, id: u32, size: u32, value: *mut c_void) -> c_int;
    fn amdgpu_query_gpu_info(dev: DevH, info: *mut c_void) -> c_int;
    fn amdgpu_bo_alloc(dev: DevH, req: *mut BoAllocRequest, bo: *mut BoH) -> c_int;
    fn amdgpu_bo_free(bo: BoH) -> c_int;
    fn amdgpu_create_bo_from_user_mem(
        dev: DevH,
        cpu: *mut c_void,
        size: u64,
        bo: *mut BoH,
    ) -> c_int;
    fn amdgpu_bo_cpu_map(bo: BoH, cpu: *mut *mut c_void) -> c_int;
    fn amdgpu_bo_cpu_unmap(bo: BoH) -> c_int;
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
    fn amdgpu_va_range_free(handle: VaH) -> c_int;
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
    fn amdgpu_cs_ctx_free(ctx: CtxH) -> c_int;
    fn amdgpu_cs_query_reset_state2(ctx: CtxH, flags: *mut u64) -> c_int;
    fn amdgpu_bo_list_create_raw(
        dev: DevH,
        n: u32,
        entries: *const BoListEntry,
        handle: *mut u32,
    ) -> c_int;
    fn amdgpu_bo_list_destroy_raw(dev: DevH, handle: u32) -> c_int;
    fn amdgpu_cs_submit_raw2(
        dev: DevH,
        ctx: CtxH,
        bo_list: u32,
        n: c_int,
        chunks: *mut CsChunk,
        seq: *mut u64,
    ) -> c_int;
    fn amdgpu_cs_query_fence_status(
        f: *mut CsFence,
        timeout_ns: u64,
        flags: u64,
        expired: *mut u32,
    ) -> c_int;
}

pub const HW_IP_COMPUTE: u32 = 1;
const INFO_DEV_INFO: u32 = 0x16;
pub const DOMAIN_GTT: u32 = 2;
pub const DOMAIN_VRAM: u32 = 4;
const CREATE_CPU_ACCESS: u64 = 1;
const VM_RWX: u64 = 2 | 4 | 8;
const VA_OP_MAP: u32 = 1;
const VA_OP_UNMAP: u32 = 2;
const VA_OP_CLEAR: u32 = 3;
const VA_OP_REPLACE: u32 = 4;
const VM_PRT: u64 = 1 << 4;
const CHUNK_ID_IB: u32 = 1;

fn check(r: c_int, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!(
            "{what} failed: {r} ({})",
            std::io::Error::from_raw_os_error(-r)
        ))
    }
}

pub struct DevInfo {
    pub device_id: u32,
    pub chip_rev: u32,
    pub external_rev: u32,
    pub family: u32,
    pub num_se: u32,
    pub sa_per_se: u32,
    pub max_sclk_khz: u64,
    pub cu_active: u32,
    pub wave_size: u32,
}

/// The render node to open: `AMD_DIRECT_RENDER_NODE` when set, otherwise the only DRM render node
/// whose device vendor is AMD (0x1002). The NVIDIA card is never selected.
pub fn default_render_node() -> Result<String, String> {
    if let Ok(node) = std::env::var("AMD_DIRECT_RENDER_NODE") {
        return Ok(node);
    }
    let entries = std::fs::read_dir("/sys/class/drm").map_err(|e| format!("/sys/class/drm: {e}"))?;
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("renderD") {
            continue;
        }
        let vendor = std::fs::read_to_string(entry.path().join("device/vendor")).unwrap_or_default();
        if vendor.trim() == "0x1002" {
            found.push(name.into_owned());
        }
    }
    found.sort();
    match found.len() {
        1 => Ok(format!("/dev/dri/{}", found[0])),
        0 => Err("no AMD render node under /sys/class/drm; set AMD_DIRECT_RENDER_NODE".into()),
        _ => Err(format!(
            "several AMD render nodes ({}); set AMD_DIRECT_RENDER_NODE",
            found.join(", ")
        )),
    }
}

pub struct Device {
    dev: DevH,
    _fd: OwnedFd,
    pub drm_minor: u32,
}

impl Device {
    pub fn open(path: &str) -> Result<Device, String> {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("{path}: {e}"))?;
        let fd: OwnedFd = f.into();
        let (mut major, mut minor, mut dev) = (0, 0, null_mut());
        check(
            unsafe { amdgpu_device_initialize(fd.as_raw_fd(), &mut major, &mut minor, &mut dev) },
            "device init",
        )?;
        Ok(Device {
            dev,
            _fd: fd,
            drm_minor: minor,
        })
    }

    pub fn name(&self) -> String {
        let p = unsafe { amdgpu_get_marketing_name(self.dev) };
        if p.is_null() {
            "?".into()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    pub fn info(&self) -> Result<DevInfo, String> {
        let mut raw = [0u8; 448];
        check(
            unsafe { amdgpu_query_info(self.dev, INFO_DEV_INFO, 448, raw.as_mut_ptr().cast()) },
            "dev info",
        )?;
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        Ok(DevInfo {
            device_id: u32_at(0),
            chip_rev: u32_at(4),
            external_rev: u32_at(8),
            family: u32_at(16),
            num_se: u32_at(20),
            sa_per_se: u32_at(24),
            max_sclk_khz: u64_at(32),
            cu_active: u32_at(48),
            wave_size: u32_at(240),
        })
    }

    /// GB_ADDR_CONFIG as the kernel reports it. GFX10: NUM_PIPES (log2) in bits 2:0,
    /// PIPE_INTERLEAVE_SIZE 5:3, MAX_COMPRESSED_FRAGS 7:6, NUM_PKRS (log2) 10:8. The pipe and packer
    /// counts select the swizzle patterns of the pipe-dependent tile modes (the X and T modes).
    pub fn gb_addr_cfg(&self) -> Result<u32, String> {
        // struct amdgpu_gpu_info is 416 bytes with gb_addr_cfg at offset 96.
        let mut raw = [0u64; 64];
        check(unsafe { amdgpu_query_gpu_info(self.dev, raw.as_mut_ptr().cast()) }, "gpu info")?;
        Ok((raw[12] & 0xFFFF_FFFF) as u32)
    }

    /// A CPU-visible buffer mapped at a GPU virtual address, readable, writable and executable.
    pub fn alloc(&self, size: u64, domain: u32) -> Result<Buffer<'_>, String> {
        self.alloc_at(size, domain, None)
    }

    /// Like `alloc`, but `at` asks for an exact GPU virtual address (a PS5 guest address, so
    /// descriptors and pointers in guest memory work unchanged).
    pub fn alloc_at(&self, size: u64, domain: u32, at: Option<u64>) -> Result<Buffer<'_>, String> {
        let size = size.next_multiple_of(4096);
        let mut req = BoAllocRequest {
            alloc_size: size,
            phys_alignment: 4096,
            preferred_heap: domain,
            flags: CREATE_CPU_ACCESS,
        };
        let mut bo = null_mut();
        check(
            unsafe { amdgpu_bo_alloc(self.dev, &mut req, &mut bo) },
            "bo alloc",
        )?;
        let (mut va, mut vah) = (0u64, null_mut());
        let r = unsafe {
            amdgpu_va_range_alloc(
                self.dev,
                0,
                size,
                if at.is_some() { 4096 } else { 1 << 16 },
                at.unwrap_or(0),
                &mut va,
                &mut vah,
                0,
            )
        };
        if r != 0 || at.is_some_and(|a| a != va) {
            unsafe {
                if r == 0 {
                    amdgpu_va_range_free(vah);
                }
                amdgpu_bo_free(bo);
            }
            return Err(format!("va alloc at {:#x?}: error {r}, got {va:#x}", at));
        }
        check(
            unsafe { amdgpu_bo_va_op(bo, 0, size, va, VM_RWX, VA_OP_MAP) },
            "va map",
        )?;
        let mut cpu = null_mut();
        check(unsafe { amdgpu_bo_cpu_map(bo, &mut cpu) }, "cpu map")?;
        let mut kms = 0;
        check(unsafe { amdgpu_bo_export(bo, 1, &mut kms) }, "bo export")?;
        unsafe { std::ptr::write_bytes(cpu.cast::<u8>(), 0, size as usize) };
        Ok(Buffer {
            _dev: self,
            bo,
            vah,
            va,
            size,
            cpu: cpu.cast(),
            kms,
            user: false,
        })
    }

    /// Reserves `[start, start + size)` of the GPU address space as sparse: with nothing mapped
    /// there, reads give zero and writes are dropped, where an access to a truly unmapped address
    /// hangs the queue. Buffers are then placed inside it with `Sparse::alloc`.
    pub fn sparse(&self, start: u64, size: u64) -> Result<Sparse<'_>, String> {
        // The driver library manages addresses below 4 GiB separately, so a stretch that crosses
        // 4 GiB is reserved as two parts.
        const SPLIT: u64 = 1 << 32;
        let mut parts = Vec::new();
        if start < SPLIT {
            parts.push((start, (start + size).min(SPLIT) - start, 1u64)); // AMDGPU_VA_RANGE_32_BIT
        }
        if start + size > SPLIT {
            let lo = start.max(SPLIT);
            parts.push((lo, start + size - lo, 0));
        }
        let mut sp = Sparse { dev: self, parts: Vec::new(), start, size };
        for (lo, len, flags) in parts {
            let (mut va, mut vah) = (0u64, null_mut());
            let r = unsafe { amdgpu_va_range_alloc(self.dev, 0, len, 4096, lo, &mut va, &mut vah, flags) };
            if r != 0 || va != lo {
                return Err(format!("sparse range at {lo:#x}+{len:#x}: error {r}, got {va:#x}"));
            }
            sp.parts.push((vah, lo, len));
            check(unsafe { amdgpu_bo_va_op_raw(self.dev, null_mut(), 0, len, lo, VM_PRT, VA_OP_MAP) }, "sparse map")?;
        }
        Ok(sp)
    }

    /// Wraps page-aligned process memory (for example emulator guest memory) as a buffer at GPU
    /// virtual address `at`, without copying: the GPU reads and writes the caller's pages.
    ///
    /// # Safety
    /// `ptr..ptr+size` must stay mapped and unmoved for the buffer's lifetime.
    pub unsafe fn wrap_user(&self, ptr: *mut u8, size: u64, at: u64) -> Result<Buffer<'_>, String> {
        let mut bo = null_mut();
        check(
            unsafe { amdgpu_create_bo_from_user_mem(self.dev, ptr.cast(), size, &mut bo) },
            "userptr bo",
        )?;
        let (mut va, mut vah) = (0u64, null_mut());
        let r = unsafe { amdgpu_va_range_alloc(self.dev, 0, size, 4096, at, &mut va, &mut vah, 0) };
        if r != 0 || va != at {
            unsafe { amdgpu_bo_free(bo) };
            return Err(format!("va alloc at {at:#x}: error {r}, got {va:#x}"));
        }
        check(
            unsafe { amdgpu_bo_va_op(bo, 0, size, va, VM_RWX, VA_OP_MAP) },
            "va map",
        )?;
        let mut kms = 0;
        check(unsafe { amdgpu_bo_export(bo, 1, &mut kms) }, "bo export")?;
        Ok(Buffer {
            _dev: self,
            bo,
            vah,
            va,
            size,
            cpu: ptr,
            kms,
            user: true,
        })
    }

    pub fn context(&self) -> Result<Context<'_>, String> {
        let mut ctx = null_mut();
        check(
            unsafe { amdgpu_cs_ctx_create(self.dev, &mut ctx) },
            "ctx create",
        )?;
        Ok(Context { dev: self, ctx })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { amdgpu_device_deinitialize(self.dev) };
    }
}

/// A sparse stretch of GPU address space (see `Device::sparse`).
pub struct Sparse<'d> {
    dev: &'d Device,
    parts: Vec<(VaH, u64, u64)>,
    pub start: u64,
    pub size: u64,
}

impl<'d> Sparse<'d> {
    /// A new zeroed buffer at `va` inside the range. Dropping it makes the pages sparse again.
    pub fn alloc(&self, va: u64, size: u64, domain: u32) -> Result<Buffer<'d>, String> {
        let size = size.next_multiple_of(4096);
        if va < self.start || va + size > self.start + self.size || va % 4096 != 0 {
            return Err(format!("{va:#x}+{size:#x} is outside the sparse range"));
        }
        let mut req = BoAllocRequest {
            alloc_size: size,
            phys_alignment: 4096,
            preferred_heap: domain,
            flags: CREATE_CPU_ACCESS,
        };
        let mut bo = null_mut();
        check(
            unsafe { amdgpu_bo_alloc(self.dev.dev, &mut req, &mut bo) },
            "bo alloc",
        )?;
        check(
            unsafe { amdgpu_bo_va_op_raw(self.dev.dev, bo, 0, size, va, VM_RWX, VA_OP_REPLACE) },
            "va replace",
        )?;
        let mut cpu = null_mut();
        check(unsafe { amdgpu_bo_cpu_map(bo, &mut cpu) }, "cpu map")?;
        let mut kms = 0;
        check(unsafe { amdgpu_bo_export(bo, 1, &mut kms) }, "bo export")?;
        unsafe { std::ptr::write_bytes(cpu.cast::<u8>(), 0, size as usize) };
        Ok(Buffer {
            _dev: self.dev,
            bo,
            vah: null_mut(),
            va,
            size,
            cpu: cpu.cast(),
            kms,
            user: false,
        })
    }
}

impl Drop for Sparse<'_> {
    fn drop(&mut self) {
        for &(vah, lo, len) in &self.parts {
            unsafe {
                amdgpu_bo_va_op_raw(self.dev.dev, null_mut(), 0, len, lo, 0, VA_OP_CLEAR);
                amdgpu_va_range_free(vah);
            }
        }
    }
}

pub struct Buffer<'d> {
    _dev: &'d Device,
    bo: BoH,
    vah: VaH,
    pub va: u64,
    pub size: u64,
    cpu: *mut u8,
    kms: u32,
    user: bool,
}

impl Buffer<'_> {
    pub fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.cpu, self.size as usize) }
    }
    pub fn dwords(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.cpu.cast(), self.size as usize / 4) }
    }
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        self.bytes()[offset..offset + data.len()].copy_from_slice(data);
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.user {
                amdgpu_bo_cpu_unmap(self.bo);
            }
            if self.vah.is_null() {
                // Inside a sparse range: hand the pages back to it.
                amdgpu_bo_va_op_raw(
                    self._dev.dev,
                    null_mut(),
                    0,
                    self.size,
                    self.va,
                    VM_PRT,
                    VA_OP_REPLACE,
                );
            } else {
                amdgpu_bo_va_op(self.bo, 0, self.size, self.va, 0, VA_OP_UNMAP);
                amdgpu_va_range_free(self.vah);
            }
            amdgpu_bo_free(self.bo);
        }
    }
}

pub struct Context<'d> {
    dev: &'d Device,
    ctx: CtxH,
}

#[derive(Debug)]
pub enum Wait {
    Done(Duration),
    TimedOut,
}

impl Context<'_> {
    /// Submits one indirect buffer to the first compute ring and waits up to `timeout`.
    pub fn submit_and_wait(
        &self,
        ib: &Buffer,
        ib_dwords: usize,
        bos: &[&Buffer],
        timeout: Duration,
    ) -> Result<Wait, String> {
        let entries: Vec<BoListEntry> = bos
            .iter()
            .map(|b| BoListEntry {
                bo_handle: b.kms,
                bo_priority: 0,
            })
            .collect();
        let mut list = 0;
        check(
            unsafe {
                amdgpu_bo_list_create_raw(
                    self.dev.dev,
                    entries.len() as u32,
                    entries.as_ptr(),
                    &mut list,
                )
            },
            "bo list",
        )?;
        let ibc = CsChunkIb {
            _pad: 0,
            flags: 0,
            va_start: ib.va,
            ib_bytes: (ib_dwords * 4) as u32,
            ip_type: HW_IP_COMPUTE,
            ip_instance: 0,
            ring: 0,
        };
        let mut chunk = CsChunk {
            chunk_id: CHUNK_ID_IB,
            length_dw: 8,
            chunk_data: &ibc as *const _ as u64,
        };
        let mut seq = 0;
        let start = std::time::Instant::now();
        let r =
            unsafe { amdgpu_cs_submit_raw2(self.dev.dev, self.ctx, list, 1, &mut chunk, &mut seq) };
        unsafe { amdgpu_bo_list_destroy_raw(self.dev.dev, list) };
        check(r, "cs submit")?;
        let mut fence = CsFence {
            context: self.ctx,
            ip_type: HW_IP_COMPUTE,
            ip_instance: 0,
            ring: 0,
            fence: seq,
        };
        let mut expired = 0;
        check(
            unsafe {
                amdgpu_cs_query_fence_status(&mut fence, timeout.as_nanos() as u64, 0, &mut expired)
            },
            "fence wait",
        )?;
        Ok(if expired != 0 {
            Wait::Done(start.elapsed())
        } else {
            Wait::TimedOut
        })
    }

    /// Kernel reset flags for this context (AMDGPU_CTX_QUERY2_FLAGS_*); nonzero after a hang.
    pub fn reset_flags(&self) -> u64 {
        let mut f = 0;
        unsafe { amdgpu_cs_query_reset_state2(self.ctx, &mut f) };
        f
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe { amdgpu_cs_ctx_free(self.ctx) };
    }
}
