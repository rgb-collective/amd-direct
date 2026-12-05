//! Thin wrapper over libdrm_amdgpu: the same userspace interface RADV and RadeonSI sit on.
//! Struct layouts were checked against /usr/include/libdrm with offsetof.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs::OpenOptions;
use std::ops::Deref;
use std::os::fd::{AsRawFd, OwnedFd};
use std::ptr::null_mut;
use std::rc::Rc;
use std::time::{Duration, Instant};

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
#[derive(Clone, Copy)]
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

/// The libdrm `drm_amdgpu_info_hw_ip` layout. Alignments are in bytes.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct IpInfo {
    pub major: u32,
    pub minor: u32,
    pub capability_flags: u64,
    pub ib_start_alignment: u32,
    pub ib_size_alignment: u32,
    pub available_rings: u32,
    pub discovery_version: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IpType {
    Graphics = 0,
    Compute = HW_IP_COMPUTE,
}

#[derive(Clone, Copy, Debug)]
struct RingAddress {
    ip: IpType,
    instance: u32,
    index: u32,
}

/// A kernel-advertised ring on a particular device.
pub struct Ring<'d> {
    device: &'d Device,
    address: RingAddress,
    info: IpInfo,
}

impl Ring<'_> {
    pub fn ip(&self) -> IpType {
        self.address.ip
    }

    pub fn instance(&self) -> u32 {
        self.address.instance
    }

    pub fn index(&self) -> u32 {
        self.address.index
    }

    pub fn info(&self) -> IpInfo {
        self.info
    }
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
    fn amdgpu_query_hw_ip_count(dev: DevH, ip: u32, count: *mut u32) -> c_int;
    fn amdgpu_query_hw_ip_info(dev: DevH, ip: u32, instance: u32, info: *mut IpInfo) -> c_int;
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
    fn amdgpu_bo_wait_for_idle(bo: BoH, timeout_ns: u64, busy: *mut bool) -> c_int;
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
const VM_READ: u64 = 1 << 1;
const VM_RWX: u64 = VM_READ | (1 << 2) | (1 << 3);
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
    pending: RefCell<Vec<Rc<PendingSubmission>>>,
    teardown: Rc<Cell<bool>>,
    /// Hardware facts that cannot change while the device is open. Every draw looks its ring up
    /// again, and each of these queries is an ioctl (the device one reads clocks from the SMU).
    dev_info: std::cell::OnceCell<[u8; 448]>,
    ip_counts: RefCell<BTreeMap<u32, u32>>,
    ip_infos: RefCell<BTreeMap<(u32, u32), IpInfo>>,
    /// Wrappers of caller memory made by `wrap_user_anywhere`, most recently used last. Creating
    /// one validates and maps every page (several milliseconds for a 33 MiB frame), and a frame
    /// is drawn into many times, so the few most recent ones are kept.
    user_wraps: RefCell<Vec<Rc<BufferStorage>>>,
    /// While set, draws that support it leave their submission in `deferred` instead of
    /// waiting for it, so the caller can prepare its next draw while the GPU works.
    defer: Cell<bool>,
    deferred: RefCell<Vec<Deferred>>,
    /// One context for every deferred draw: the kernel runs a context's jobs in the order they
    /// were submitted, which is what makes later draws see earlier ones.
    ordered: RefCell<Option<Rc<ContextHandle>>>,
    /// Read-only guest pages mapped at their guest address by draws that are still deferred.
    /// Consecutive draws usually need the same pages with the same bytes, and one address can
    /// be mapped only once, so a later draw shares the mapping of an unfinished one.
    guest_pages: RefCell<Vec<(Rc<BufferStorage>, Vec<bool>)>>,
}

/// A submission whose completion has not been checked yet.
struct Deferred {
    job: Rc<PendingSubmission>,
    /// Receives `expected` from the GPU when the job's last packet has run.
    marker: Rc<BufferStorage>,
    expected: u32,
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
            pending: RefCell::default(),
            teardown: Rc::new(Cell::new(false)),
            dev_info: Default::default(),
            ip_counts: RefCell::default(),
            ip_infos: RefCell::default(),
            user_wraps: RefCell::default(),
            defer: Cell::new(false),
            deferred: RefCell::default(),
            ordered: RefCell::default(),
            guest_pages: RefCell::default(),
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
        let raw = match self.dev_info.get() {
            Some(raw) => *raw,
            None => {
                let mut raw = [0u8; 448];
                check(
                    unsafe {
                        amdgpu_query_info(self.dev, INFO_DEV_INFO, 448, raw.as_mut_ptr().cast())
                    },
                    "dev info",
                )?;
                *self.dev_info.get_or_init(|| raw)
            }
        };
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

    pub fn ip_count(&self, ip: IpType) -> Result<u32, String> {
        if let Some(&count) = self.ip_counts.borrow().get(&(ip as u32)) {
            return Ok(count);
        }
        let mut count = 0;
        check(
            unsafe { amdgpu_query_hw_ip_count(self.dev, ip as u32, &mut count) },
            "hardware IP count",
        )?;
        self.ip_counts.borrow_mut().insert(ip as u32, count);
        Ok(count)
    }

    pub fn ip_info(&self, ip: IpType, instance: u32) -> Result<IpInfo, String> {
        if let Some(&info) = self.ip_infos.borrow().get(&(ip as u32, instance)) {
            return Ok(info);
        }
        let mut info = IpInfo::default();
        check(
            unsafe { amdgpu_query_hw_ip_info(self.dev, ip as u32, instance, &mut info) },
            "hardware IP info",
        )?;
        self.ip_infos.borrow_mut().insert((ip as u32, instance), info);
        Ok(info)
    }

    pub fn first_ring(&self, ip: IpType) -> Result<Ring<'_>, String> {
        for instance in 0..self.ip_count(ip)? {
            let info = self.ip_info(ip, instance)?;
            if info.available_rings != 0 {
                let index = info.available_rings.trailing_zeros();
                return Ok(Ring {
                    device: self,
                    address: RingAddress {
                        ip,
                        instance,
                        index,
                    },
                    info,
                });
            }
        }
        Err(format!("no available {ip:?} ring"))
    }

    pub fn ring(&self, ip: IpType, instance: u32, index: u32) -> Result<Ring<'_>, String> {
        if instance >= self.ip_count(ip)? {
            return Err(format!("no {ip:?} instance {instance}"));
        }
        let info = self.ip_info(ip, instance)?;
        let mask = 1u32.checked_shl(index).unwrap_or(0);
        if info.available_rings & mask == 0 {
            return Err(format!("no available {ip:?} ring {instance}:{index}"));
        }
        Ok(Ring {
            device: self,
            address: RingAddress {
                ip,
                instance,
                index,
            },
            info,
        })
    }

    /// GB_ADDR_CONFIG as the kernel reports it. GFX10: NUM_PIPES (log2) in bits 2:0,
    /// PIPE_INTERLEAVE_SIZE 5:3, MAX_COMPRESSED_FRAGS 7:6, NUM_PKRS (log2) 10:8. The pipe and packer
    /// counts select the swizzle patterns of the pipe-dependent tile modes (the X and T modes).
    pub fn gb_addr_cfg(&self) -> Result<u32, String> {
        // struct amdgpu_gpu_info is 416 bytes with gb_addr_cfg at offset 96.
        let mut raw = [0u64; 64];
        check(
            unsafe { amdgpu_query_gpu_info(self.dev, raw.as_mut_ptr().cast()) },
            "gpu info",
        )?;
        Ok((raw[12] & 0xFFFF_FFFF) as u32)
    }

    /// A CPU-visible buffer mapped at a GPU virtual address, readable, writable and executable.
    pub fn alloc(&self, size: u64, domain: u32) -> Result<Buffer<'_>, String> {
        self.alloc_at(size, domain, None)
    }

    /// Like `alloc`, but `at` asks for an exact GPU virtual address (a PS5 guest address, so
    /// descriptors and pointers in guest memory work unchanged).
    pub fn alloc_at(&self, size: u64, domain: u32, at: Option<u64>) -> Result<Buffer<'_>, String> {
        self.alloc_at_with_contents(size, domain, at, &[], GpuAccess::ReadWriteExecute)
    }

    /// Allocates a mapped buffer with these initial bytes and zeros any page padding.
    pub fn alloc_initialized(&self, contents: &[u8], domain: u32) -> Result<Buffer<'_>, String> {
        self.alloc_with_contents(contents.len() as u64, domain, contents)
    }

    /// Initializes a mapped allocation with a data prefix and zeroed suffix.
    pub(crate) fn alloc_with_contents(
        &self,
        size: u64,
        domain: u32,
        contents: &[u8],
    ) -> Result<Buffer<'_>, String> {
        if contents.len() as u64 > size {
            return Err("initial buffer contents exceed the requested size".into());
        }
        self.alloc_at_with_contents(size, domain, None, contents, GpuAccess::ReadWriteExecute)
    }

    /// Allocates CPU-writable staging mapped at an exact GPU address for GPU reads only.
    pub(crate) fn alloc_gpu_read_only_at(&self, size: u64, at: u64) -> Result<Buffer<'_>, String> {
        self.alloc_at_with_contents(size, DOMAIN_GTT, Some(at), &[], GpuAccess::ReadOnly)
    }

    /// Like `alloc_gpu_read_only_at` with `contents` uploaded, for deferred draws: if an
    /// unfinished draw already mapped exactly these pages with the same bytes, its mapping is
    /// returned. Fails if the pages are mapped with other bytes; the caller settles and retries.
    ///
    /// `uploads` are the captured byte runs as (offset in the mapping, bytes). Draws of one
    /// submission capture the same guest memory, but each only the runs it reads; a later draw
    /// adds its runs to the shared mapping where the earlier ones captured nothing, which no
    /// unfinished draw reads, and must agree with them where they did.
    pub(crate) fn guest_pages_at(
        &self,
        at: u64,
        size: u64,
        uploads: &[(usize, &[u8])],
    ) -> Result<Buffer<'_>, String> {
        self.collect_completed()?;
        let mut pages = self.guest_pages.borrow_mut();
        // Only this list still holds the mappings of retired draws: give their addresses back.
        pages.retain(|(storage, _)| Rc::strong_count(storage) > 1);
        if let Some((storage, captured)) = pages
            .iter_mut()
            .find(|(storage, _)| storage.region.va == at && storage.region.size == size)
        {
            // The mapping is CPU-visible for its whole life.
            let mapped = unsafe { std::slice::from_raw_parts_mut(storage.cpu, size as usize) };
            let agrees = uploads.iter().all(|&(offset, bytes)| {
                bytes
                    .iter()
                    .zip(&mapped[offset..offset + bytes.len()])
                    .zip(&captured[offset..offset + bytes.len()])
                    .all(|((new, old), &captured)| !captured || new == old)
            });
            if !agrees {
                return Err(format!(
                    "guest pages at {at:#x} are mapped with other contents by an unfinished draw"
                ));
            }
            for &(offset, bytes) in uploads {
                mapped[offset..offset + bytes.len()].copy_from_slice(bytes);
                captured[offset..offset + bytes.len()].fill(true);
            }
            return Ok(Buffer {
                device: self,
                storage: storage.clone(),
            });
        }
        let mut buffer =
            self.alloc_at_with_contents(size, DOMAIN_GTT, Some(at), &[], GpuAccess::ReadOnly)?;
        let mut captured = vec![false; size as usize];
        let mapped = buffer.try_bytes()?;
        for &(offset, bytes) in uploads {
            mapped[offset..offset + bytes.len()].copy_from_slice(bytes);
            captured[offset..offset + bytes.len()].fill(true);
        }
        Rc::get_mut(&mut buffer.storage)
            .expect("a new mapping has one owner")
            .kept = true;
        pages.push((buffer.storage.clone(), captured));
        Ok(buffer)
    }

    /// Uploads RDNA shader instructions with space for the instruction prefetcher.
    pub(crate) fn alloc_shader(&self, code: &[u32]) -> Result<Buffer<'_>, String> {
        const PREFETCH_PADDING_DWORDS: u64 = 64;
        const S_CODE_END: u32 = 0xbf9f_0000;
        if code.is_empty() {
            return Err("cannot upload an empty AMD shader".into());
        }
        let bytes = (code.len() as u64)
            .checked_add(PREFETCH_PADDING_DWORDS)
            .and_then(|dwords| dwords.checked_mul(4))
            .ok_or("AMD shader and prefetch padding exceed address space")?;
        let mut buffer = self.alloc(bytes, DOMAIN_GTT)?;
        let (program, padding) = buffer.try_dwords()?.split_at_mut(code.len());
        program.copy_from_slice(code);
        padding.fill(S_CODE_END);
        Ok(buffer)
    }

    fn alloc_at_with_contents(
        &self,
        size: u64,
        domain: u32,
        at: Option<u64>,
        contents: &[u8],
        gpu_access: GpuAccess,
    ) -> Result<Buffer<'_>, String> {
        self.collect_completed()?;
        let size = page_size(size)?;
        let mut storage = BufferStorage::allocate(self, size, domain)?;
        storage.reserve(at)?;
        storage.map_gpu(gpu_access)?;
        storage.map_cpu(contents)?;
        storage.finish(self)
    }

    /// Reserves a sparse GPU virtual address range. Reads of its uncommitted pages yield zero
    /// and writes are discarded. Each placed buffer keeps its reservation alive.
    pub fn sparse(&self, start: u64, size: u64) -> Result<Sparse<'_>, String> {
        self.collect_completed()?;
        if size == 0 || !start.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) {
            return Err("sparse range must be nonempty and page aligned".into());
        }
        let end = start
            .checked_add(size)
            .ok_or("sparse address range overflows")?;
        // libdrm manages addresses below 4 GiB separately.
        const SPLIT: u64 = 1 << 32;
        let mut storage = SparseStorage {
            dev: self.dev,
            teardown: self.teardown.clone(),
            start,
            end,
            parts: Vec::new(),
            active: RefCell::default(),
        };
        if start < SPLIT {
            storage.reserve(start, end.min(SPLIT) - start, 1)?; // AMDGPU_VA_RANGE_32_BIT
        }
        if end > SPLIT {
            let lo = start.max(SPLIT);
            storage.reserve(lo, end - lo, 0)?;
        }
        Ok(Sparse {
            dev: self,
            storage: Rc::new(storage),
            start,
            size,
        })
    }

    /// Wraps page-aligned process memory as a buffer at GPU virtual address `at`.
    ///
    /// # Safety
    /// The caller must keep the memory mapped, unmoved, and free of other CPU accesses while the
    /// buffer or a GPU submission owns it. After a timed-out submission the caller must confirm
    /// completion before reclaiming the memory, even if it already dropped the buffer wrapper.
    pub unsafe fn wrap_user(&self, ptr: *mut u8, size: u64, at: u64) -> Result<Buffer<'_>, String> {
        unsafe { self.wrap_user_at(ptr, size, Some(at)) }
    }

    /// Like `wrap_user`, but lets the allocator choose the GPU virtual address. The GPU then
    /// reads and writes the caller's pages directly, so no upload or readback copy is needed.
    ///
    /// # Safety
    /// Same contract as `wrap_user`.
    ///
    /// The wrapper is kept for later calls with the same memory. The kernel looks the pages up
    /// again on every submission, so a kept wrapper follows the memory if it is remapped, and a
    /// submission fails cleanly if it is gone.
    pub unsafe fn wrap_user_anywhere(&self, ptr: *mut u8, size: u64) -> Result<Buffer<'_>, String> {
        const KEPT: usize = 6;
        self.collect_completed()?;
        let mut kept = self.user_wraps.borrow_mut();
        if let Some(at) = kept
            .iter()
            .position(|wrap| wrap.cpu == ptr && wrap.region.size == size)
        {
            let storage = kept.remove(at);
            kept.push(storage.clone());
            return Ok(Buffer {
                device: self,
                storage,
            });
        }
        // Drop wrappers that overlap the new one: their memory was freed and laid out again.
        kept.retain(|wrap| {
            let (start, end) = (wrap.cpu.addr(), wrap.cpu.addr() + wrap.region.size as usize);
            end <= ptr.addr() || start >= ptr.addr() + size as usize
        });
        if kept.len() >= KEPT {
            kept.remove(0);
        }
        drop(kept);
        let mut buffer = unsafe { self.wrap_user_at(ptr, size, None) }?;
        Rc::get_mut(&mut buffer.storage)
            .expect("a new wrapper has one owner")
            .kept = true;
        self.user_wraps.borrow_mut().push(buffer.storage.clone());
        Ok(buffer)
    }

    unsafe fn wrap_user_at(
        &self,
        ptr: *mut u8,
        size: u64,
        at: Option<u64>,
    ) -> Result<Buffer<'_>, String> {
        self.collect_completed()?;
        if page_size(size)? != size || ptr.is_null() || !ptr.addr().is_multiple_of(PAGE as usize) {
            return Err("user buffer must have a page-aligned pointer and size".into());
        }
        let mut bo = null_mut();
        check(
            unsafe { amdgpu_create_bo_from_user_mem(self.dev, ptr.cast(), size, &mut bo) },
            "userptr bo",
        )?;
        let mut storage = BufferStorage::new(self, bo, size);
        storage.cpu = ptr;
        storage.reserve(at)?;
        storage.map_gpu(GpuAccess::ReadWriteExecute)?;
        storage.finish(self)
    }

    /// Whether supporting draws currently leave their completion to `settle`.
    pub fn defers(&self) -> bool {
        self.defer.get()
    }

    /// Turns deferral on or off; returns the previous setting. Turning it off does not wait:
    /// call `settle` before the CPU touches anything a deferred draw reads or writes.
    pub fn set_defer(&self, defer: bool) -> bool {
        self.defer.replace(defer)
    }

    pub fn has_deferred(&self) -> bool {
        !self.deferred.borrow().is_empty()
    }

    /// How many draws await `settle`.
    pub fn deferred_count(&self) -> usize {
        self.deferred.borrow().len()
    }

    /// Whether an unfinished submission still uses caller memory that overlaps `bytes`. With
    /// `besides_exact`, a wrapper of exactly `bytes` does not count: binding it again reuses that
    /// wrapper, which only the GPU reads.
    pub fn user_memory_in_flight(&self, bytes: &[u8], besides_exact: bool) -> Result<bool, String> {
        self.collect_completed()?;
        let (start, end) = (bytes.as_ptr().addr(), bytes.as_ptr().addr() + bytes.len());
        Ok(self.user_wraps.borrow().iter().any(|wrap| {
            let (from, to) = (wrap.cpu.addr(), wrap.cpu.addr() + wrap.region.size as usize);
            Rc::strong_count(wrap) > 1
                && from < end
                && start < to
                && !(besides_exact && from == start && to == end)
        }))
    }

    /// The context shared by deferred draws.
    pub fn ordered_context(&self) -> Result<Context<'_>, String> {
        if let Some(handle) = &*self.ordered.borrow() {
            return Ok(Context {
                dev: self,
                handle: handle.clone(),
            });
        }
        let context = self.context()?;
        *self.ordered.borrow_mut() = Some(context.handle.clone());
        Ok(context)
    }

    /// Waits for every deferred draw and checks each the way a waiting draw checks itself:
    /// fence signaled, end marker written, context not reset. Reports the first failure after
    /// waiting for all of them, so no draw is left running when this returns `Ok`.
    pub fn settle(&self, timeout: Duration) -> Result<(), String> {
        let timeout_ns = fence_timeout_ns(timeout)?;
        let deferred = std::mem::take(&mut *self.deferred.borrow_mut());
        if !deferred.is_empty() {
            crate::trace::event("settle", &format!("\"draws\":{}", deferred.len()));
        }
        let mut failure = None;
        for Deferred {
            job,
            marker,
            expected,
        } in deferred
        {
            let outcome = job.wait_ns(timeout_ns).and_then(|wait| {
                let mut flags = 0;
                check(
                    unsafe { amdgpu_cs_query_reset_state2(job._context.ctx, &mut flags) },
                    "context reset state",
                )?;
                // The marker is CPU-mapped for the buffer's whole life and the job has retired.
                let written = unsafe { marker.cpu.cast::<u32>().read_volatile() };
                match wait {
                    Wait::Done(_) if flags == 0 && written == expected => Ok(()),
                    _ => Err(format!(
                        "deferred draw did not complete cleanly ({wait:?}, reset flags {flags:#x}, marker {written:#x})"
                    )),
                }
            });
            if let Err(error) = outcome {
                failure.get_or_insert(error);
            }
        }
        let retired = self.collect_completed();
        self.guest_pages.borrow_mut().clear();
        if let Some(error) = failure {
            // A context that saw a reset rejects every later submission.
            self.ordered.borrow_mut().take();
            return Err(error);
        }
        retired.map(|_| ())
    }

    pub fn context(&self) -> Result<Context<'_>, String> {
        let mut ctx = null_mut();
        check(
            unsafe { amdgpu_cs_ctx_create(self.dev, &mut ctx) },
            "ctx create",
        )?;
        Ok(Context {
            dev: self,
            handle: Rc::new(ContextHandle {
                ctx,
                teardown: self.teardown.clone(),
            }),
        })
    }

    /// Retires all currently completed submissions. A failed fence query keeps the job's resources
    /// pinned until completion is established, and the error remains visible to the caller.
    pub fn collect_completed(&self) -> Result<usize, String> {
        self.retire(Duration::ZERO)
    }

    /// Waits up to a total deadline for all submissions owned by this device.
    /// Returns false if work is still pending. Pending allocations remain pinned on errors.
    pub fn drain(&self, timeout: Duration) -> Result<bool, String> {
        fence_timeout_ns(timeout)?;
        self.retire(timeout)?;
        Ok(self.pending.borrow().is_empty())
    }

    fn retire(&self, timeout: Duration) -> Result<usize, String> {
        let start = Instant::now();
        let mut pending = self.pending.borrow_mut();
        let before = pending.len();
        let mut error = None;
        pending.retain(|job| {
            let remaining = timeout.saturating_sub(start.elapsed());
            if let Err(e) = job.wait_ns(remaining.as_nanos() as u64) {
                error.get_or_insert(e);
            }
            !job.is_finished()
        });
        error.map_or(Ok(before - pending.len()), Err)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.deferred.get_mut().clear();
        let _ = self.drain(Duration::from_secs(2));
        if self.pending.get_mut().is_empty() {
            self.guest_pages.get_mut().clear();
            self.user_wraps.get_mut().clear();
        } else {
            // If libdrm cannot confirm completion, do not unmap or reuse live ranges. Leave
            // those allocations to DRM file teardown instead of issuing per-buffer VA changes.
            self.teardown.set(true);
            self.pending.get_mut().clear();
            self.guest_pages.get_mut().clear();
            self.user_wraps.get_mut().clear();
        }
        self.ordered.get_mut().take();
        unsafe { amdgpu_device_deinitialize(self.dev) };
    }
}

const PAGE: u64 = 4096;

fn page_size(size: u64) -> Result<u64, String> {
    let aligned = size
        .checked_next_multiple_of(PAGE)
        .ok_or("buffer size overflows")?;
    if aligned == 0 || aligned > isize::MAX as u64 {
        return Err("buffer size cannot be mapped as a CPU slice".into());
    }
    Ok(aligned)
}

/// A sparse stretch of GPU address space. Placed BOs also own their reservation.
pub struct Sparse<'d> {
    dev: &'d Device,
    storage: Rc<SparseStorage>,
    pub start: u64,
    pub size: u64,
}

struct SparseStorage {
    dev: DevH,
    teardown: Rc<Cell<bool>>,
    start: u64,
    end: u64,
    parts: Vec<(VaH, u64, u64, bool)>,
    active: RefCell<BTreeMap<u64, u64>>,
}

impl SparseStorage {
    fn reserve(&mut self, start: u64, size: u64, flags: u64) -> Result<(), String> {
        let (mut va, mut handle) = (0, null_mut());
        check(
            unsafe {
                amdgpu_va_range_alloc(self.dev, 0, size, PAGE, start, &mut va, &mut handle, flags)
            },
            "sparse VA alloc",
        )?;
        self.parts.push((handle, va, size, false));
        if va != start {
            return Err(format!(
                "sparse VA {start:#x}+{size:#x} allocated at {va:#x}"
            ));
        }
        check(
            unsafe { amdgpu_bo_va_op_raw(self.dev, null_mut(), 0, size, start, VM_PRT, VA_OP_MAP) },
            "sparse map",
        )?;
        self.parts.last_mut().unwrap().3 = true;
        Ok(())
    }
}

impl<'d> Sparse<'d> {
    /// Places a non-overlapping buffer. Uncommitted sparse pages are restored after the final
    /// owner releases the buffer, including any in-flight GPU submission.
    pub fn alloc(&self, va: u64, size: u64, domain: u32) -> Result<Buffer<'d>, String> {
        self.dev.collect_completed()?;
        let size = page_size(size)?;
        let end = va
            .checked_add(size)
            .ok_or("sparse buffer address overflows")?;
        let reservation = &self.storage;
        if va < reservation.start || end > reservation.end || !va.is_multiple_of(PAGE) {
            return Err(format!("{va:#x}+{size:#x} is outside the sparse range"));
        }
        if reservation
            .active
            .borrow()
            .range(..end)
            .next_back()
            .is_some_and(|(_, &end)| end > va)
        {
            return Err(format!("{va:#x}+{size:#x} overlaps a live sparse buffer"));
        }

        let mut storage = BufferStorage::allocate(self.dev, size, domain)?;
        storage.region.va = va;
        storage.sparse = Some(reservation.clone());
        storage.map_gpu(GpuAccess::ReadWriteExecute)?;
        reservation.active.borrow_mut().insert(va, end);
        storage.map_cpu(&[])?;
        storage.finish(self.dev)
    }
}

impl Drop for SparseStorage {
    fn drop(&mut self) {
        if self.teardown.get() {
            return;
        }
        for &(handle, lo, len, mapped) in &self.parts {
            unsafe {
                if mapped {
                    amdgpu_bo_va_op_raw(self.dev, null_mut(), 0, len, lo, 0, VA_OP_CLEAR);
                }
                amdgpu_va_range_free(handle);
            }
        }
    }
}

/// Read-only allocation bounds exposed by a buffer.
pub struct BufferRegion {
    pub va: u64,
    pub size: u64,
}

pub struct Buffer<'d> {
    device: &'d Device,
    storage: Rc<BufferStorage>,
}

// Existing field reads (`buffer.va` and `buffer.size`) still work without allowing callers to
// change the address or length used by the allocator and CPU slices.
impl Deref for Buffer<'_> {
    type Target = BufferRegion;

    fn deref(&self) -> &BufferRegion {
        &self.storage.region
    }
}

#[derive(Clone, Copy)]
enum GpuAccess {
    ReadOnly,
    ReadWriteExecute,
}

struct BufferStorage {
    dev: DevH,
    teardown: Rc<Cell<bool>>,
    bo: BoH,
    reservation: VaH,
    sparse: Option<Rc<SparseStorage>>,
    region: BufferRegion,
    gpu_mapping: Option<GpuAccess>,
    cpu: *mut u8,
    cpu_mapped: bool,
    kms: u32,
    /// Also held by one of the device's lists: kept user-memory wrappers, or guest pages shared
    /// by deferred draws.
    kept: bool,
}

impl BufferStorage {
    fn new(device: &Device, bo: BoH, size: u64) -> Self {
        Self {
            dev: device.dev,
            teardown: device.teardown.clone(),
            bo,
            reservation: null_mut(),
            sparse: None,
            region: BufferRegion { va: 0, size },
            gpu_mapping: None,
            cpu: null_mut(),
            cpu_mapped: false,
            kms: 0,
            kept: false,
        }
    }

    fn allocate(device: &Device, size: u64, domain: u32) -> Result<Self, String> {
        let mut request = BoAllocRequest {
            alloc_size: size,
            phys_alignment: PAGE,
            preferred_heap: domain,
            flags: CREATE_CPU_ACCESS,
        };
        let mut bo = null_mut();
        check(
            unsafe { amdgpu_bo_alloc(device.dev, &mut request, &mut bo) },
            "bo alloc",
        )?;
        Ok(Self::new(device, bo, size))
    }

    fn reserve(&mut self, at: Option<u64>) -> Result<(), String> {
        if at.is_some_and(|va| {
            !va.is_multiple_of(PAGE) || va.checked_add(self.region.size).is_none()
        }) {
            return Err("fixed buffer address is unaligned or overflows".into());
        }
        check(
            unsafe {
                amdgpu_va_range_alloc(
                    self.dev,
                    0,
                    self.region.size,
                    if at.is_some() { PAGE } else { 1 << 16 },
                    at.unwrap_or(0),
                    &mut self.region.va,
                    &mut self.reservation,
                    0,
                )
            },
            "buffer VA alloc",
        )?;
        if at.is_some_and(|a| a != self.region.va) {
            return Err(format!(
                "VA alloc at {at:#x?} returned {:#x}",
                self.region.va
            ));
        }
        Ok(())
    }

    fn map_gpu(&mut self, access: GpuAccess) -> Result<(), String> {
        let BufferRegion { va, size } = self.region;
        let flags = match access {
            GpuAccess::ReadOnly => VM_READ,
            GpuAccess::ReadWriteExecute => VM_RWX,
        };
        let result = unsafe {
            match (&self.sparse, access) {
                (Some(_), _) => {
                    amdgpu_bo_va_op_raw(self.dev, self.bo, 0, size, va, flags, VA_OP_REPLACE)
                }
                // The convenience operation always grants write and execute permission.
                (None, GpuAccess::ReadOnly) => {
                    amdgpu_bo_va_op_raw(self.dev, self.bo, 0, size, va, flags, VA_OP_MAP)
                }
                (None, GpuAccess::ReadWriteExecute) => {
                    amdgpu_bo_va_op(self.bo, 0, size, va, flags, VA_OP_MAP)
                }
            }
        };
        check(result, "buffer VA map")?;
        self.gpu_mapping = Some(access);
        Ok(())
    }

    fn map_cpu(&mut self, contents: &[u8]) -> Result<(), String> {
        let size = self.region.size as usize;
        if contents.len() > size {
            return Err("initial buffer contents exceed its allocation".into());
        }
        let mut cpu = null_mut();
        check(unsafe { amdgpu_bo_cpu_map(self.bo, &mut cpu) }, "cpu map")?;
        self.cpu_mapped = true;
        self.cpu = cpu.cast();
        if self.cpu.is_null() || !self.cpu.addr().is_multiple_of(align_of::<u32>()) {
            return Err("driver returned an invalid CPU buffer mapping".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(contents.as_ptr(), self.cpu, contents.len());
            std::ptr::write_bytes(self.cpu.add(contents.len()), 0, size - contents.len());
        }
        Ok(())
    }

    fn finish(mut self, device: &Device) -> Result<Buffer<'_>, String> {
        check(
            unsafe { amdgpu_bo_export(self.bo, 1, &mut self.kms) },
            "bo export",
        )?;
        Ok(Buffer {
            device,
            storage: Rc::new(self),
        })
    }
}

impl Drop for BufferStorage {
    fn drop(&mut self) {
        if self.cpu_mapped {
            // Removing the CPU view does not change the GPU VA or its backing storage.
            unsafe { amdgpu_bo_cpu_unmap(self.bo) };
        }
        if self.teardown.get() {
            return;
        }
        let BufferRegion { va, size } = self.region;
        unsafe {
            if let Some(access) = self.gpu_mapping {
                match (&self.sparse, access) {
                    (Some(sparse), _) => {
                        amdgpu_bo_va_op_raw(
                            self.dev,
                            null_mut(),
                            0,
                            size,
                            va,
                            VM_PRT,
                            VA_OP_REPLACE,
                        );
                        sparse.active.borrow_mut().remove(&va);
                    }
                    (None, GpuAccess::ReadOnly) => {
                        amdgpu_bo_va_op_raw(self.dev, self.bo, 0, size, va, 0, VA_OP_UNMAP);
                    }
                    (None, GpuAccess::ReadWriteExecute) => {
                        amdgpu_bo_va_op(self.bo, 0, size, va, 0, VA_OP_UNMAP);
                    }
                }
            }
            if !self.reservation.is_null() {
                amdgpu_va_range_free(self.reservation);
            }
            amdgpu_bo_free(self.bo);
        }
    }
}

impl Buffer<'_> {
    fn require_cpu_access(&self) -> Result<(), String> {
        let owners = 1 + usize::from(self.storage.kept);
        if Rc::strong_count(&self.storage) != owners {
            self.device.collect_completed()?;
            if Rc::strong_count(&self.storage) != owners {
                return Err(format!(
                    "GPU submission still owns buffer at {:#x}",
                    self.va
                ));
            }
        }
        Ok(())
    }

    /// True for a kept wrapper of caller memory while draws leave their completion to
    /// `Device::settle`: the GPU may still be writing it, and the caller reads it after settling.
    pub fn deferred(&self) -> bool {
        self.storage.kept && self.device.defers()
    }

    /// True while a submission that has not retired uses this buffer.
    pub fn in_flight(&self) -> Result<bool, String> {
        self.device.collect_completed()?;
        Ok(Rc::strong_count(&self.storage) != 1 + usize::from(self.storage.kept))
    }

    /// The address of the CPU view, for callers that must tell wrapped user memory from a copy.
    pub fn cpu_address(&self) -> usize {
        self.storage.cpu.addr()
    }

    pub fn try_bytes(&mut self) -> Result<&mut [u8], String> {
        self.require_cpu_access()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.storage.cpu, self.size as usize) })
    }

    pub fn bytes(&mut self) -> &mut [u8] {
        self.try_bytes().expect("buffer unavailable for CPU access")
    }

    pub fn try_dwords(&mut self) -> Result<&mut [u32], String> {
        self.require_cpu_access()?;
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.storage.cpu.cast(), self.size as usize / 4)
        })
    }

    pub fn dwords(&mut self) -> &mut [u32] {
        self.try_dwords()
            .expect("buffer unavailable for CPU access")
    }

    pub fn write(&mut self, offset: usize, data: &[u8]) {
        self.bytes()[offset..offset + data.len()].copy_from_slice(data);
    }
}

pub struct Context<'d> {
    dev: &'d Device,
    handle: Rc<ContextHandle>,
}

struct ContextHandle {
    ctx: CtxH,
    teardown: Rc<Cell<bool>>,
}

impl Drop for ContextHandle {
    fn drop(&mut self) {
        if !self.teardown.get() {
            unsafe { amdgpu_cs_ctx_free(self.ctx) };
        }
    }
}

#[derive(Debug)]
pub enum Wait {
    Done(Duration),
    TimedOut,
}

struct PendingSubmission {
    _context: Rc<ContextHandle>,
    fence: CsFence,
    started: Instant,
    frame_id: u64,
    state: RefCell<SubmissionState>,
}

enum SubmissionState {
    InFlight(Vec<Rc<BufferStorage>>),
    Finished(Result<Duration, String>),
}

impl PendingSubmission {
    fn wait_ns(&self, timeout_ns: u64) -> Result<Wait, String> {
        if let SubmissionState::Finished(result) = &*self.state.borrow() {
            return result.clone().map(Wait::Done);
        }
        let mut fence = self.fence;
        let mut expired = 0;
        let result = check(
            unsafe { amdgpu_cs_query_fence_status(&mut fence, timeout_ns, 0, &mut expired) },
            "fence wait",
        );
        if result.is_ok() && expired == 0 {
            crate::trace::event_for_frame(
                self.frame_id,
                "fence_wait_timeout",
                &format!(
                    "\"ring_ip\":{},\"ring_instance\":{},\"ring_index\":{},\"fence_seq\":{},\"timeout_ns\":{},\"elapsed_ns\":{}",
                    self.fence.ip_type,
                    self.fence.ip_instance,
                    self.fence.ring,
                    self.fence.fence,
                    timeout_ns,
                    self.started.elapsed().as_nanos()
                ),
            );
        }
        self.observe_fence(result.map(|()| expired != 0), || self.buffers_idle())
    }

    fn observe_fence(
        &self,
        signaled: Result<bool, String>,
        buffers_idle: impl FnOnce() -> bool,
    ) -> Result<Wait, String> {
        match signaled {
            Ok(false) => Ok(Wait::TimedOut),
            Ok(true) => {
                let elapsed = self.started.elapsed();
                *self.state.borrow_mut() = SubmissionState::Finished(Ok(elapsed));
                crate::trace::event_for_frame(
                    self.frame_id,
                    "fence_complete",
                    &format!(
                        "\"ring_ip\":{},\"ring_instance\":{},\"ring_index\":{},\"fence_seq\":{},\"elapsed_ns\":{}",
                        self.fence.ip_type,
                        self.fence.ip_instance,
                        self.fence.ring,
                        self.fence.fence,
                        elapsed.as_nanos()
                    ),
                );
                Ok(Wait::Done(elapsed))
            }
            Err(error) => {
                // WAIT_CS also fails if a completed job failed. Check the BOs independently
                // before releasing ownership, and retain the original failure for this fence.
                if buffers_idle() {
                    *self.state.borrow_mut() = SubmissionState::Finished(Err(error.clone()));
                }
                Err(error)
            }
        }
    }

    fn is_finished(&self) -> bool {
        matches!(*self.state.borrow(), SubmissionState::Finished(_))
    }

    fn buffers_idle(&self) -> bool {
        let state = self.state.borrow();
        let SubmissionState::InFlight(buffers) = &*state else {
            return true;
        };
        buffers.iter().all(|buffer| {
            let mut busy = true;
            let result = unsafe { amdgpu_bo_wait_for_idle(buffer.bo, 0, &mut busy) };
            result == 0 && !busy
        })
    }
}

/// An owned handle to a submission. Dropping the handle or timing out leaves the job's
/// context and buffers owned by the device until their completion can be confirmed.
pub struct Submission<'d> {
    device: &'d Device,
    pending: Rc<PendingSubmission>,
}

impl Submission<'_> {
    pub fn wait(&self, timeout: Duration) -> Result<Wait, String> {
        let result = self.pending.wait_ns(fence_timeout_ns(timeout)?);
        if self.pending.is_finished() {
            self.device
                .pending
                .borrow_mut()
                .retain(|job| !Rc::ptr_eq(job, &self.pending));
        }
        result
    }
}

fn fence_timeout_ns(timeout: Duration) -> Result<u64, String> {
    u64::try_from(timeout.as_nanos()).map_err(|_| "fence timeout is too large".into())
}

impl<'d> Context<'d> {
    /// Submits one indirect buffer to the first compute ring and waits up to `timeout`.
    pub fn submit_and_wait(
        &self,
        ib: &Buffer,
        ib_dwords: usize,
        bos: &[&Buffer],
        timeout: Duration,
    ) -> Result<Wait, String> {
        fence_timeout_ns(timeout)?;
        let ring = RingAddress {
            ip: IpType::Compute,
            instance: 0,
            index: 0,
        };
        self.submit(ring, ib, ib_byte_length(ib_dwords, ib.size)?, bos)?
            .wait(timeout)
    }

    /// Submits one indirect buffer on the given ring and waits for its fence.
    /// A timeout does not cancel GPU work.
    pub fn submit_on_and_wait(
        &self,
        ring: &Ring<'_>,
        ib: &Buffer,
        ib_dwords: usize,
        bos: &[&Buffer],
        timeout: Duration,
    ) -> Result<Wait, String> {
        fence_timeout_ns(timeout)?;
        // Preserve the legacy synchronous PM4 path and its caller-supplied resource list.
        unsafe { self.submit_on(ring, ib, ib_dwords, bos) }?.wait(timeout)
    }

    /// Submits on a kernel-advertised ring and returns an owned fence.
    /// A buffer may be resubmitted after its preceding job retires.
    ///
    /// # Safety
    /// The packets and register state must be valid for the ring and GPU. `bos` must contain
    /// every buffer accessible to the GPU during execution, including all indirect buffers.
    /// The caller must keep any other referenced VA reservations valid until the fence retires.
    pub unsafe fn submit_on(
        &self,
        ring: &Ring<'_>,
        ib: &Buffer,
        ib_dwords: usize,
        bos: &[&Buffer],
    ) -> Result<Submission<'d>, String> {
        if !std::ptr::eq(self.dev, ring.device) {
            return Err("submission ring belongs to another device".into());
        }
        if !bos.iter().any(|bo| std::ptr::eq(*bo, ib)) {
            return Err("IB buffer is missing from the submission buffer list".into());
        }
        let ib_bytes = ib_byte_length(ib_dwords, ib.size)?;
        let info = ring.info;
        if info.ib_start_alignment == 0 || !ib.va.is_multiple_of(u64::from(info.ib_start_alignment))
        {
            return Err(format!(
                "IB address {:#x} requires {}-byte alignment",
                ib.va, info.ib_start_alignment
            ));
        }
        if info.ib_size_alignment == 0 || !ib_bytes.is_multiple_of(info.ib_size_alignment) {
            return Err(format!(
                "IB size {ib_bytes} requires {}-byte alignment",
                info.ib_size_alignment
            ));
        }
        self.submit(ring.address, ib, ib_bytes, bos)
    }

    fn submit(
        &self,
        ring: RingAddress,
        ib: &Buffer,
        ib_bytes: u32,
        bos: &[&Buffer],
    ) -> Result<Submission<'d>, String> {
        self.dev.collect_completed()?;
        let mut handles = BTreeSet::new();
        let mut mappings = BTreeSet::new();
        let mut entries = Vec::new();
        let mut retained = Vec::new();
        // Include the IB if the caller of the legacy API did not declare it.
        for buffer in std::iter::once(ib).chain(bos.iter().copied()) {
            if !std::ptr::eq(self.dev, buffer.device) {
                return Err("submission buffer belongs to another device".into());
            }
            if handles.insert(buffer.storage.kms) {
                entries.push(BoListEntry {
                    bo_handle: buffer.storage.kms,
                    bo_priority: 0,
                });
            }
            if mappings.insert(Rc::as_ptr(&buffer.storage)) {
                // A kept wrapper of caller memory may still be in flight: deferred draws into
                // the same image follow each other without waiting.
                if !(buffer.storage.kept && self.dev.defers()) {
                    buffer.require_cpu_access()?;
                }
                retained.push(buffer.storage.clone());
            }
        }
        let bo_count = u32::try_from(entries.len()).map_err(|_| "too many submission buffers")?;
        let mut list = 0;
        check(
            unsafe {
                amdgpu_bo_list_create_raw(self.dev.dev, bo_count, entries.as_ptr(), &mut list)
            },
            "bo list",
        )?;
        let ibc = CsChunkIb {
            _pad: 0,
            flags: 0,
            va_start: ib.va,
            ib_bytes,
            ip_type: ring.ip as u32,
            ip_instance: ring.instance,
            ring: ring.index,
        };
        let mut chunk = CsChunk {
            chunk_id: CHUNK_ID_IB,
            length_dw: 8,
            chunk_data: &ibc as *const _ as u64,
        };
        let mut seq = 0;
        let started = Instant::now();
        let ctx = self.handle.ctx;
        let r = unsafe { amdgpu_cs_submit_raw2(self.dev.dev, ctx, list, 1, &mut chunk, &mut seq) };
        unsafe { amdgpu_bo_list_destroy_raw(self.dev.dev, list) };
        check(r, "cs submit")?;
        let pending = Rc::new(PendingSubmission {
            _context: self.handle.clone(),
            fence: CsFence {
                context: ctx,
                ip_type: ring.ip as u32,
                ip_instance: ring.instance,
                ring: ring.index,
                fence: seq,
            },
            started,
            frame_id: crate::trace::frame(),
            state: RefCell::new(SubmissionState::InFlight(retained)),
        });
        crate::trace::event_for_frame(
            pending.frame_id,
            "pm4_submit",
            &format!(
                "\"ring_ip\":{},\"ring_instance\":{},\"ring_index\":{},\"fence_seq\":{},\"ib_bytes\":{}",
                ring.ip as u32, ring.instance, ring.index, seq, ib_bytes
            ),
        );
        self.dev.pending.borrow_mut().push(pending.clone());
        Ok(Submission {
            device: self.dev,
            pending,
        })
    }

    /// Kernel reset flags for this context (AMDGPU_CTX_QUERY2_FLAGS_*); nonzero after a hang.
    pub fn reset_flags(&self) -> u64 {
        self.query_reset_flags().unwrap_or(0)
    }

    /// Submits like `submit_on` and leaves the completion checks to `Device::settle`.
    /// `marker` must be a buffer of the submission that the stream's last packet sets to
    /// `expected`.
    ///
    /// # Safety
    /// Same contract as `submit_on`. In addition, everything the submission reads or writes,
    /// caller memory wrapped as buffers included, must stay valid and untouched by the CPU
    /// until `settle` returns.
    pub unsafe fn submit_on_deferred(
        &self,
        ring: &Ring<'_>,
        ib: &Buffer,
        ib_dwords: usize,
        bos: &[&Buffer],
        marker: &Buffer,
        expected: u32,
    ) -> Result<(), String> {
        if marker.storage.cpu.is_null() || marker.size < 4 {
            return Err("deferred submission needs a CPU-visible marker".into());
        }
        let submission = unsafe { self.submit_on(ring, ib, ib_dwords, bos) }?;
        self.dev.deferred.borrow_mut().push(Deferred {
            job: submission.pending.clone(),
            marker: marker.storage.clone(),
            expected,
        });
        Ok(())
    }

    pub fn query_reset_flags(&self) -> Result<u64, String> {
        let mut f = 0;
        check(
            unsafe { amdgpu_cs_query_reset_state2(self.handle.ctx, &mut f) },
            "context reset state",
        )?;
        Ok(f)
    }
}

fn ib_byte_length(dwords: usize, bo_size: u64) -> Result<u32, String> {
    let bytes = dwords
        .checked_mul(size_of::<u32>())
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("IB size exceeds the kernel's size field")?;
    if bytes == 0 || u64::from(bytes) > bo_size {
        return Err(format!(
            "IB size {bytes} is outside its {bo_size}-byte buffer"
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Weak;

    // Exercise ownership transitions without issuing libdrm calls.
    fn pending_job() -> (PendingSubmission, Weak<BufferStorage>) {
        let teardown = Rc::new(Cell::new(true));
        let storage = Rc::new(BufferStorage {
            dev: null_mut(),
            teardown: teardown.clone(),
            bo: null_mut(),
            reservation: null_mut(),
            sparse: None,
            region: BufferRegion {
                va: 4096,
                size: PAGE,
            },
            gpu_mapping: None,
            cpu: null_mut(),
            cpu_mapped: false,
            kms: 0,
            kept: false,
        });
        let weak = Rc::downgrade(&storage);
        let job = PendingSubmission {
            _context: Rc::new(ContextHandle {
                ctx: null_mut(),
                teardown,
            }),
            fence: CsFence {
                context: null_mut(),
                ip_type: 1,
                ip_instance: 0,
                ring: 0,
                fence: 0,
            },
            started: Instant::now(),
            frame_id: 0,
            state: RefCell::new(SubmissionState::InFlight(vec![storage])),
        };
        (job, weak)
    }

    #[test]
    fn timeout_preserves_buffers_until_fence_signals() {
        let (job, buffer) = pending_job();
        let registry = vec![Rc::new(job)];
        let waiter = registry[0].clone();
        assert!(matches!(
            waiter.observe_fence(Ok(false), || unreachable!()),
            Ok(Wait::TimedOut)
        ));
        drop(waiter);
        assert!(buffer.upgrade().is_some());
        let Ok(Wait::Done(first)) = registry[0].observe_fence(Ok(true), || unreachable!()) else {
            panic!("signaled fence did not finish");
        };
        assert!(matches!(registry[0].wait_ns(0), Ok(Wait::Done(again)) if again == first));
        assert!(buffer.upgrade().is_none());
    }

    #[test]
    fn fence_error_releases_only_idle_buffers_and_stays_visible() {
        let (job, buffer) = pending_job();
        let message = "fence wait failed";
        assert_eq!(
            job.observe_fence(Err(message.into()), || false)
                .unwrap_err(),
            message
        );
        assert!(!job.is_finished());
        assert!(buffer.upgrade().is_some());
        assert_eq!(
            job.observe_fence(Err(message.into()), || true).unwrap_err(),
            message
        );
        assert!(job.is_finished());
        assert!(buffer.upgrade().is_none());
        assert_eq!(job.wait_ns(0).unwrap_err(), message);
    }
}
