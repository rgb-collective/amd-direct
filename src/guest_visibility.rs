//! Ordered, fixed-address native replay of measured ACE visibility shaders.

mod append_2a1b;
mod bfe7;
mod completion_70f0;
mod feedback_292f;
mod final_9647;
mod indirect_6d9f;
mod weighted_691b;
mod weighted_d772;

pub use append_2a1b::{
    APPEND_2A1B_SHADER_BYTES, Append2a1bPlan, execute_2a1b, execute_2a1b_with_receipts,
    prepare_2a1b, prepare_2a1b_after_append,
};
pub use bfe7::{BFE7_SHADER_BYTES, Plan, prepare_bfe7, prepare_bfe7_after_append};
pub use completion_70f0::{
    COMPLETION_70F0_SHADER_BYTES, Completion70f0Plan, execute_70f0, prepare_70f0,
};
pub use feedback_292f::{
    FEEDBACK_292F_SHADER_BYTES, Feedback292fPlan, execute_292f, execute_292f_with_receipts,
    prepare_292f,
};
pub use final_9647::{
    FINAL_9647_SHADER_BYTES, Final9647Plan, execute_9647, prepare_9647_after_append,
};
pub use indirect_6d9f::{
    Allocator6d9f, INDIRECT_6D9F_SHADER_BYTES, Indirect6d9fPlan, Indirect6d9fWriteKind,
    Indirect6d9fWriteRegion, execute_6d9f, prepare_6d9f,
};
pub use weighted_691b::{WEIGHTED_691B_SHADER_BYTES, Weighted691bPlan, execute_691b, prepare_691b};
pub use weighted_d772::{WEIGHTED_D772_SHADER_BYTES, WeightedD772Plan, execute_d772, prepare_d772};

use crate::amdgpu::{DOMAIN_GTT, Device, IpType, Wait};
use crate::guest_cull::windows::{self, Access, CompletedRun, Limits, Snapshot, Span};
use crate::{gfx, pm4};
use std::{ops::Range, time::Duration};

const LIMITS: Limits = Limits {
    spans: 4096,
    captured_bytes: 8 * 1024 * 1024,
    mapped_bytes: 32 * 1024 * 1024,
};

#[derive(Clone, Copy)]
pub struct Request {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub initiator: u32,
    pub rsrc: [u32; 3],
    pub user: [u32; 7],
}

/// Role of an exact checked read. The caller resolves each role against the
/// ordered guest state and authenticates producer ownership where applicable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReadKind {
    Ordinary = 0,
    InitializedArguments = 1,
    InitializedCounts = 2,
    DepthPyramid = 3,
    AppendList = 4,
    ArenaState = 5,
    FeedbackState = 6,
    IndirectCompactState = 7,
}

pub struct Writeback {
    pub guest_va: u64,
    pub bytes: Vec<u8>,
}

pub struct Output {
    pub indirect_groups: [u32; 3],
    /// Raw retired bytes in ascending guest-address order. In particular the
    /// order of the records within the append list is the native atomic order.
    pub writes: Vec<Writeback>,
}

/// A nonempty lane-list prefix and its associated instance-count word from one
/// validated native producer. A queue still has to commit the paired writes
/// and verify that both remain the latest writers before a draw consumes them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexedInstanceReceipt {
    pub instance_word_va: u64,
    pub remap: Range<u64>,
    pub instances: u32,
}

impl IndexedInstanceReceipt {
    fn new(instance_word_va: u64, remap_va: u64, instances: u32) -> Self {
        Self {
            instance_word_va,
            remap: remap_va..remap_va + u64::from(instances) * 4,
            instances,
        }
    }
}

pub struct IndexedVisibilityOutput {
    pub raw: Output,
    pub indexed_receipts: Vec<IndexedInstanceReceipt>,
}

fn output(count: usize, writes: Vec<windows::Writeback>) -> Output {
    Output {
        indirect_groups: [count as u32, 1, 1],
        writes: writes
            .into_iter()
            .map(|write| Writeback {
                guest_va: write.address,
                bytes: write.bytes,
            })
            .collect(),
    }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..][..4].try_into().unwrap())
}

fn ptr(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn checked(base: u64, length: usize, alignment: u64) -> Result<u64, String> {
    if base < 4096
        || !base.is_multiple_of(alignment)
        || length == 0
        || base
            .checked_add(length as u64)
            .is_none_or(|end| end > 1 << 48)
    {
        return Err(format!("invalid visibility span {base:#x}+{length:#x}"));
    }
    Ok(base)
}

struct ReadWindow {
    addr: u64,
    bytes: Vec<u8>,
    access: Access,
    kind: ReadKind,
}

struct Proof<F> {
    read: F,
    limits: Limits,
    snapshots: Vec<ReadWindow>,
    writes: Vec<Span>,
    captured_bytes: usize,
}

impl<F: FnMut(ReadKind, u64, &mut [u8]) -> Result<(), String>> Proof<F> {
    fn new(read: F) -> Self {
        Self::with_limits(read, LIMITS)
    }

    fn with_limits(read: F, limits: Limits) -> Self {
        Self {
            read,
            limits,
            snapshots: Vec::new(),
            writes: Vec::new(),
            captured_bytes: 0,
        }
    }

    fn capture(
        &mut self,
        kind: ReadKind,
        role: &str,
        (addr, size): (u64, usize),
        access: Access,
    ) -> Result<Vec<u8>, String> {
        checked(addr, size, 4)?;
        if let Some(existing) = self
            .snapshots
            .iter()
            .find(|win| win.addr == addr && win.bytes.len() == size && win.access == access)
        {
            if access == Access::ReadWrite || existing.kind != kind {
                return Err(format!("visibility {role} aliases an existing role"));
            }
            return Ok(existing.bytes.clone());
        }
        self.captured_bytes = self
            .captured_bytes
            .checked_add(size)
            .filter(|bytes| *bytes <= self.limits.captured_bytes)
            .ok_or("visibility snapshot exceeds its capture budget")?;
        if self.snapshots.len() >= self.limits.spans {
            return Err(format!(
                "visibility {role} {addr:#x}+{size:#x} exceeds the {}-span snapshot budget",
                self.limits.spans
            ));
        }
        let mut bytes = vec![0; size];
        (self.read)(kind, addr, &mut bytes)
            .map_err(|error| format!("{role} {addr:#x}+{size:#x}: {error}"))?;
        self.snapshots.push(ReadWindow {
            addr,
            bytes: bytes.clone(),
            access,
            kind,
        });
        if access == Access::ReadWrite {
            self.writes.push(Span {
                address: addr,
                bytes: size as u64,
            });
        }
        Ok(bytes)
    }

    fn imm(&mut self, role: &str, range: (u64, usize)) -> Result<Vec<u8>, String> {
        self.input(ReadKind::Ordinary, role, range)
    }

    fn rw(&mut self, role: &str, range: (u64, usize)) -> Result<Vec<u8>, String> {
        self.output(ReadKind::ArenaState, role, range)
    }

    fn input(
        &mut self,
        kind: ReadKind,
        role: &str,
        range: (u64, usize),
    ) -> Result<Vec<u8>, String> {
        self.capture(kind, role, range, Access::ReadOnly)
    }

    fn output(
        &mut self,
        kind: ReadKind,
        role: &str,
        range: (u64, usize),
    ) -> Result<Vec<u8>, String> {
        self.capture(kind, role, range, Access::ReadWrite)
    }

    fn writable_ranges(&self) -> Vec<Range<u64>> {
        let mut ranges = self
            .writes
            .iter()
            .map(|span| span.address..span.address + span.bytes)
            .collect::<Vec<_>>();
        ranges.sort_unstable_by_key(|range| range.start);
        ranges
    }

    fn seal(&self) -> Result<windows::Plan, String> {
        let writes = self.writable_ranges();
        if writes.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err("visibility writeback roles overlap".into());
        }
        let snapshots = self
            .snapshots
            .iter()
            .map(|win| Snapshot {
                address: win.addr,
                bytes: &win.bytes,
                access: win.access,
            })
            .collect::<Vec<_>>();
        let protected = snapshots
            .iter()
            .filter(|input| input.access == Access::ReadOnly)
            .map(|input| Span {
                address: input.address,
                bytes: input.bytes.len() as u64,
            })
            .collect::<Vec<_>>();
        windows::Plan::new(&snapshots, &self.writes, &protected, self.limits)
    }
}

fn submit<T>(
    device: &Device,
    mapping: &windows::Plan,
    instructions: &[u32],
    dispatch: impl FnOnce(u64) -> pm4::Stream,
    readback: impl FnOnce(&[CompletedRun<'_>]) -> Result<T, String>,
) -> Result<T, String> {
    let ring = gfx::raphael_ring(device, IpType::Compute)?;
    let context = device.context()?;
    if context.query_reset_flags()? != 0 {
        return Err("visibility context was reset before submission".into());
    }

    let mut pages = Vec::with_capacity(mapping.pages().len());
    // Reserve the original guest windows before allocating executable resources.
    for (i, page) in mapping.pages().enumerate() {
        let mut bo = device
            .alloc_at(page.bytes, DOMAIN_GTT, Some(page.address))
            .map_err(|error| {
                format!(
                    "visibility map {:#x}+{:#x}: {error}",
                    page.address, page.bytes
                )
            })?;
        if bo.va != page.address {
            return Err("visibility allocation did not retain its guest address".into());
        }
        mapping.stage(i, bo.try_bytes()?)?;
        pages.push(bo);
    }
    let code = device.alloc_shader(instructions)?;
    checked(code.va, size_of_val(instructions), 256)?;
    let stream = dispatch(code.va);
    let packets = stream
        .dw
        .iter()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let ib = device.alloc_initialized(&packets, DOMAIN_GTT)?;
    let pins = [&ib, &code]
        .into_iter()
        .chain(pages.iter())
        .collect::<Vec<_>>();
    let fence =
        context.submit_on_and_wait(&ring, &ib, stream.dw.len(), &pins, Duration::from_secs(3))?;
    let reset = context.query_reset_flags()?;
    if !matches!(fence, Wait::Done(_)) || reset != 0 {
        return Err(format!(
            "visibility fence did not retire cleanly ({fence:?}, reset {reset:#x})"
        ));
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
    readback(&completed)
}

/// Execute the sealed BFE7 plan and return only verified retired writes.
pub fn execute(device: &Device, plan: &Plan) -> Result<Output, String> {
    submit(
        device,
        &plan.mapping,
        &plan.code.code,
        |address| plan.dispatch(address),
        |completed| plan.readback(completed),
    )
}

#[cfg(test)]
mod indexed_receipt_fixture {
    use super::*;
    use crate::guest_cull::windows::{Access, Snapshot};

    pub(super) const BASE: u64 = 0x10000;
    pub(super) const LIST: u64 = BASE + 0x100;

    pub(super) fn staging(spans: &[Span]) -> (windows::Plan, [u8; 4096]) {
        let source = [0u8; 0x204];
        let mapping = windows::Plan::new(
            &[Snapshot {
                address: BASE,
                bytes: &source,
                access: Access::ReadWrite,
            }],
            spans,
            &[],
            LIMITS,
        )
        .unwrap();
        let mut page = [0u8; 4096];
        mapping.stage(0, &mut page).unwrap();
        (mapping, page)
    }

    pub(super) fn write(page: &mut [u8], va: u64, value: u32) {
        let offset = (va - BASE) as usize;
        page[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    pub(super) fn request() -> Request {
        Request {
            groups: [1, 1, 1],
            threads: [64, 1, 1],
            initiator: 0x41,
            rsrc: [0; 3],
            user: [0; 7],
        }
    }

    pub(super) fn writes(output: &Output) -> Vec<(u64, &[u8])> {
        output
            .writes
            .iter()
            .map(|write| (write.guest_va, write.bytes.as_slice()))
            .collect()
    }
}
