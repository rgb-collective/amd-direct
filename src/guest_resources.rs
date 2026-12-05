//! Bind verified, captured shader data at its original guest GPU addresses.
//!
//! Lookup requires coverage by captured bytes, including where spans share GPU pages.
//! Staged pages permit GPU reads only. The caller still audits the shader's footprint.

use crate::amdgpu::{Buffer, Device};
use std::ops::Range;

const PAGE: u64 = 4096;
const GUEST_ADDRESS_LIMIT: u64 = 1 << 48;
// libdrm reserves fixed addresses through separate VA managers on either side of 4 GiB.
const VA32_LIMIT: u64 = 1 << 32;
pub const MAX_SPANS: usize = 64;
pub const MAX_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_MAPPED_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    ReadOnly,
    ReadWrite,
}

#[derive(Clone, Copy)]
pub struct GuestSpan<'a> {
    pub guest_va: u64,
    pub bytes: &'a [u8],
    pub access: Access,
}

#[derive(Debug)]
struct ByteSpan<'a> {
    range: Range<u64>,
    bytes: &'a [u8],
}

#[derive(Debug)]
struct PageGroup<'a> {
    pages: Range<u64>,
    captured: Vec<Range<u64>>,
    uploads: Vec<ByteSpan<'a>>,
}

impl PageGroup<'_> {
    fn upload(&self, destination: &mut [u8]) {
        for upload in &self.uploads {
            let offset = (upload.range.start - self.pages.start) as usize;
            destination[offset..offset + upload.bytes.len()].copy_from_slice(upload.bytes);
        }
    }
}

struct Mapping<'d> {
    buffer: Buffer<'d>,
    captured: Vec<Range<u64>>,
}

/// A fixed guest data mapping and all of its submission resources.
pub struct GuestResources<'d> {
    mappings: Vec<Mapping<'d>>,
}

pub struct BoundRange<'a, 'd> {
    pub buffer: &'a Buffer<'d>,
    pub offset: u64,
    pub bytes: u64,
}

impl<'d> GuestResources<'d> {
    /// Validates every span, alias and allocation budget before creating any GPU BO.
    /// A partial allocation failure drops all BOs already created by this call.
    pub fn bind(device: &'d Device, spans: &[GuestSpan<'_>]) -> Result<Self, String> {
        Self::bind_plan(device, plan(spans)?)
    }

    /// Binds sorted, nonoverlapping captures under the usual byte and page budgets.
    pub(crate) fn bind_canonical(
        device: &'d Device,
        spans: &[GuestSpan<'_>],
    ) -> Result<Self, String> {
        Self::bind_canonical_with_budget(device, spans, MAX_CAPTURE_BYTES, MAX_MAPPED_BYTES)
    }

    pub(crate) fn bind_canonical_with_budget(
        device: &'d Device,
        spans: &[GuestSpan<'_>],
        max_capture_bytes: usize,
        max_mapped_bytes: u64,
    ) -> Result<Self, String> {
        Self::bind_plan(
            device,
            plan_spans_with_budget(spans, true, max_capture_bytes, max_mapped_bytes)?,
        )
    }

    fn bind_plan(device: &'d Device, plan: Vec<PageGroup<'_>>) -> Result<Self, String> {
        let mut mappings = Vec::with_capacity(plan.len());
        for group in plan {
            let start = group.pages.start;
            let describe = |error| {
                format!(
                    "map guest shader pages {:#x}..{:#x}: {error}",
                    group.pages.start, group.pages.end
                )
            };
            let buffer = if device.defers() {
                // An unfinished draw may hold these pages at this address; share its mapping.
                let uploads: Vec<_> = group
                    .uploads
                    .iter()
                    .map(|upload| ((upload.range.start - start) as usize, upload.bytes))
                    .collect();
                device
                    .guest_pages_at(start, group.pages.end - start, &uploads)
                    .map_err(describe)?
            } else {
                let mut buffer = device
                    .alloc_gpu_read_only_at(group.pages.end - start, start)
                    .map_err(describe)?;
                group.upload(buffer.try_bytes()?);
                buffer
            };
            mappings.push(Mapping {
                buffer,
                captured: group.captured,
            });
        }
        Ok(Self { mappings })
    }

    /// Returns a BO and offset for a nonempty, aligned range backed by captured bytes.
    /// Adjacent captured spans can satisfy a single lookup, provided they cover every byte.
    pub fn lookup(
        &self,
        guest_va: u64,
        bytes: u64,
        alignment: u64,
    ) -> Result<BoundRange<'_, 'd>, String> {
        let range = lookup_range(guest_va, bytes, alignment)?;
        let mapping = self
            .mappings
            .iter()
            .find(|mapping| covers(&mapping.captured, &range))
            .ok_or_else(|| {
                format!("guest shader range {guest_va:#x}+{bytes:#x} was not captured")
            })?;
        let offset = guest_va
            .checked_sub(mapping.buffer.va)
            .filter(|offset| bytes <= mapping.buffer.size.saturating_sub(*offset))
            .ok_or("captured shader range is outside its mapped BO")?;
        Ok(BoundRange {
            buffer: &mapping.buffer,
            offset,
            bytes,
        })
    }

    /// Each unique backing BO for the caller's fenced submission, in guest address order.
    pub fn buffers(&self) -> impl Iterator<Item = &Buffer<'d>> + '_ {
        self.mappings.iter().map(|mapping| &mapping.buffer)
    }
}

fn lookup_range(guest_va: u64, bytes: u64, alignment: u64) -> Result<Range<u64>, String> {
    if !alignment.is_power_of_two() || !guest_va.is_multiple_of(alignment) {
        return Err(format!(
            "guest shader address {guest_va:#x} does not meet alignment {alignment}"
        ));
    }
    let end = guest_va
        .checked_add(bytes)
        .filter(|&end| end <= GUEST_ADDRESS_LIMIT);
    match end {
        Some(end) if guest_va >= PAGE && bytes != 0 => Ok(guest_va..end),
        _ => Err(format!(
            "invalid 48-bit guest shader range {guest_va:#x}+{bytes:#x}"
        )),
    }
}

fn covers(captured: &[Range<u64>], requested: &Range<u64>) -> bool {
    captured
        .iter()
        .any(|range| range.start <= requested.start && requested.end <= range.end)
}

fn plan<'a>(spans: &[GuestSpan<'a>]) -> Result<Vec<PageGroup<'a>>, String> {
    if spans.is_empty() || spans.len() > MAX_SPANS {
        return Err(format!("guest shader mapping needs 1–{MAX_SPANS} spans"));
    }
    plan_spans(spans, false)
}

fn plan_spans<'a>(spans: &[GuestSpan<'a>], canonical: bool) -> Result<Vec<PageGroup<'a>>, String> {
    plan_spans_with_budget(spans, canonical, MAX_CAPTURE_BYTES, MAX_MAPPED_BYTES)
}

fn plan_spans_with_budget<'a>(
    spans: &[GuestSpan<'a>],
    canonical: bool,
    max_capture_bytes: usize,
    max_mapped_bytes: u64,
) -> Result<Vec<PageGroup<'a>>, String> {
    if spans.is_empty() {
        return Err("guest shader mapping requires a capture".into());
    }
    let mut validated = Vec::new();
    let mut captured_bytes = 0;
    for span in spans {
        if span.access != Access::ReadOnly {
            return Err(format!(
                "guest shader span at {:#x} must be read-only",
                span.guest_va
            ));
        }
        if span.bytes.len() > max_capture_bytes - captured_bytes {
            return Err(format!(
                "guest shader spans exceed the {max_capture_bytes}-byte capture budget"
            ));
        }
        captured_bytes += span.bytes.len();
        let range = lookup_range(span.guest_va, span.bytes.len() as u64, 1)?;
        if range.start < VA32_LIMIT && range.end > VA32_LIMIT {
            return Err("guest shader span crosses the 4 GiB GPU allocation boundary".into());
        }
        validated.push(ByteSpan {
            range,
            bytes: span.bytes,
        });
    }

    if canonical {
        if validated
            .windows(2)
            .any(|pair| pair[0].range.end > pair[1].range.start)
        {
            return Err("canonical guest shader spans must be sorted and nonoverlapping".into());
        }
    } else {
        validated.sort_by_key(|span| span.range.start);
        validate_aliases(&validated)?;
    }
    let mut groups: Vec<PageGroup<'_>> = Vec::new();
    for span in validated {
        let pages = span.range.start & !(PAGE - 1)..span.range.end.next_multiple_of(PAGE);
        let group = match groups.last_mut() {
            Some(group)
                if pages.start <= group.pages.end
                    && (group.pages.start < VA32_LIMIT) == (pages.start < VA32_LIMIT) =>
            {
                group.pages.end = group.pages.end.max(pages.end);
                group
            }
            _ => {
                groups.push(PageGroup {
                    pages,
                    captured: Vec::new(),
                    uploads: Vec::new(),
                });
                groups.last_mut().unwrap()
            }
        };
        match group.captured.last_mut() {
            Some(range) if span.range.start <= range.end => {
                range.end = range.end.max(span.range.end);
            }
            _ => group.captured.push(span.range.clone()),
        }
        group.uploads.push(span);
    }
    let mapped_bytes: u64 = groups
        .iter()
        .map(|group| group.pages.end - group.pages.start)
        .sum();
    if mapped_bytes > max_mapped_bytes {
        return Err(format!(
            "guest shader pages exceed the {max_mapped_bytes}-byte mapping budget"
        ));
    }
    Ok(groups)
}

fn validate_aliases(spans: &[ByteSpan<'_>]) -> Result<(), String> {
    for (i, left) in spans.iter().enumerate() {
        for right in spans[i + 1..]
            .iter()
            .take_while(|span| span.range.start < left.range.end)
        {
            let stop = left.range.end.min(right.range.end);
            let left_offset = (right.range.start - left.range.start) as usize;
            let len = (stop - right.range.start) as usize;
            if left.bytes[left_offset..left_offset + len] != right.bytes[..len] {
                return Err(format!(
                    "conflicting guest shader spans in {:#x}..{stop:#x}",
                    right.range.start
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn readonly(guest_va: u64, bytes: &[u8]) -> GuestSpan<'_> {
        GuestSpan {
            guest_va,
            bytes,
            access: Access::ReadOnly,
        }
    }

    #[test]
    fn coalesces_shared_pages_and_identical_aliases_without_covering_holes() {
        let groups = plan(&[
            readonly(0x2ffc, &[3, 4, 5, 6, 7, 8]),
            readonly(0x2100, &[9]),
            readonly(0x2ffa, &[1, 2, 3, 4]),
            readonly(0x3002, &[0]),
            readonly(0x5100, &[10]),
        ])
        .unwrap();

        assert_eq!(groups.len(), 2);
        let first = &groups[0];
        assert_eq!(first.pages, 0x2000..0x4000);
        assert_eq!(first.captured, [0x2100..0x2101, 0x2ffa..0x3003]);
        assert!(covers(&first.captured, &(0x2ffa..0x3003)));
        assert!(!covers(&first.captured, &(0x2100..0x2ffb)));
        assert!(!covers(&first.captured, &(0x3003..0x3004)));
        assert_eq!(groups[1].pages, 0x5000..0x6000);
        let mut bytes = vec![0u8; (first.pages.end - first.pages.start) as usize];
        first.upload(&mut bytes);
        assert_eq!(&bytes[0xffa..0x1003], &[1, 2, 3, 4, 5, 6, 7, 8, 0]);
        assert_eq!(bytes[0x100], 9);
        assert!(bytes[0x101..0xffa].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn keeps_adjacent_pages_in_separate_va_managers() {
        let below = VA32_LIMIT - 1;
        let groups = plan(&[readonly(below, &[1]), readonly(VA32_LIMIT, &[2])]).unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].pages, (VA32_LIMIT - PAGE)..VA32_LIMIT);
        assert_eq!(groups[1].pages, VA32_LIMIT..(VA32_LIMIT + PAGE));
        assert!(plan(&[readonly(below, &[1, 2])]).is_err());
    }

    #[test]
    fn rejects_conflicts_even_after_a_shorter_alias() {
        let error = plan(&[
            readonly(0x2001, &[1, 2, 3, 4]),
            readonly(0x2002, &[2]),
            readonly(0x2004, &[9]),
        ])
        .unwrap_err();
        assert!(error.contains("conflicting"));
    }

    #[test]
    fn rejects_access_overflow_and_uncaptured_empty_ranges() {
        let write = GuestSpan {
            guest_va: 0x2100,
            bytes: &[1],
            access: Access::ReadWrite,
        };
        assert!(plan(&[write]).unwrap_err().contains("read-only"));
        assert!(plan(&[readonly(GUEST_ADDRESS_LIMIT - 1, &[1, 2])]).is_err());
        assert!(plan(&[readonly(u64::MAX, &[1])]).is_err());
        assert!(plan(&[readonly(0xfff, &[1])]).is_err());
        assert!(plan(&[readonly(0x2000, &[])]).is_err());
        assert!(lookup_range(0x2001, 4, 4).is_err());
        assert!(lookup_range(0x2000, 4, 0).is_err());
        assert!(lookup_range(0x2000, 4, 3).is_err());
        assert_eq!(
            lookup_range(GUEST_ADDRESS_LIMIT - PAGE, PAGE, PAGE).unwrap(),
            GUEST_ADDRESS_LIMIT - PAGE..GUEST_ADDRESS_LIMIT
        );
    }

    #[test]
    fn budgets_capture_bytes_separately_from_rounded_mapped_pages() {
        let data = vec![0; MAX_CAPTURE_BYTES];
        assert!(plan(&vec![readonly(0x2000, &[0]); MAX_SPANS + 1]).is_err());
        assert_eq!(plan(&[readonly(0x2000, &data)]).unwrap().len(), 1);
        assert!(
            plan(&[readonly(0x2001, &data)])
                .unwrap_err()
                .contains("mapping budget")
        );
        assert!(
            plan(&[readonly(0x2000, &data), readonly(0x2000, &[0])])
                .unwrap_err()
                .contains("capture budget")
        );
    }

    #[test]
    fn canonical_captures_can_share_pages_without_exposing_holes() {
        let mut spans: Vec<_> = (0..=MAX_SPANS)
            .map(|index| readonly(0x2000 + index as u64 * 2, &[1]))
            .collect();
        assert!(plan(&spans).is_err());
        let groups = plan_spans(&spans, true).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].pages, 0x2000..0x3000);
        assert_eq!(groups[0].captured.len(), spans.len());
        assert!(covers(&groups[0].captured, &(0x2002..0x2003)));
        assert!(!covers(&groups[0].captured, &(0x2001..0x2003)));
        spans.swap(0, 1);
        assert!(plan_spans(&spans, true).is_err());
        assert!(plan_spans(&[readonly(0x2000, &[1]); 2], true).is_err());
    }
}
