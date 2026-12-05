#![forbid(unsafe_code)]

use std::ops::Range;

const PAGE_BYTES: u64 = 4096;
const VA32_LIMIT: u64 = 1 << 32;
const GUEST_LIMIT: u64 = 1 << 48;
const GUARD: u8 = 0xa7;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Span {
    pub address: u64,
    pub bytes: u64,
}

impl Span {
    fn range(self) -> Result<Range<u64>, String> {
        let end = self
            .address
            .checked_add(self.bytes)
            .filter(|end| *end <= GUEST_LIMIT)
            .ok_or("guest span overflows the 48-bit aperture")?;
        if self.address < PAGE_BYTES || self.bytes == 0 {
            return Err("guest span must be nonempty and above page zero".into());
        }
        Ok(self.address..end)
    }

    fn from_range(range: &Range<u64>) -> Self {
        Self {
            address: range.start,
            bytes: range.end - range.start,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    ReadOnly,
    ReadWrite,
}

#[derive(Clone, Copy, Debug)]
pub struct Snapshot<'a> {
    pub address: u64,
    pub bytes: &'a [u8],
    pub access: Access,
}

impl Snapshot<'_> {
    fn range(self) -> Result<Range<u64>, String> {
        let range = Span {
            address: self.address,
            bytes: self.bytes.len() as u64,
        }
        .range()?;
        if range.start < VA32_LIMIT && range.end > VA32_LIMIT {
            return Err("snapshot crosses the 4 GiB device VA split".into());
        }
        Ok(range)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub spans: usize,
    pub captured_bytes: usize,
    pub mapped_bytes: u64,
}

#[derive(Debug)]
struct Window {
    range: Range<u64>,
    bytes: Vec<u8>,
}

#[derive(Debug)]
struct PageRun {
    range: Range<u64>,
    windows: Range<usize>,
}

#[derive(Debug)]
pub struct Plan {
    windows: Vec<Window>,
    runs: Vec<PageRun>,
    writes: Vec<Range<u64>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bound {
    pub run: usize,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CompletedRun<'a> {
    pub address: u64,
    pub bytes: &'a [u8],
}

#[derive(Debug, Eq, PartialEq)]
pub struct Writeback {
    pub address: u64,
    pub bytes: Vec<u8>,
}

fn covers(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

fn overlaps(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}

fn normalize(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

fn capture_windows(snapshots: &[(Snapshot<'_>, Range<u64>)]) -> Result<Vec<Window>, String> {
    let mut windows: Vec<Window> = Vec::new();
    for (snapshot, range) in snapshots {
        if let Some(last) = windows
            .last_mut()
            .filter(|last| range.start <= last.range.end)
        {
            let offset = (range.start - last.range.start) as usize;
            let overlap_bytes = (range.end.min(last.range.end) - range.start) as usize;
            if last.bytes[offset..offset + overlap_bytes] != snapshot.bytes[..overlap_bytes] {
                return Err(format!("conflicting snapshot bytes at {:#x}", range.start));
            }
            last.bytes
                .extend_from_slice(&snapshot.bytes[overlap_bytes..]);
            last.range.end = last.range.end.max(range.end);
        } else {
            windows.push(Window {
                range: range.clone(),
                bytes: snapshot.bytes.to_vec(),
            });
        }
    }
    Ok(windows)
}

fn page_runs(windows: &[Window], limit: u64) -> Result<Vec<PageRun>, String> {
    let mut runs: Vec<PageRun> = Vec::new();
    for (index, window) in windows.iter().enumerate() {
        // Exact coverage may span adjacent pages, including across the device VA split.
        // Page allocation must still have one run per aperture.
        let floor = window.range.start & !(PAGE_BYTES - 1);
        let ceil = window.range.end.next_multiple_of(PAGE_BYTES);
        let mut pieces = [floor..ceil, 0..0];
        if floor < VA32_LIMIT && ceil > VA32_LIMIT {
            pieces = [floor..VA32_LIMIT, VA32_LIMIT..ceil];
        }
        for pages in pieces.into_iter().filter(|range| !range.is_empty()) {
            match runs.last_mut() {
                Some(run)
                    if pages.start <= run.range.end
                        && (pages.start < VA32_LIMIT) == (run.range.start < VA32_LIMIT) =>
                {
                    run.range.end = run.range.end.max(pages.end);
                    run.windows.end = index + 1;
                }
                _ => runs.push(PageRun {
                    range: pages,
                    windows: index..index + 1,
                }),
            }
        }
    }
    let total = runs.iter().try_fold(0u64, |total, run| {
        let bytes = run.range.end - run.range.start;
        total
            .checked_add(bytes)
            .filter(|total| *total <= limit && bytes <= isize::MAX as u64)
            .ok_or("page-aligned runs exceed the mapping budget")
    })?;
    debug_assert!(total > 0);
    Ok(runs)
}

impl Plan {
    /// The upstream shader profile supplies the reachable reads and exact writes.
    /// This plan checks identity, coverage and allocation, including intentional aliases.
    pub fn new(
        snapshots: &[Snapshot<'_>],
        writeback: &[Span],
        protected: &[Span],
        limits: Limits,
    ) -> Result<Self, String> {
        if snapshots.is_empty()
            || snapshots.len() > limits.spans
            || writeback.len() > limits.spans
            || protected.len() > limits.spans
        {
            return Err("visibility spans exceed the profile count limits".into());
        }
        let mut captured = 0usize;
        let mut validated = Vec::with_capacity(snapshots.len());
        let mut writable = Vec::new();
        for snapshot in snapshots.iter().copied() {
            captured = captured
                .checked_add(snapshot.bytes.len())
                .filter(|bytes| *bytes <= limits.captured_bytes)
                .ok_or("visibility snapshots exceed the capture byte budget")?;
            let range = snapshot.range()?;
            if snapshot.access == Access::ReadWrite {
                writable.push(range.clone());
            }
            validated.push((snapshot, range));
        }
        validated.sort_unstable_by_key(|(_, range)| range.start);
        let windows = capture_windows(&validated)?;
        let runs = page_runs(&windows, limits.mapped_bytes)?;
        let writable = normalize(writable);
        let protected = normalize(
            protected
                .iter()
                .copied()
                .map(Span::range)
                .collect::<Result<_, _>>()?,
        );

        let mut plan = Self {
            windows,
            runs,
            writes: Vec::new(),
        };
        // Normalize overlapping writes to one publication range. Adjacent spans on opposite
        // sides of the aperture split are still written as separate chunks below.
        let writes = normalize(
            writeback
                .iter()
                .copied()
                .map(Span::range)
                .collect::<Result<_, _>>()?,
        );
        for write in writes {
            if !writable.iter().any(|range| covers(range, &write)) {
                return Err(format!(
                    "writeback {write:#x?} lacks writable snapshot coverage"
                ));
            }
            if protected.iter().any(|range| overlaps(range, &write)) {
                return Err(format!("writeback {write:#x?} overlaps protected memory"));
            }
            if write.start < VA32_LIMIT && write.end > VA32_LIMIT {
                plan.writes.push(write.start..VA32_LIMIT);
                plan.writes.push(VA32_LIMIT..write.end);
            } else {
                plan.writes.push(write);
            }
        }
        Ok(plan)
    }

    pub fn pages(&self) -> impl ExactSizeIterator<Item = Span> + '_ {
        self.runs.iter().map(|run| Span::from_range(&run.range))
    }

    pub fn lookup(&self, span: Span, alignment: u64, access: Access) -> Result<Bound, String> {
        let range = span.range()?;
        if !alignment.is_power_of_two() || !span.address.is_multiple_of(alignment) {
            return Err("guest resource alignment differs from its shader view".into());
        }
        let captured = match access {
            Access::ReadOnly => self
                .windows
                .iter()
                .any(|window| covers(&window.range, &range)),
            Access::ReadWrite => self.writes.iter().any(|write| covers(write, &range)),
        };
        if !captured {
            return Err(format!("{access:?} range {range:#x?} was not authorized"));
        }
        let (run, pages) = self
            .runs
            .iter()
            .enumerate()
            .find(|(_, pages)| covers(&pages.range, &range))
            .ok_or("logical range does not fit one mapped page run")?;
        Ok(Bound {
            run,
            offset: (span.address - pages.range.start) as usize,
            bytes: span.bytes as usize,
        })
    }

    /// Change one immutable descriptor, after its canonical original bytes are checked.
    pub fn patch_readonly(
        &mut self,
        location: Span,
        original: &[u8],
        patch: &[u8],
    ) -> Result<(), String> {
        let range = location.range()?;
        if original.len() != location.bytes as usize
            || patch.len() != original.len()
            || self.writes.iter().any(|write| overlaps(write, &range))
        {
            return Err(
                "visibility descriptor overlaps a writable range or has the wrong size".into(),
            );
        }
        let window = self
            .windows
            .iter_mut()
            .find(|window| covers(&window.range, &range))
            .ok_or("visibility image descriptor is outside captured memory")?;
        let start = (range.start - window.range.start) as usize;
        let destination = &mut window.bytes[start..start + original.len()];
        if destination != original {
            return Err("visibility image descriptor differs from the checked root".into());
        }
        destination.copy_from_slice(patch);
        Ok(())
    }

    pub fn stage(&self, run: usize, destination: &mut [u8]) -> Result<(), String> {
        let pages = self.runs.get(run).ok_or("unknown page run")?;
        if destination.len() as u64 != pages.range.end - pages.range.start {
            return Err("fixed-VA allocation differs from the planned page run".into());
        }
        // Uncaptured bytes are padding. The shader-specific proof excludes their access.
        destination.fill(GUARD);
        for source in &self.windows[pages.windows.clone()] {
            let lo = source.range.start.max(pages.range.start);
            let hi = source.range.end.min(pages.range.end);
            let destination_offset = (lo - pages.range.start) as usize;
            let source_offset = (lo - source.range.start) as usize;
            let bytes = (hi - lo) as usize;
            destination[destination_offset..destination_offset + bytes]
                .copy_from_slice(&source.bytes[source_offset..source_offset + bytes]);
        }
        Ok(())
    }

    /// Verify the completed mappings before handing any bytes to the publisher.
    /// The caller supplies only BO snapshots whose fence has signaled.
    /// Checking for changes outside the write spans is a postcondition, not an access proof.
    pub fn readback(&self, completed: &[CompletedRun<'_>]) -> Result<Vec<Writeback>, String> {
        if completed.len() != self.runs.len()
            || completed.iter().zip(self.pages()).any(|(run, expected)| {
                run.address != expected.address || run.bytes.len() as u64 != expected.bytes
            })
        {
            return Err("completed page runs differ from the fixed-VA plan".into());
        }

        let mut result = Vec::with_capacity(self.writes.len());
        let mut pending = self.writes.iter().peekable();
        for (index, run) in completed.iter().enumerate() {
            let mut original = vec![GUARD; run.bytes.len()];
            self.stage(index, &mut original)?;
            let mut last_write = 0;

            while let Some(write) = pending.next_if(|next| next.start < self.runs[index].range.end)
            {
                let bound = self.lookup(Span::from_range(write), 1, Access::ReadWrite)?;
                if bound.run != index {
                    return Err("writeback belongs to a different page run".into());
                }
                let end = bound.offset + bound.bytes;
                if original[last_write..bound.offset] != run.bytes[last_write..bound.offset] {
                    return Err("visibility run changed bytes outside its writeback spans".into());
                }
                result.push(Writeback {
                    address: write.start,
                    bytes: run.bytes[bound.offset..end].to_vec(),
                });
                last_write = end;
            }
            if original[last_write..] != run.bytes[last_write..] {
                return Err("visibility run changed bytes outside its writeback spans".into());
            }
        }
        if pending.next().is_some() {
            return Err("completed page runs omit a writeback span".into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        spans: 8,
        captured_bytes: 0x1000,
        mapped_bytes: 0x2000,
    };

    #[test]
    fn stages_same_page_alias_and_allows_only_exact_patched_and_writable_bytes() {
        let mut plan = Plan::new(
            &[
                Snapshot {
                    address: 0x2010,
                    bytes: &[1, 2, 3, 4],
                    access: Access::ReadOnly,
                },
                Snapshot {
                    address: 0x2012,
                    bytes: &[3, 4, 5, 6],
                    access: Access::ReadOnly,
                },
                Snapshot {
                    address: 0x2040,
                    bytes: &[0, 0, 0, 0, 7, 8, 9, 10],
                    access: Access::ReadWrite,
                },
            ],
            &[Span {
                address: 0x2040,
                bytes: 4,
            }],
            &[Span {
                address: 0x2010,
                bytes: 6,
            }],
            LIMITS,
        )
        .unwrap();
        assert_eq!(
            plan.pages().collect::<Vec<_>>(),
            [Span {
                address: 0x2000,
                bytes: 0x1000
            }]
        );
        let image = Span {
            address: 0x2012,
            bytes: 4,
        };
        assert!(plan.patch_readonly(image, &[3, 4, 0, 6], &[9; 4]).is_err());
        plan.patch_readonly(image, &[3, 4, 5, 6], &[9; 4]).unwrap();
        assert!(plan
            .patch_readonly(
                Span {
                    address: 0x2040,
                    bytes: 4
                },
                &[0; 4],
                &[9; 4]
            )
            .is_err());
        let mut bytes = [0; 0x1000];
        plan.stage(0, &mut bytes).unwrap();
        assert_eq!(bytes[..6], [GUARD; 6]);
        assert_eq!(bytes[0x10..0x16], [1, 2, 9, 9, 9, 9]);
        bytes[0x40] = 18;
        fn done(buffer: &[u8]) -> CompletedRun<'_> {
            CompletedRun {
                address: 0x2000,
                bytes: buffer,
            }
        }
        assert_eq!(
            plan.readback(&[done(&bytes)]).unwrap(),
            [Writeback {
                address: 0x2040,
                bytes: vec![18, 0, 0, 0]
            }]
        );
        bytes[0x44] ^= 1;
        assert!(plan.readback(&[done(&bytes)]).is_err());
        bytes[0x44] ^= 1;
        bytes[0] ^= 1;
        assert!(plan.readback(&[done(&bytes)]).is_err());
    }

    #[test]
    fn rejects_conflicting_alias_and_guest_writes_to_read_only_data() {
        let immutable = Snapshot {
            address: 0x2010,
            bytes: &[1, 2],
            access: Access::ReadOnly,
        };
        let alias = Snapshot {
            address: 0x2011,
            bytes: &[8, 9],
            access: Access::ReadOnly,
        };
        let target = Span {
            address: 0x2010,
            bytes: 2,
        };
        assert!(Plan::new(&[immutable, alias], &[], &[], LIMITS).is_err());
        assert!(Plan::new(&[immutable], &[target], &[], LIMITS).is_err());
        let mutable = Snapshot {
            access: Access::ReadWrite,
            ..immutable
        };
        assert!(Plan::new(&[mutable], &[target], &[target], LIMITS).is_err());
    }
}
