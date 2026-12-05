//! Uncompressed, single-sample S8 storage for a depth-disabled GFX1036 attachment.
//!
//! Both devices use ADDR_SW_64KB_Z_X. The PS5 and Raphael use different address
//! equations within each 64 KiB block, so transfer the logical stencil bytes
//! between the two layouts. The captured guest plane has zero pipe/bank XOR.

use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::{gfx::graphics_ring, tile};
use std::ops::Range;

const BLOCK_SIDE: usize = 256;
const BLOCK_BYTES: usize = BLOCK_SIDE * BLOCK_SIDE;
const MAX_SIDE: u32 = 2048;
const ADDRESS_LIMIT: u64 = 1 << 48;

#[derive(Clone, Copy, Debug)]
pub struct StencilLayout {
    width: u32,
    height: u32,
}

impl StencilLayout {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        if [width, height] != [2560, 1440]
            && (!(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height))
        {
            return Err(format!("unsupported S8 extent {width}x{height}"));
        }
        Ok(Self { width, height })
    }

    pub fn width(self) -> u32 {
        self.width
    }

    pub fn height(self) -> u32 {
        self.height
    }

    pub fn extent(self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Size of the full tiled plane, including row and column padding.
    pub fn storage_bytes(self) -> usize {
        self.tiles_per_row() * (self.height as usize).div_ceil(BLOCK_SIDE) * BLOCK_BYTES
    }

    /// Reads a full guest S8 plane into one byte per pixel in row-major order.
    pub fn read_guest(self, tiled: &[u8]) -> Result<Vec<u8>, String> {
        check_size(tiled.len(), self.storage_bytes())?;
        let mut rows = vec![0; self.logical_bytes()];
        self.for_each_guest_tile_row(|tile, row, y_offset, x_offsets| {
            let block: &[u8; BLOCK_BYTES] = tiled[tile..tile + BLOCK_BYTES].try_into().unwrap();
            for (dst, &x_offset) in rows[row].iter_mut().zip(x_offsets) {
                *dst = block[usize::from(x_offset ^ y_offset)];
            }
        });
        Ok(rows)
    }

    /// Writes logical stencil bytes into a guest S8 plane, preserving its padding.
    pub fn write_guest(self, rows: &[u8], tiled: &mut [u8]) -> Result<(), String> {
        check_size(rows.len(), self.logical_bytes())?;
        check_size(tiled.len(), self.storage_bytes())?;
        self.for_each_guest_tile_row(|tile, row, y_offset, x_offsets| {
            let block: &mut [u8; BLOCK_BYTES] =
                (&mut tiled[tile..tile + BLOCK_BYTES]).try_into().unwrap();
            for (&src, &x_offset) in rows[row].iter().zip(x_offsets) {
                block[usize::from(x_offset ^ y_offset)] = src;
            }
        });
        Ok(())
    }

    fn logical_bytes(self) -> usize {
        self.width as usize * self.height as usize
    }

    fn tiles_per_row(self) -> usize {
        (self.width as usize).div_ceil(BLOCK_SIDE)
    }

    fn for_each_guest_tile_row(self, mut visit: impl FnMut(usize, Range<usize>, u16, &[u16])) {
        // The guest's single-sample S8 equation uses only the low eight bits of
        // X and Y. Each 64 KiB block therefore has the same in-block offsets.
        let block = tile::Block::new(tile::Family::Depth, 1).unwrap();
        let x_offsets: [u16; BLOCK_SIDE] =
            std::array::from_fn(|x| block.offset(x as u32, 0, 0) as u16);
        let y_offsets: [u16; BLOCK_SIDE] =
            std::array::from_fn(|y| block.offset(0, y as u32, 0) as u16);
        let width = self.width as usize;
        let height = self.height as usize;
        let columns = self.tiles_per_row();
        for (tile_y, top) in (0..height).step_by(BLOCK_SIDE).enumerate() {
            let active_rows = (height - top).min(BLOCK_SIDE);
            for (tile_x, left) in (0..width).step_by(BLOCK_SIDE).enumerate() {
                let active_cols = (width - left).min(BLOCK_SIDE);
                let tile = (tile_y * columns + tile_x) * BLOCK_BYTES;
                for (y, &y_offset) in y_offsets[..active_rows].iter().enumerate() {
                    let start = (top + y) * width + left;
                    visit(
                        tile,
                        start..start + active_cols,
                        y_offset,
                        &x_offsets[..active_cols],
                    );
                }
            }
        }
    }

    pub(crate) fn for_each_native_offset(
        self,
        pattern: NativePattern,
        visit: impl FnMut(usize, usize),
    ) {
        self.for_each_native_row_offset(pattern, 0..self.height as usize, visit);
    }

    /// Walk the extra rows at the bottom of the allocation. For a width aligned to the
    /// tile width these rows are the entire padding of the plane.
    pub(crate) fn for_each_native_tail_offset(
        self,
        pattern: NativePattern,
        mut visit: impl FnMut(usize),
    ) {
        let height = self.height as usize;
        self.for_each_native_row_offset(
            pattern,
            height..height.next_multiple_of(BLOCK_SIDE),
            |_, offset| visit(offset),
        );
    }

    fn for_each_native_row_offset(
        self,
        pattern: NativePattern,
        rows: Range<usize>,
        mut visit: impl FnMut(usize, usize),
    ) {
        let width = self.width as usize;
        let x_offsets: Vec<_> = (0..width)
            .map(|x| {
                let block = x / BLOCK_SIDE * BLOCK_BYTES;
                (block, axis_offset(x, 0, pattern.x))
            })
            .collect();
        for y in rows {
            let row = y * width;
            let tile_row = y / BLOCK_SIDE * self.tiles_per_row() * BLOCK_BYTES;
            let y_offset = axis_offset(y, 1, pattern.y);
            for (x, &(tile_column, x_offset)) in x_offsets.iter().enumerate() {
                visit(row + x, tile_row + tile_column + (x_offset ^ y_offset));
            }
        }
    }
}

fn check_size(actual: usize, expected: usize) -> Result<(), String> {
    if actual != expected {
        return Err(format!("S8 plane needs {expected} bytes, got {actual}"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct NativePattern {
    // Coordinate-bit parity masks for upper address bits 8 through 15. The lower
    // eight bits interleave the four low bits of X and Y on all supported parts.
    x: [usize; 8],
    y: [usize; 8],
}

impl NativePattern {
    pub(crate) fn from_gb_addr_config(config: u32) -> Result<Self, String> {
        let pipes = config & 7;
        let interleave = (config >> 3) & 7;
        let packers = (config >> 8) & 7;
        if interleave != 0 || packers > pipes {
            return Err(format!(
                "unsupported GFX1036 S8 GB_ADDR_CONFIG {config:#010x}"
            ));
        }
        // Mesa AddrLib's GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO rows for 1 BPE.
        // Array slice and sample are zero. Keep high X/Y bits that feed the bank XOR.
        let (x, y) = match (pipes, packers) {
            (0, 0) => (
                [0x010, 0x000, 0x020, 0x400, 0x040, 0x200, 0x080, 0x100],
                [0x000, 0x010, 0x400, 0x020, 0x200, 0x040, 0x100, 0x080],
            ),
            (1, 0..=1) => (
                [0x010, 0x000, 0x020, 0x400, 0x040, 0x200, 0x080, 0x100],
                [0x010, 0x010, 0x000, 0x020, 0x200, 0x040, 0x100, 0x080],
            ),
            (2, 0..=1) => (
                [0x020, 0x010, 0x020, 0x000, 0x040, 0x200, 0x080, 0x100],
                [0x030, 0x010, 0x000, 0x020, 0x200, 0x040, 0x100, 0x080],
            ),
            (2, 2) => (
                [0x040, 0x010, 0x020, 0x040, 0x200, 0x080, 0x100, 0x020],
                [0x050, 0x010, 0x000, 0x000, 0x040, 0x100, 0x080, 0x020],
            ),
            _ => {
                return Err(format!(
                    "unsupported GFX1036 S8 GB_ADDR_CONFIG {config:#010x}"
                ));
            }
        };
        Ok(Self { x, y })
    }
}

fn axis_offset(coordinate: usize, axis: usize, upper: [usize; 8]) -> usize {
    let mut offset = 0;
    for bit in 0..4 {
        offset |= (coordinate >> bit & 1) << (2 * bit + axis);
    }
    for (bit, mask) in upper.into_iter().enumerate() {
        offset |= (((coordinate & mask).count_ones() & 1) as usize) << (8 + bit);
    }
    offset
}

/// Raphael-owned S8 BO with 64 KiB GPU VA alignment and zero pipe/bank XOR.
/// Retain its buffer in every submission that binds the attachment.
pub struct NativeStencil<'d> {
    layout: StencilLayout,
    pattern: NativePattern,
    buffer: Buffer<'d>,
}

impl<'d> NativeStencil<'d> {
    pub fn upload(device: &'d Device, layout: StencilLayout, rows: &[u8]) -> Result<Self, String> {
        check_size(rows.len(), layout.logical_bytes())?;
        graphics_ring(device)?;
        let pattern = NativePattern::from_gb_addr_config(device.gb_addr_cfg()?)?;
        let bytes = layout.storage_bytes();
        let mut buffer = device.alloc(bytes as u64, DOMAIN_GTT)?;
        if !buffer.va.is_multiple_of(BLOCK_BYTES as u64)
            || buffer
                .va
                .checked_add(buffer.size)
                .is_none_or(|end| end > ADDRESS_LIMIT)
        {
            return Err(format!("invalid S8 buffer GPU address {:#x}", buffer.va));
        }
        let tiled = buffer.try_bytes()?;
        tiled.fill(0);
        layout.for_each_native_offset(pattern, |linear, offset| {
            tiled[offset] = rows[linear];
        });
        Ok(Self {
            layout,
            pattern,
            buffer,
        })
    }

    pub fn buffer(&self) -> &Buffer<'d> {
        &self.buffer
    }

    pub fn layout(&self) -> &StencilLayout {
        &self.layout
    }

    /// Reads the stencil plane after the producer's DB writeback and successful fence completion.
    pub fn read_rows(&mut self) -> Result<Vec<u8>, String> {
        let mut rows = vec![0; self.layout.logical_bytes()];
        let tiled = self.buffer.try_bytes()?;
        self.layout
            .for_each_native_offset(self.pattern, |linear, offset| {
                rows[linear] = tiled[offset];
            });
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_addresses_match_single_sample_stencil_addrlib() {
        // FNV-1a over every stencil address in row order, as little-endian u64.
        // Recorded from the in-tree Mesa AddrLib, chip family Raphael 0x95, with
        // flags.stencil=1, ADDR_FMT_8, SW_64KB_Z_X and zero pipe/bank XOR.
        for (width, height, config, bytes, hash_reference) in [
            (64, 32, 1, BLOCK_BYTES, 4814872110909154853),
            (383, 301, 0, 4 * BLOCK_BYTES, 7491138420917297344),
            (383, 301, 1, 4 * BLOCK_BYTES, 5131176633424336608),
            (383, 301, 0x101, 4 * BLOCK_BYTES, 5131176633424336608),
            (383, 301, 2, 4 * BLOCK_BYTES, 16349407925284726041),
            (383, 301, 0x102, 4 * BLOCK_BYTES, 16349407925284726041),
            (383, 301, 0x202, 4 * BLOCK_BYTES, 17337299884303940170),
            (2048, 2048, 1, 64 * BLOCK_BYTES, 16884532676271104805),
            (2560, 1440, 2, 60 * BLOCK_BYTES, 6582736220151387941),
        ] {
            let layout = StencilLayout::new(width, height).unwrap();
            assert_eq!(layout.storage_bytes(), bytes);
            let pattern = NativePattern::from_gb_addr_config(config).unwrap();
            let mut hash = 0xcbf29ce484222325u64;
            layout.for_each_native_offset(pattern, |_, at| {
                for byte in (at as u64).to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            });
            assert_eq!(hash, hash_reference, "GB_ADDR_CONFIG={config:#x}");
        }
        assert!(NativePattern::from_gb_addr_config(0x201).is_err());
        assert!(NativePattern::from_gb_addr_config(0x109).is_err());
    }

    #[test]
    fn guest_stencil_matches_generic_swizzle_for_full_and_partial_blocks() {
        for (width, height) in [
            (1, 1),
            (1, 257),
            (257, 1),
            (259, 261),
            (383, 301),
            (2560, 1440),
        ] {
            let layout = StencilLayout::new(width, height).unwrap();
            let surface = tile::Surface {
                mode: tile::Z_X_64KB,
                bytes: 1,
                texels: 1,
                width,
                height,
                depth: 1,
                layers: 1,
                levels: 1,
                volume: false,
                pipe_bank_xor: 0,
            };
            let input: Vec<u8> = (0..layout.storage_bytes())
                .map(|i| (i % 251) as u8)
                .collect();
            let mut generic = tile::detile(&surface, &input).unwrap();
            assert_eq!(layout.read_guest(&input).unwrap(), generic[0].data);

            generic[0].data.iter_mut().for_each(|byte| *byte ^= 0xff);
            let mut expected = input.clone();
            tile::tile_into(&surface, &generic, &mut expected).unwrap();
            let mut actual = input;
            layout.write_guest(&generic[0].data, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(layout.read_guest(&actual[..actual.len() - 1]).is_err());
            assert!(
                layout
                    .write_guest(&generic[0].data, &mut actual[..expected.len() - 1])
                    .is_err()
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn observed_guest_plane_round_trips_without_touching_padding() {
        assert_eq!(
            StencilLayout::new(2048, 2048).unwrap().storage_bytes(),
            4 * 1024 * 1024
        );
        let layout = StencilLayout::new(259, 261).unwrap();
        let rows: Vec<_> = (0..layout.logical_bytes())
            .map(|i| (i % 251) as u8)
            .collect();
        let mut tiled = vec![0xff; layout.storage_bytes()];
        assert!(layout.write_guest(&rows[..10], &mut tiled).is_err());
        assert!(tiled.iter().all(|&byte| byte == 0xff));
        layout.write_guest(&rows, &mut tiled).unwrap();
        assert_eq!(layout.read_guest(&tiled).unwrap(), rows);
        assert_eq!(
            tiled.iter().filter(|&&byte| byte == 0xff).count(),
            layout.storage_bytes() - layout.logical_bytes()
        );
    }
}
