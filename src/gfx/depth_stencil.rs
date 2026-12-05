//! Private uncompressed Raphael D32_FLOAT and S8 planes for the 2560×1440 guest view.

use super::graphics_ring;
use crate::amdgpu::{Buffer, DOMAIN_GTT, Device};
use crate::guest_stencil::{NativePattern, StencilLayout};
use crate::pm4::Stream;

pub const DEPTH_STENCIL_EXTENT: [u32; 2] = [2560, 1440];
pub const DEPTH_STENCIL_PIXELS: usize = WIDTH * HEIGHT;
const WIDTH: usize = DEPTH_STENCIL_EXTENT[0] as usize;
const HEIGHT: usize = DEPTH_STENCIL_EXTENT[1] as usize;
const LOGICAL_Z_BYTES: usize = DEPTH_STENCIL_PIXELS * 4;
const HISTORY_TILE_SIDE: usize = 8;
const HISTORY_TILE_COLUMNS: usize = WIDTH / HISTORY_TILE_SIDE;
const DEPTH_HISTORY_BYTES: usize = HISTORY_TILE_COLUMNS * (HEIGHT / HISTORY_TILE_SIDE) / 8;
const Z_BLOCK_SIDE: usize = 128;
const Z_BLOCK_BYTES: usize = 0x10000;
const Z_PAD_HEIGHT: usize = HEIGHT.next_multiple_of(Z_BLOCK_SIDE);
const Z_BYTES: usize = WIDTH.div_ceil(Z_BLOCK_SIDE) * (Z_PAD_HEIGHT / Z_BLOCK_SIDE) * Z_BLOCK_BYTES;
const GUARD_BYTES: usize = 0x10000;
const BYTE_GUARD: u8 = 0xa5;
const Z_PADDING: [u8; 4] = 0x3eaa_aaabu32.to_le_bytes();

/// Complete tightly packed top-down pixels copied from the native planes after a fence.
pub struct DepthStencilOutput {
    pub z32: Vec<u8>,
    pub s8: Vec<u8>,
}

/// Keep these private native planes across an ordered graphics batch. Both backing BOs must be
/// retained by every fence that uses them. Guest tiling and HTILE are handled by the caller.
pub struct NativeDepthStencil<'d> {
    depth_layout: DepthLayout,
    stencil_layout: StencilLayout,
    stencil_pattern: NativePattern,
    depth: Buffer<'d>,
    stencil: Buffer<'d>,
}

impl<'d> NativeDepthStencil<'d> {
    pub(crate) const DEPTH_HISTORY_BYTES: usize = DEPTH_HISTORY_BYTES;

    /// Upload fully expanded row-major D32_FLOAT (little endian) and S8 for the measured view.
    pub fn upload(device: &'d Device, z32: &[u8], s8: &[u8]) -> Result<Self, String> {
        if z32.len() != LOGICAL_Z_BYTES || s8.len() != DEPTH_STENCIL_PIXELS {
            return Err("native depth/stencil requires complete 2560x1440 logical planes".into());
        }
        graphics_ring(device)?;
        let config = device.gb_addr_cfg()?;
        let depth_layout = DepthLayout::new(config)?;
        let [width, height] = DEPTH_STENCIL_EXTENT;
        let stencil_layout = StencilLayout::new(width, height)?;
        let stencil_pattern = NativePattern::from_gb_addr_config(config)?;
        let mut depth = guarded_plane(device, Z_BYTES, Z_BLOCK_BYTES as u64)?;
        depth_layout.upload(z32, depth.try_bytes()?)?;
        let mut stencil =
            guarded_plane(device, stencil_layout.storage_bytes(), Z_BLOCK_BYTES as u64)?;
        upload_stencil(stencil_layout, stencil_pattern, s8, stencil.try_bytes()?);
        Ok(Self {
            depth_layout,
            stencil_layout,
            stencil_pattern,
            depth,
            stencil,
        })
    }

    /// Copy both planes after successful DB writeback and fence completion. Pending submissions
    /// prevent CPU access to their BOs. The caller must discard the planes after a failed draw.
    pub fn readback(&mut self) -> Result<DepthStencilOutput, String> {
        let z32 = self.read_depth()?;
        let stencil = guarded_payload(
            self.stencil.try_bytes()?,
            self.stencil_layout.storage_bytes(),
        )?;
        let s8 = read_stencil(self.stencil_layout, self.stencil_pattern, stencil)?;
        Ok(DepthStencilOutput { z32, s8 })
    }

    pub(super) fn read_depth(&mut self) -> Result<Vec<u8>, String> {
        let storage = guarded_payload(self.depth.try_bytes()?, Z_BYTES)?;
        self.depth_layout.read_rows(storage)
    }

    /// Record changed D32 tiles directly from the fenced native mapping.
    ///
    /// Each bit represents one 8x8 tile, in top-down row-major order. This ORs changes
    /// relative to the initial logical upload into the existing bitmap.
    pub(crate) fn record_intermediate_depth_tiles(
        &mut self,
        initial: &[u8],
        history: &mut [u8; DEPTH_HISTORY_BYTES],
    ) -> Result<(), String> {
        let storage = guarded_payload(self.depth.try_bytes()?, Z_BYTES)?;
        self.depth_layout
            .record_intermediate(initial, storage, history)
    }

    pub(super) fn buffers(&self) -> [&Buffer<'d>; 2] {
        [&self.depth, &self.stencil]
    }

    /// Emit only the attachment fields. Depth/stencil tests, write masks and shader controls
    /// are selected by the draw's own fixed-function profile.
    pub(super) fn bind(&self, stream: &mut Stream, stencil_writable: bool) {
        bind_planes(stream, self.depth.va, self.stencil.va, stencil_writable);
    }
}

pub(super) fn guarded_plane<'d>(
    device: &'d Device,
    bytes: usize,
    alignment: u64,
) -> Result<Buffer<'d>, String> {
    guarded_plane_initialized(device, bytes, alignment, &[])
}

pub(super) fn guarded_plane_initialized<'d>(
    device: &'d Device,
    bytes: usize,
    alignment: u64,
    contents: &[u8],
) -> Result<Buffer<'d>, String> {
    if contents.len() > bytes {
        return Err("native attachment contents exceed its payload".into());
    }
    let size = bytes
        .checked_add(GUARD_BYTES)
        .ok_or("native attachment guard would overflow its allocation size")?;
    let mut buffer = device.alloc_with_contents(size as u64, DOMAIN_GTT, contents)?;
    if buffer.va == 0
        || !buffer.va.is_multiple_of(alignment)
        || buffer
            .va
            .checked_add(buffer.size)
            .is_none_or(|end| end > 1 << 48)
    {
        return Err("invalid native attachment address".into());
    }
    buffer.try_bytes()?[bytes..].fill(BYTE_GUARD);
    Ok(buffer)
}

pub(super) fn guarded_payload(storage: &[u8], payload: usize) -> Result<&[u8], String> {
    let (data, guard) = storage
        .split_at_checked(payload)
        .ok_or("short native attachment storage")?;
    if guard.len() < GUARD_BYTES || guard.iter().any(|&value| value != BYTE_GUARD) {
        return Err("native attachment guard changed".into());
    }
    Ok(data)
}

fn upload_stencil(layout: StencilLayout, pattern: NativePattern, rows: &[u8], storage: &mut [u8]) {
    // The measured width is a multiple of the native tile width. The tail traversal
    // therefore covers every padding byte, including the last incomplete tile row.
    layout.for_each_native_tail_offset(pattern, |offset| storage[offset] = BYTE_GUARD);
    layout.for_each_native_offset(pattern, |linear, offset| storage[offset] = rows[linear]);
}

fn read_stencil(
    layout: StencilLayout,
    pattern: NativePattern,
    storage: &[u8],
) -> Result<Vec<u8>, String> {
    let mut intact = true;
    layout.for_each_native_tail_offset(pattern, |offset| intact &= storage[offset] == BYTE_GUARD);
    if !intact {
        return Err("native stencil padding changed".into());
    }
    let mut rows = vec![0; DEPTH_STENCIL_PIXELS];
    layout.for_each_native_offset(pattern, |linear, offset| rows[linear] = storage[offset]);
    Ok(rows)
}

// GFX10.3 no-HTILE fields from Mesa's ac_init_gfx9_ds_surface and radv_gfx6_emit_fb_ds_state.
fn bind_planes(stream: &mut Stream, z: u64, s8: u64, stencil_writable: bool) {
    const Z_INFO: u32 = 0x8000_0183; // Z32_FLOAT, 64KB_Z_X, ZRANGE_PRECISION
    const STENCIL_INFO: u32 = 0x181; // S8, 64KB_Z_X
    stream.set_context(0x028000, &[0x60, 1]); // disable compression
    stream.set_context(0x028008, &[u32::from(!stencil_writable) << 25]); // mip and slice zero
    stream.set_context(0x02800c, &[0, 0x0800_0000]);
    stream.set_context(0x028014, &[0]); // no HTILE
    stream.set_context(0x02801c, &[((HEIGHT - 1) << 16 | (WIDTH - 1)) as u32]);
    stream.set_context(0x02803c, &[1 << 28]); // RESOURCE_LEVEL
    let z_base = (z >> 8) as u32;
    let s_base = (s8 >> 8) as u32;
    let z_hi = (z >> 40) as u32;
    let s_hi = (s8 >> 40) as u32;
    stream.set_context(
        0x028040,
        &[Z_INFO, STENCIL_INFO, z_base, s_base, z_base, s_base],
    );
    stream.set_context(0x028068, &[z_hi, s_hi, z_hi, s_hi, 0]);
    stream.set_context(0x028abc, &[0]); // DB_HTILE_SURFACE
}

struct DepthLayout {
    x_offsets: Vec<usize>,
    y_offsets: Vec<usize>,
}

impl DepthLayout {
    fn new(config: u32) -> Result<Self, String> {
        let pipes = config & 7;
        let interleave = (config >> 3) & 7;
        let packers = (config >> 8) & 7;
        if pipes != 2 || interleave != 0 || packers > 1 {
            return Err(format!(
                "unsupported GFX1036 D32 GB_ADDR_CONFIG {config:#010x}"
            ));
        }
        // Byte-address contributions per global coordinate bit for one sample and slice,
        // evaluated from Mesa AddrLib's GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO 32bpp pattern.
        // Higher coordinate bits feed bank XOR even after crossing a 128-pixel block.
        const X_BITS: [usize; 9] = [4, 0x10, 0x40, 0x400, 0x200, 0x1100, 0x4000, 0x8000, 0x2000];
        const Y_BITS: [usize; 9] = [8, 0x20, 0x80, 0x800, 0x300, 0x2100, 0x8000, 0x4000, 0x1000];
        let axis = |point: usize, bits: [usize; 9]| {
            bits.iter().enumerate().fold(0, |sum, (bit, &address)| {
                sum ^ (address * (point >> bit & 1))
            })
        };
        Ok(Self {
            x_offsets: (0..WIDTH).map(|x| axis(x, X_BITS)).collect(),
            y_offsets: (0..Z_PAD_HEIGHT).map(|y| axis(y, Y_BITS)).collect(),
        })
    }

    fn row(&self, y: usize) -> impl Iterator<Item = usize> + '_ {
        let row = (y / Z_BLOCK_SIDE) * WIDTH.div_ceil(Z_BLOCK_SIDE);
        let y_bits = self.y_offsets[y];
        self.x_offsets
            .iter()
            .enumerate()
            .map(move |(x, &x_bits)| (row + x / Z_BLOCK_SIDE) * Z_BLOCK_BYTES + (x_bits ^ y_bits))
    }

    fn padding_offsets(&self) -> impl Iterator<Item = usize> + '_ {
        (HEIGHT..Z_PAD_HEIGHT).flat_map(|row| self.row(row))
    }

    fn upload(&self, logical: &[u8], storage: &mut [u8]) -> Result<(), String> {
        for (y, row) in logical.chunks_exact(WIDTH * 4).enumerate() {
            for (at, pixel) in self.row(y).zip(row.chunks_exact(4)) {
                let depth = f32::from_le_bytes(pixel.try_into().unwrap());
                if !(0.0..=1.0).contains(&depth) {
                    return Err("native attachment contains depth outside [0, 1]".into());
                }
                storage[at..at + 4].copy_from_slice(pixel);
            }
        }
        for at in self.padding_offsets() {
            storage[at..at + 4].copy_from_slice(&Z_PADDING);
        }
        Ok(())
    }

    fn record_intermediate(
        &self,
        initial: &[u8],
        storage: &[u8],
        history: &mut [u8; DEPTH_HISTORY_BYTES],
    ) -> Result<(), String> {
        if initial.len() != LOGICAL_Z_BYTES || storage.len() != Z_BYTES {
            return Err("incorrect intermediate D32 span".into());
        }
        if self
            .padding_offsets()
            .any(|at| storage[at..at + 4] != Z_PADDING)
        {
            return Err("native depth padding changed".into());
        }
        for (y, row) in initial.chunks_exact(WIDTH * 4).enumerate() {
            let tile_row = y / HISTORY_TILE_SIDE * HISTORY_TILE_COLUMNS;
            for (x, (at, old)) in self.row(y).zip(row.chunks_exact(4)).enumerate() {
                let word = u32::from_le_bytes(storage[at..at + 4].try_into().unwrap());
                if word > 0x3f80_0000 && word != 0x8000_0000 {
                    return Err("intermediate D32 lies outside normalized depth".into());
                }
                if word != u32::from_le_bytes(old.try_into().unwrap()) {
                    let tile = tile_row + x / HISTORY_TILE_SIDE;
                    history[tile / 8] |= 1 << (tile % 8);
                }
            }
        }
        Ok(())
    }

    fn read_rows(&self, storage: &[u8]) -> Result<Vec<u8>, String> {
        if self
            .padding_offsets()
            .any(|at| storage[at..at + 4] != Z_PADDING)
        {
            return Err("native depth padding changed".into());
        }
        let mut rows = Vec::with_capacity(LOGICAL_Z_BYTES);
        for y in 0..HEIGHT {
            for at in self.row(y) {
                rows.extend_from_slice(&storage[at..at + 4]);
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediate_depth_changes_survive_final_reversion() {
        let layout = DepthLayout::new(2).unwrap();
        let mut initial = vec![0; LOGICAL_Z_BYTES];
        let one = (WIDTH * 8 + 8) * 4;
        initial[one..one + 4].copy_from_slice(&1.0f32.to_le_bytes());
        let mut storage = vec![0; Z_BYTES];
        layout.upload(&initial, &mut storage).unwrap();

        let negative_zero_offset = layout.row(0).next().unwrap();
        let one_offset = layout.row(8).nth(8).unwrap();
        storage[negative_zero_offset..negative_zero_offset + 4]
            .copy_from_slice(&(-0.0f32).to_le_bytes());
        storage[one_offset..one_offset + 4].copy_from_slice(&0.5f32.to_le_bytes());
        let mut history = [0; DEPTH_HISTORY_BYTES];
        layout
            .record_intermediate(&initial, &storage, &mut history)
            .unwrap();

        layout.upload(&initial, &mut storage).unwrap();
        layout
            .record_intermediate(&initial, &storage, &mut history)
            .unwrap();
        let mut expected = [0; DEPTH_HISTORY_BYTES];
        let one_tile = HISTORY_TILE_COLUMNS + 1;
        expected[0] = 1;
        expected[one_tile / 8] |= 1 << (one_tile % 8);
        assert_eq!(history, expected);

        let padding = layout.padding_offsets().next().unwrap();
        storage[padding] ^= 1;
        assert!(
            layout
                .record_intermediate(&initial, &storage, &mut history)
                .is_err()
        );
        storage[padding] ^= 1;
        storage[negative_zero_offset..negative_zero_offset + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(
            layout
                .record_intermediate(&initial, &storage, &mut history)
                .is_err()
        );
    }

    #[test]
    fn exact_depth_layout_matches_raphael_addrlib() {
        let layout = DepthLayout::new(2).unwrap();
        let packer = DepthLayout::new(0x102).unwrap();
        assert_eq!(layout.x_offsets, packer.x_offsets);
        assert_eq!(layout.y_offsets, packer.y_offsets);
        let mut seen = vec![false; Z_BYTES / 4];
        let mut hash = 0xcbf29ce484222325u64;
        for y in 0..HEIGHT {
            for at in layout.row(y) {
                assert!(at < Z_BYTES && at.is_multiple_of(4));
                assert!(!std::mem::replace(&mut seen[at / 4], true));
                for byte in (at as u64).to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
        }
        assert_eq!(hash, 2996309274386415653);
        for at in layout.padding_offsets() {
            assert!(!std::mem::replace(&mut seen[at / 4], true));
        }
        assert!(seen.into_iter().all(|v| v));
        assert!(DepthLayout::new(0x202).is_err());
        assert!(DepthLayout::new(0x10a).is_err());
    }

    #[test]
    fn depth_and_stencil_readback_checks_native_padding_and_suffix_guards() {
        let depth_layout = DepthLayout::new(2).unwrap();
        let mut z = vec![BYTE_GUARD; Z_BYTES + GUARD_BYTES];
        let mut logical_z = vec![0; LOGICAL_Z_BYTES];
        logical_z[0..4].copy_from_slice(&0.25f32.to_le_bytes());
        logical_z[LOGICAL_Z_BYTES - 4..].copy_from_slice(&0.75f32.to_le_bytes());
        depth_layout.upload(&logical_z, &mut z).unwrap();
        assert_eq!(
            depth_layout
                .read_rows(guarded_payload(&z, Z_BYTES).unwrap())
                .unwrap(),
            logical_z
        );
        let bad_z = depth_layout.padding_offsets().next().unwrap();
        z[bad_z] ^= 1;
        assert!(
            depth_layout
                .read_rows(guarded_payload(&z, Z_BYTES).unwrap())
                .is_err()
        );
        z[Z_BYTES] ^= 1;
        assert!(guarded_payload(&z, Z_BYTES).is_err());

        let layout = StencilLayout::new(2560, 1440).unwrap();
        let pattern = NativePattern::from_gb_addr_config(2).unwrap();
        let bytes = layout.storage_bytes();
        assert_eq!(bytes, 0x3c0000);
        let mut s = vec![BYTE_GUARD; bytes + GUARD_BYTES];
        let logical_s = (0..DEPTH_STENCIL_PIXELS)
            .map(|index| (index % 251) as u8)
            .collect::<Vec<_>>();
        upload_stencil(layout, pattern, &logical_s, &mut s);
        assert_eq!(
            read_stencil(layout, pattern, guarded_payload(&s, bytes).unwrap()).unwrap(),
            logical_s
        );
        let mut changed = false;
        layout.for_each_native_tail_offset(pattern, |at| {
            if !changed {
                s[at] ^= 1;
                changed = true;
            }
        });
        assert!(changed);
        assert!(read_stencil(layout, pattern, guarded_payload(&s, bytes).unwrap()).is_err());
        s[bytes] ^= 1;
        assert!(guarded_payload(&s, bytes).is_err());
    }

    #[test]
    fn writable_stencil_changes_only_the_read_only_bit_in_the_attachment_view() {
        let mut original = Stream::default();
        let mut writable = Stream::default();
        for (stream, enable) in [(&mut original, false), (&mut writable, true)] {
            bind_planes(stream, 0x1110_5ef6_0000, 0x2210_5fe6_0000, enable);
            assert!(stream.dw.windows(8).any(|p| p
                == [
                    0xc0066900, 0x10, 0x80000183, 0x181, 0x105ef600, 0x105fe600, 0x105ef600,
                    0x105fe600,
                ]));
            assert!(
                stream
                    .dw
                    .windows(7)
                    .any(|p| p == [0xc0056900, 0x1a, 0x11, 0x22, 0x11, 0x22, 0])
            );
            assert!(
                stream
                    .dw
                    .windows(3)
                    .any(|p| p == [0xc0016900, 7, 0x059f09ff])
            );
        }
        assert_eq!(original.dw.len(), writable.dw.len());
        assert_eq!(
            original
                .dw
                .iter()
                .zip(&writable.dw)
                .filter(|(x, y)| x != y)
                .collect::<Vec<_>>(),
            vec![(&(1 << 25), &0)]
        );
    }
}
