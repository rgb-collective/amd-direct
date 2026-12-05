//! PS5 texture memory layouts.
//!
//! A PS5 texture descriptor (T#) names its memory layout with a 5-bit tile mode, which is the
//! GFX10 addrlib swizzle mode number:
//!
//! | mode | addrlib            | block  | use on the PS5              | same layout on other GFX10 parts      |
//! |------|--------------------|--------|-----------------------------|---------------------------------------|
//! | 0    | `ADDR_SW_LINEAR`   | none   | staging, small tables       | all                                   |
//! | 1    | `ADDR_SW_256B_S`   | 256 B  | small 2D textures           | all                                   |
//! | 5    | `ADDR_SW_4KB_S`    | 4 KiB  | 2D and 3D textures          | all                                   |
//! | 9    | `ADDR_SW_64KB_S`   | 64 KiB | 2D and 3D textures          | all                                   |
//! | 0x11 | `ADDR_SW_64KB_S_T` | 64 KiB | partially resident textures | those with 16 pipes, RB+ or not       |
//! | 0x18 | `ADDR_SW_64KB_Z_X` | 64 KiB | depth and stencil planes    | those with 16 pipes and no RB+        |
//! | 0x1b | `ADDR_SW_64KB_R_X` | 64 KiB | render targets              | those with 16 pipes and no RB+        |
//!
//! The "S" (standard) modes place an element inside its block by an interleave of its
//! coordinate bits that is the same on every GFX10 part. The "X" and "T" modes also XOR
//! coordinate bits into the pipe bits of the address (bits 8 and up), and which bits depends
//! on the part's pipe count and on whether it has RB+. The PS5 is a 16-pipe part without RB+.
//! The Raphael iGPU has RB+, so by addrlib's tables it places the texels of an X-mode surface
//! at other addresses: such memory has to be re-laid out for it ([`retile`]), into linear or an
//! S mode.
//!
//! This module holds the PS5's layouts ([`Layout`]), conversion between tiled memory and plain
//! rows of elements ([`detile`], [`tile`], [`retile`]), a table of the GFX10 image formats
//! ([`format`]) and a converter from the common colour formats to 8-bit RGB for viewing
//! ([`to_rgb8`]).
//!
//! An *element* is what the layout addresses: one texel, or one 4x4 block of a block-compressed
//! format. All coordinates, pitches and tail positions below count elements.
//!
//! Whole-surface layout, for a tiled mode:
//!
//! ```text
//! surface   = slice 0, slice 1, ...        one slice per array layer; for a 3D texture in an
//!                                          S mode one slice per block depth (a "block slice"),
//!                                          in an X mode one slice per depth plane
//! slice     = [tail block] mip n-1 ... mip 1, mip 0
//!                                          the levels that are too large for the tail, smallest
//!                                          first; the tail block holds all smaller levels
//! mip       = blocks in row-major order, pitch and height padded to whole blocks
//! block     = elements at `block_offset(x, y, z)`
//! ```
//!
//! and for linear: slices of `mip n-1 ... mip 0`, each mip plain rows with the pitch padded to
//! 256 bytes.
//!
//! Not covered: multisampled surfaces, and the metadata surfaces (DCC, HTILE, CMASK, FMASK).

mod format;
pub use format::*;

#[cfg(test)]
mod addrlib_rows;
#[cfg(test)]
mod addrlib_vectors;
#[cfg(test)]
mod kyty_vectors;
#[cfg(test)]
mod tests;

/// `ADDR_SW_LINEAR`.
pub const LINEAR: u32 = 0;
/// `ADDR_SW_256B_S`.
pub const S_256B: u32 = 1;
/// `ADDR_SW_4KB_S`.
pub const S_4KB: u32 = 5;
/// `ADDR_SW_64KB_S`.
pub const S_64KB: u32 = 9;
/// `ADDR_SW_64KB_S_T`, the PS5's partially-resident-texture mode.
pub const S_T_64KB: u32 = 0x11;
/// `ADDR_SW_64KB_Z_X`, the PS5's depth mode.
pub const Z_X_64KB: u32 = 0x18;
/// `ADDR_SW_64KB_R_X`, the PS5's render-target mode.
pub const R_X_64KB: u32 = 0x1b;

/// The tile modes the PS5 uses.
pub const MODES: [u32; 7] = [LINEAR, S_256B, S_4KB, S_64KB, S_T_64KB, Z_X_64KB, R_X_64KB];

pub fn mode_name(mode: u32) -> &'static str {
    match mode {
        LINEAR => "LINEAR",
        S_256B => "256B_S",
        S_4KB => "4KB_S",
        S_64KB => "64KB_S",
        S_T_64KB => "64KB_S_T",
        Z_X_64KB => "64KB_Z_X",
        R_X_64KB => "64KB_R_X",
        _ => "?",
    }
}

/// True for the modes a GFX10 part with any pipe configuration addresses like the PS5 does.
pub fn same_on_every_gfx10(mode: u32) -> bool {
    matches!(mode, LINEAR | S_256B | S_4KB | S_64KB)
}

/// The in-block element orders. A tile mode selects one by whether the texture is a volume:
/// the S modes use thick blocks (blocks with depth) for 3D textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    S256,
    S4K,
    S4K3D,
    S64K,
    S64K3D,
    Prt,
    Prt3D,
    RenderTarget,
    Depth,
}

pub const FAMILIES: [Family; 9] = [
    Family::S256,
    Family::S4K,
    Family::S4K3D,
    Family::S64K,
    Family::S64K3D,
    Family::Prt,
    Family::Prt3D,
    Family::RenderTarget,
    Family::Depth,
];

impl Family {
    /// The family a tile mode uses; `None` for linear.
    pub fn of(mode: u32, volume: bool) -> Result<Option<Family>, String> {
        Ok(Some(match (mode, volume) {
            (LINEAR, _) => return Ok(None),
            (S_256B, false) => Family::S256,
            (S_256B, true) => return Err("256B_S has no 3D form".into()),
            (S_4KB, false) => Family::S4K,
            (S_4KB, true) => Family::S4K3D,
            (S_64KB, false) => Family::S64K,
            (S_64KB, true) => Family::S64K3D,
            (S_T_64KB, false) => Family::Prt,
            (S_T_64KB, true) => Family::Prt3D,
            (Z_X_64KB, _) => Family::Depth,
            (R_X_64KB, _) => Family::RenderTarget,
            _ => return Err(format!("tile mode {mode:#x} is not one the PS5 uses")),
        }))
    }

    pub fn name(self) -> &'static str {
        match self {
            Family::S256 => "S256",
            Family::S4K => "S4K",
            Family::S4K3D => "S4K3D",
            Family::S64K => "S64K",
            Family::S64K3D => "S64K3D",
            Family::Prt => "Prt",
            Family::Prt3D => "Prt3D",
            Family::RenderTarget => "RenderTarget",
            Family::Depth => "Depth",
        }
    }

    /// Thick blocks hold several depth planes of a 3D texture.
    pub fn thick(self) -> bool {
        matches!(self, Family::S4K3D | Family::S64K3D | Family::Prt3D)
    }

    /// The X modes: the slice number (array layer or depth plane) is XORed into the pipe bits,
    /// and so is the surface's pipe-bank XOR value.
    pub fn slice_xor(self) -> bool {
        matches!(self, Family::RenderTarget | Family::Depth)
    }

    fn block_size(self) -> u32 {
        match self {
            Family::S256 => 256,
            Family::S4K | Family::S4K3D => 4096,
            _ => 65536,
        }
    }

    /// log2 of the block's width, height and depth in elements, by log2 of the element size.
    fn log2_dims(self) -> &'static [[u8; 3]; 5] {
        const THIN_256B: [[u8; 3]; 5] = [[4, 4, 0], [4, 3, 0], [3, 3, 0], [3, 2, 0], [2, 2, 0]];
        const THIN_4KB: [[u8; 3]; 5] = [[6, 6, 0], [6, 5, 0], [5, 5, 0], [5, 4, 0], [4, 4, 0]];
        const THIN_64KB: [[u8; 3]; 5] = [[8, 8, 0], [8, 7, 0], [7, 7, 0], [7, 6, 0], [6, 6, 0]];
        const THICK_4KB: [[u8; 3]; 5] = [[4, 4, 4], [3, 4, 4], [3, 4, 3], [3, 3, 3], [2, 3, 3]];
        const THICK_64KB: [[u8; 3]; 5] = [[6, 5, 5], [5, 5, 5], [5, 5, 4], [5, 4, 4], [4, 4, 4]];
        match self {
            Family::S256 => &THIN_256B,
            Family::S4K => &THIN_4KB,
            Family::S4K3D => &THICK_4KB,
            Family::S64K | Family::Prt | Family::RenderTarget | Family::Depth => &THIN_64KB,
            Family::S64K3D | Family::Prt3D => &THICK_64KB,
        }
    }

    /// The largest element this family is defined for.
    fn max_bytes(self) -> u32 {
        if self == Family::Depth { 8 } else { 16 }
    }
}

/// One block of a tiled layout: `size` bytes holding `width * height * depth` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub family: Family,
    /// Bytes per element: 1, 2, 4, 8 or 16.
    pub bytes: u32,
    pub size: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Block {
    pub fn new(family: Family, bytes: u32) -> Result<Block, String> {
        if !bytes.is_power_of_two() || bytes > family.max_bytes() {
            return Err(format!("{} has no layout for {bytes}-byte elements", family.name()));
        }
        let [w, h, d] = family.log2_dims()[bytes.trailing_zeros() as usize];
        Ok(Block { family, bytes, size: family.block_size(), width: 1 << w, height: 1 << h, depth: 1 << d })
    }

    /// Byte offset, inside its block, of the element at (x, y, z) of a level. Which block that
    /// is follows from the coordinates divided by the block's size.
    ///
    /// For the S and T modes only the position inside the block matters: x, y and (for a thick
    /// block) z are taken modulo the block's width, height and depth.
    ///
    /// The X modes are different. Their pipe bits (address bits 8 to 11) are
    /// `x3^y3^z3, x4^y4^z2, x6^y5^z1, x5^y6^z0` at every element size, where z is the slice
    /// number (array layer, or depth plane of a 3D texture). A block of 8-byte elements is
    /// only 64 rows high and one of 16-byte elements 64 by 64, so y6 (and x6) are bits of the
    /// block's position: the same position inside two neighbouring blocks is at different
    /// offsets. x and y must therefore be the level's coordinates, not reduced to the block.
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u32 {
        let log2 = self.bytes.trailing_zeros();
        if self.family.slice_xor() {
            let in_plane = if self.family == Family::Depth { depth(x, y, log2) } else { render_target(x, y, log2) };
            return in_plane ^ slice_xor(z);
        }
        let (x, y) = (x & (self.width - 1), y & (self.height - 1));
        match self.family {
            Family::S256 => s4k(x, y, log2) & 0xff,
            Family::S4K => s4k(x, y, log2),
            Family::S4K3D => s4k_3d(x, y, z & (self.depth - 1), log2),
            Family::S64K => s64k(x, y, log2),
            Family::S64K3D => s64k_3d(x, y, z & (self.depth - 1), log2),
            Family::Prt => {
                const SOURCES: [[u32; 4]; 5] = [[7, 7, 6, 6], [7, 6, 6, 5], [6, 6, 5, 5], [6, 5, 5, 4], [5, 5, 4, 4]];
                let s = SOURCES[log2 as usize];
                s64k(x, y, log2) ^ bit(x, s[0], 8) ^ bit(y, s[1], 9) ^ bit(x, s[2], 10) ^ bit(y, s[3], 11)
            }
            Family::Prt3D => {
                const SOURCES: [[u32; 4]; 5] = [[4, 5, 4, 4], [4, 4, 3, 4], [4, 4, 3, 3], [3, 4, 3, 3], [3, 3, 2, 3]];
                let s = SOURCES[log2 as usize];
                let z = z & (self.depth - 1);
                s64k_3d(x, y, z, log2) ^ bit(y, s[0], 10) ^ bit(x, s[1], 10) ^ bit(x, s[2], 11) ^ bit(z, s[3], 11)
            }
            Family::RenderTarget | Family::Depth => unreachable!(),
        }
    }

    /// The periods of `offset` in x, y and z: the block's size, except for the X modes, whose
    /// equations read x and y up to bit 7 and four bits of the slice number.
    fn periods(&self) -> [u32; 3] {
        if self.family.slice_xor() { [256, 256, 16] } else { [self.width, self.height, self.depth] }
    }
}

/// The coordinate bits that `mask` selects once the coordinate is shifted left.
fn m(v: u32, shift: u32, mask: u32) -> u32 {
    (v << shift) & mask
}

/// One coordinate bit moved to an address bit.
fn bit(v: u32, source: u32, destination: u32) -> u32 {
    ((v >> source) & 1) << destination
}

/// 4KB_S, 2D. Its low eight bits are 256B_S.
fn s4k(x: u32, y: u32, log2: u32) -> u32 {
    match log2 {
        0 => m(y, 4, 0x1f0) ^ m(y, 5, 0x400) ^ (x & 0x00f) ^ m(x, 5, 0x200) ^ m(x, 6, 0x800),
        1 => {
            m(y, 4, 0x070)
                ^ m(y, 5, 0x100)
                ^ m(y, 6, 0x400)
                ^ m(x, 1, 0x00e)
                ^ m(x, 4, 0x080)
                ^ m(x, 5, 0x200)
                ^ m(x, 6, 0x800)
        }
        2 => {
            m(y, 4, 0x070)
                ^ m(y, 5, 0x100)
                ^ m(y, 6, 0x400)
                ^ m(x, 2, 0x00c)
                ^ m(x, 5, 0x080)
                ^ m(x, 6, 0x200)
                ^ m(x, 7, 0x800)
        }
        3 => {
            m(y, 4, 0x030)
                ^ m(y, 6, 0x100)
                ^ m(y, 7, 0x400)
                ^ m(x, 3, 0x008)
                ^ m(x, 5, 0x0c0)
                ^ m(x, 6, 0x200)
                ^ m(x, 7, 0x800)
        }
        _ => m(y, 4, 0x030) ^ m(y, 6, 0x100) ^ m(y, 7, 0x400) ^ m(x, 6, 0x0c0) ^ m(x, 7, 0x200) ^ m(x, 8, 0x800),
    }
}

/// 64KB_S, 2D: the 4KB_S order with address bits 12 to 15 taken from y, x, y, x.
fn s64k(x: u32, y: u32, log2: u32) -> u32 {
    const SOURCES: [[u32; 4]; 5] = [[6, 6, 7, 7], [5, 6, 6, 7], [5, 5, 6, 6], [4, 5, 5, 6], [4, 4, 5, 5]];
    let s = SOURCES[log2 as usize];
    s4k(x, y, log2) ^ bit(y, s[0], 12) ^ bit(x, s[1], 13) ^ bit(y, s[2], 14) ^ bit(x, s[3], 15)
}

/// 4KB_S, 3D (thick).
fn s4k_3d(x: u32, y: u32, z: u32, log2: u32) -> u32 {
    let z_low = m(z, 2, 0x004) ^ m(z, 3, 0x010) ^ m(z, 5, 0x080) ^ m(z, 7, 0x400);
    let z_high = m(z, 4, 0x010) ^ m(z, 6, 0x080) ^ m(z, 8, 0x400);
    let y_low = m(y, 3, 0x008) ^ m(y, 4, 0x020) ^ m(y, 6, 0x100) ^ m(y, 8, 0x800);
    let y_high = m(y, 5, 0x020) ^ m(y, 7, 0x100) ^ m(y, 9, 0x800);
    match log2 {
        0 => (x & 0x003) ^ m(x, 4, 0x040) ^ m(x, 6, 0x200) ^ y_low ^ z_low,
        1 => m(x, 1, 0x002) ^ m(x, 5, 0x040) ^ m(x, 7, 0x200) ^ y_low ^ z_low,
        2 => m(x, 2, 0x004) ^ m(x, 5, 0x040) ^ m(x, 7, 0x200) ^ y_low ^ z_high,
        3 => m(x, 3, 0x008) ^ m(x, 5, 0x040) ^ m(x, 7, 0x200) ^ y_high ^ z_high,
        _ => m(x, 6, 0x040) ^ m(x, 8, 0x200) ^ y_high ^ z_high,
    }
}

/// 64KB_S, 3D (thick): the thick 4KB order with address bits 12 to 15 taken from x, z, y, x.
fn s64k_3d(x: u32, y: u32, z: u32, log2: u32) -> u32 {
    const SOURCES: [[u32; 4]; 5] = [[4, 4, 4, 5], [3, 4, 4, 4], [3, 3, 4, 4], [3, 3, 3, 4], [2, 3, 3, 3]];
    let s = SOURCES[log2 as usize];
    s4k_3d(x, y, z, log2) ^ bit(x, s[0], 12) ^ bit(z, s[1], 13) ^ bit(y, s[2], 14) ^ bit(x, s[3], 15)
}

/// 64KB_R_X at 16 pipes without RB+, one sample. x and y are level coordinates; bits up to 7
/// are read, which for the larger elements reach beyond the block.
fn render_target(x: u32, y: u32, log2: u32) -> u32 {
    match log2 {
        0 => {
            m(y, 2, 0x0008)
                ^ m(y, 4, 0x0010)
                ^ m(y, 3, 0x00a0)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 6, 0x1000)
                ^ m(y, 7, 0x4000)
                ^ (x & 0x0007)
                ^ m(x, 3, 0x0040)
                ^ m(x, 5, 0x0300)
                ^ m(x, 4, 0x0400)
                ^ m(x, 6, 0x0800)
                ^ m(x, 7, 0x2000)
                ^ m(x, 8, 0x8000)
        }
        1 => {
            m(y, 4, 0x0070)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 8, 0x5000)
                ^ m(x, 1, 0x000e)
                ^ m(x, 4, 0x0480)
                ^ m(x, 5, 0x0300)
                ^ m(x, 6, 0x0800)
                ^ m(x, 7, 0x2000)
                ^ m(x, 8, 0x8000)
        }
        2 => {
            m(y, 4, 0x0070)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 9, 0x1000)
                ^ m(y, 8, 0x4000)
                ^ m(x, 2, 0x000c)
                ^ m(x, 5, 0x0380)
                ^ m(x, 4, 0x0400)
                ^ m(x, 6, 0x0800)
                ^ m(x, 9, 0xa000)
        }
        3 => {
            m(y, 4, 0x0010)
                ^ m(y, 6, 0x0080)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 10, 0x5000)
                ^ m(x, 3, 0x0008)
                ^ m(x, 4, 0x0460)
                ^ m(x, 5, 0x0300)
                ^ m(x, 6, 0x0800)
                ^ m(x, 10, 0x2000)
                ^ m(x, 9, 0x8000)
        }
        _ => {
            m(x, 4, 0x0410)
                ^ m(x, 5, 0x0340)
                ^ m(x, 6, 0x0800)
                ^ m(x, 11, 0xa000)
                ^ m(y, 5, 0x0f20)
                ^ m(y, 6, 0x0080)
                ^ m(y, 10, 0x1000)
                ^ m(y, 11, 0x4000)
        }
    }
}

/// 64KB_Z_X at 16 pipes without RB+, one sample, for elements up to 8 bytes. x and y as for
/// `render_target`.
fn depth(x: u32, y: u32, log2: u32) -> u32 {
    match log2 {
        0 => {
            (x & 0x0001)
                ^ m(x, 1, 0x0004)
                ^ m(x, 2, 0x0010)
                ^ m(x, 3, 0x0040)
                ^ m(x, 5, 0x0300)
                ^ m(x, 4, 0x0400)
                ^ m(x, 6, 0x0800)
                ^ m(x, 7, 0x2000)
                ^ m(x, 8, 0x8000)
                ^ m(y, 1, 0x0002)
                ^ m(y, 2, 0x0008)
                ^ m(y, 3, 0x00a0)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 6, 0x1000)
                ^ m(y, 7, 0x4000)
        }
        1 => {
            m(x, 1, 0x0002)
                ^ m(x, 2, 0x0008)
                ^ m(x, 3, 0x0020)
                ^ m(x, 4, 0x0480)
                ^ m(x, 5, 0x0300)
                ^ m(x, 6, 0x0800)
                ^ m(x, 7, 0x2000)
                ^ m(x, 8, 0x8000)
                ^ m(y, 2, 0x0004)
                ^ m(y, 3, 0x0010)
                ^ m(y, 4, 0x0040)
                ^ m(y, 5, 0x0f00)
                ^ m(y, 8, 0x5000)
        }
        2 => {
            m(x, 2, 0x0004)
                ^ m(x, 3, 0x0010)
                ^ m(x, 4, 0x0440)
                ^ m(x, 5, 0x0300)
                ^ m(x, 6, 0x0800)
                ^ m(x, 9, 0xa000)
                ^ m(y, 3, 0x0008)
                ^ m(y, 4, 0x0020)
                ^ m(y, 5, 0x0f80)
                ^ m(y, 9, 0x1000)
                ^ m(y, 8, 0x4000)
        }
        _ => {
            m(x, 3, 0x0008)
                ^ m(x, 4, 0x0420)
                ^ m(x, 5, 0x0380)
                ^ m(x, 6, 0x0800)
                ^ m(x, 10, 0x2000)
                ^ m(x, 9, 0x8000)
                ^ m(y, 4, 0x0010)
                ^ m(y, 5, 0x0f40)
                ^ m(y, 10, 0x5000)
        }
    }
}

/// The X modes XOR the slice number, bit-reversed over four bits, into address bits 8 to 11.
fn slice_xor(z: u32) -> u32 {
    ((z & 8) << 5) ^ ((z & 4) << 7) ^ ((z & 2) << 9) ^ ((z & 1) << 11)
}

/// Where the levels that share the tail block sit inside it, as element coordinates, first
/// tail level first. Indexed by log2 of the element size. The number of entries is the
/// largest number of levels the tail can hold.
fn tail_locations(family: Family, log2: usize) -> Option<&'static [[u32; 2]]> {
    #[rustfmt::skip]
    const THIN_4KB: [[[u32; 2]; 8]; 5] = [
        [[32, 0], [16, 32], [0, 48], [0, 32], [16, 16], [16, 0], [0, 16], [0, 0]],
        [[32, 0], [16, 16], [0, 24], [0, 16], [16, 8], [16, 0], [0, 8], [0, 0]],
        [[16, 0], [8, 16], [0, 24], [0, 16], [8, 8], [8, 0], [0, 8], [0, 0]],
        [[16, 0], [8, 8], [0, 12], [0, 8], [8, 4], [8, 0], [0, 4], [0, 0]],
        [[8, 0], [4, 8], [0, 12], [0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
    ];
    #[rustfmt::skip]
    const THIN_64KB: [[[u32; 2]; 12]; 5] = [
        [[128, 0], [0, 128], [64, 0], [0, 64], [32, 0], [16, 32], [0, 48], [0, 32], [16, 16], [16, 0], [0, 16], [0, 0]],
        [[128, 0], [0, 64], [64, 0], [0, 32], [32, 0], [16, 16], [0, 24], [0, 16], [16, 8], [16, 0], [0, 8], [0, 0]],
        [[64, 0], [0, 64], [32, 0], [0, 32], [16, 0], [8, 16], [0, 24], [0, 16], [8, 8], [8, 0], [0, 8], [0, 0]],
        [[64, 0], [0, 32], [32, 0], [0, 16], [16, 0], [8, 8], [0, 12], [0, 8], [8, 4], [8, 0], [0, 4], [0, 0]],
        [[32, 0], [0, 32], [16, 0], [0, 16], [8, 0], [4, 8], [0, 12], [0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
    ];
    #[rustfmt::skip]
    const THICK_64KB: [[[u32; 2]; 10]; 5] = [
        [[32, 0], [0, 16], [16, 0], [8, 8], [0, 12], [0, 8], [8, 4], [8, 0], [0, 4], [0, 0]],
        [[16, 0], [0, 16], [8, 0], [4, 8], [0, 12], [0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
        [[16, 0], [0, 16], [8, 0], [4, 8], [0, 12], [0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
        [[16, 0], [0, 8], [8, 0], [4, 4], [0, 6], [0, 4], [4, 2], [4, 0], [0, 2], [0, 0]],
        [[8, 0], [0, 8], [4, 0], [2, 4], [0, 6], [0, 4], [2, 2], [2, 0], [0, 2], [0, 0]],
    ];
    #[rustfmt::skip]
    const THICK_4KB: [[[u32; 2]; 5]; 5] = [
        [[0, 8], [8, 4], [8, 0], [0, 4], [0, 0]],
        [[0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
        [[0, 8], [4, 4], [4, 0], [0, 4], [0, 0]],
        [[0, 4], [4, 2], [4, 0], [0, 2], [0, 0]],
        [[0, 4], [2, 2], [2, 0], [0, 2], [0, 0]],
    ];
    Some(match family {
        Family::S256 => return None,
        Family::S4K => &THIN_4KB[log2],
        Family::S4K3D => &THICK_4KB[log2],
        Family::S64K3D | Family::Prt3D => &THICK_64KB[log2],
        Family::S64K | Family::Prt | Family::RenderTarget | Family::Depth => &THIN_64KB[log2],
    })
}

/// The largest level, in elements, that may start the tail. Half a block: the half is taken
/// off the height of a thick 4 KiB block and off the width of every other block. Depth
/// surfaces with 1- and 2-byte elements use the limits of the 4-byte block.
fn tail_limits(block: &Block) -> Option<(u32, u32)> {
    Some(match block.family {
        Family::S256 => return None,
        Family::S4K3D => (block.width, block.height >> 1),
        Family::Depth if block.bytes < 4 => (64, 128),
        _ => (block.width >> 1, block.height),
    })
}

fn shift_ceil(value: u32, shift: u32) -> u32 {
    ((value as u64 + (1u64 << shift) - 1) >> shift) as u32
}

fn align(value: u32, to: u32) -> u32 {
    (value + to - 1) & !(to - 1)
}

/// What a layout needs to know about a texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Surface {
    /// Tile mode, as in the T#: one of [`MODES`].
    pub mode: u32,
    /// Bytes per element: 1, 2, 4, 8 or 16.
    pub bytes: u32,
    /// Texels along each edge of an element: 1, or 4 for block-compressed formats.
    pub texels: u32,
    /// Level 0 size in texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture; 1 otherwise.
    pub depth: u32,
    /// Array layers (six per cube); 1 for a 3D texture.
    pub layers: u32,
    /// Mip levels in memory, 1 to 16.
    pub levels: u32,
    /// 3D texture.
    pub volume: bool,
    /// The X modes only: the surface's pipe-bank XOR value, as addrlib defines it (pipe bits
    /// 3:0, bank bits 7:6). On GFX10 a descriptor carries it in the low byte of its base
    /// address field, below the 64 KiB alignment of the surface. Zero unless a descriptor
    /// says otherwise.
    pub pipe_bank_xor: u32,
}

impl Surface {
    /// A 2D texture or array (`layers` of them; a cube has six per cube).
    pub fn new_2d(mode: u32, format: &Format, width: u32, height: u32, layers: u32, levels: u32) -> Surface {
        Surface {
            mode,
            bytes: format.bytes,
            texels: format.texels,
            width,
            height,
            depth: 1,
            layers,
            levels,
            volume: false,
            pipe_bank_xor: 0,
        }
    }

    /// A 3D texture.
    pub fn new_3d(mode: u32, format: &Format, width: u32, height: u32, depth: u32, levels: u32) -> Surface {
        Surface {
            mode,
            bytes: format.bytes,
            texels: format.texels,
            width,
            height,
            depth,
            layers: 1,
            levels,
            volume: true,
            pipe_bank_xor: 0,
        }
    }

    /// The same texture in another tile mode.
    pub fn with_mode(&self, mode: u32) -> Surface {
        Surface { mode, pipe_bank_xor: 0, ..self.clone() }
    }

    /// Size of a level in texels: (width, height, depth).
    pub fn level_texels(&self, level: u32) -> (u32, u32, u32) {
        (
            (self.width >> level).max(1),
            (self.height >> level).max(1),
            if self.volume { (self.depth >> level).max(1) } else { 1 },
        )
    }

    /// Zero-filled levels of the right shape, for filling in and handing to [`tile`].
    pub fn blank_levels(&self) -> Result<Vec<Level>, String> {
        let layout = Layout::new(self)?;
        Ok(layout.mips.iter().map(|mip| mip.blank(self)).collect())
    }
}

/// One mip level of a [`Layout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mip {
    /// Byte offset of the level inside a slice. All levels in the tail have offset 0.
    pub offset: u64,
    /// Bytes the level occupies in one slice: its padded size, or the block size for a level
    /// in the tail (which shares that block).
    pub size: u64,
    /// Padded width and height in elements. For a level in the tail these are the block's.
    pub pitch: u32,
    pub rows_padded: u32,
    /// Position inside the tail block, in elements; 0 for levels outside the tail.
    pub tail_x: u32,
    pub tail_y: u32,
    pub in_tail: bool,
    /// The level's real size: texels, elements, and depth planes (1 unless a 3D texture).
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
    pub depth: u32,
}

impl Mip {
    /// Slices of linear data this level has: array layers, or its depth planes.
    fn slices(&self, surface: &Surface) -> u32 {
        if surface.volume { self.depth } else { surface.layers }
    }

    fn blank(&self, surface: &Surface) -> Level {
        let slices = self.slices(surface);
        Level {
            width: self.width,
            height: self.height,
            cols: self.cols,
            rows: self.rows,
            slices,
            bytes: surface.bytes,
            data: vec![0; slices as usize * self.rows as usize * self.cols as usize * surface.bytes as usize],
        }
    }
}

/// Where every element of a texture is in PS5 memory.
#[derive(Clone, Debug)]
pub struct Layout {
    pub surface: Surface,
    /// `None` for linear.
    pub block: Option<Block>,
    /// First level stored in the tail block; equal to the level count when there is no tail.
    pub first_tail_level: u32,
    /// Bytes from one slice to the next.
    pub slice_size: u64,
    /// Slices in memory: array layers; for a 3D texture depth planes (linear and the X modes)
    /// or block slices (thick blocks).
    pub slices: u32,
    pub total_size: u64,
    /// Required alignment of the base address: the block size, or 256 for linear.
    pub base_align: u32,
    pub mips: Vec<Mip>,
    /// In-block offset contribution of each x, y and z, XORed together. Each table covers one
    /// period of the block's equation.
    xs: Vec<u32>,
    ys: Vec<u32>,
    zs: Vec<u32>,
    /// XORed into every in-block offset (the pipe-bank XOR, already shifted and masked).
    xor: u32,
}

impl Layout {
    pub fn new(surface: &Surface) -> Result<Layout, String> {
        let s = surface;
        if s.width == 0 || s.height == 0 || s.depth == 0 || s.layers == 0 {
            return Err("a texture dimension is zero".into());
        }
        if s.width > 16384 || s.height > 16384 || s.depth > 8192 || s.layers > 8192 {
            return Err("a texture dimension is beyond what a T# can express".into());
        }
        if s.levels == 0 || s.levels > 16 {
            return Err(format!("{} mip levels", s.levels));
        }
        if s.volume && s.layers != 1 || !s.volume && s.depth != 1 {
            return Err("a 3D texture has one layer, any other texture depth 1".into());
        }
        if !s.bytes.is_power_of_two() || s.bytes > 16 {
            return Err(format!("{}-byte elements have no layout", s.bytes));
        }
        if s.texels != 1 && s.texels != 4 {
            return Err(format!("{0}x{0}-texel elements have no layout", s.texels));
        }
        let family = Family::of(s.mode, s.volume)?;
        if family == Some(Family::Depth) && s.texels != 1 {
            return Err("block-compressed formats have no depth layout".into());
        }
        // Element counts of level 0.
        let cols0 = s.width.div_ceil(s.texels);
        let rows0 = s.height.div_ceil(s.texels);
        let real = |level: u32, pitch: u32, rows_padded: u32, offset: u64, size: u64| {
            let (width, height, depth) = s.level_texels(level);
            Mip {
                offset,
                size,
                pitch,
                rows_padded,
                tail_x: 0,
                tail_y: 0,
                in_tail: false,
                width,
                height,
                cols: width.div_ceil(s.texels),
                rows: height.div_ceil(s.texels),
                depth,
            }
        };
        let mut mips = vec![None; s.levels as usize];

        let Some(family) = family else {
            // Linear: every level is plain rows with the pitch padded to 256 bytes, the smallest
            // level first. A slice (array layer or depth plane) holds one row set of every level.
            let pitch_align = 256 / s.bytes;
            let mut offset = 0u64;
            for level in (0..s.levels).rev() {
                let pitch = align(shift_ceil(cols0, level), pitch_align);
                let rows = shift_ceil(rows0, level);
                let size = pitch as u64 * rows as u64 * s.bytes as u64;
                mips[level as usize] = Some(real(level, pitch, rows, offset, size));
                offset += size;
            }
            let slices = if s.volume { s.depth } else { s.layers };
            return Ok(Layout {
                surface: s.clone(),
                block: None,
                first_tail_level: s.levels,
                slice_size: offset,
                slices,
                total_size: offset * slices as u64,
                base_align: 256,
                mips: mips.into_iter().map(Option::unwrap).collect(),
                xs: Vec::new(),
                ys: Vec::new(),
                zs: Vec::new(),
                xor: 0,
            });
        };

        let block = Block::new(family, s.bytes)?;
        let log2 = s.bytes.trailing_zeros() as usize;
        let tail = tail_locations(family, log2);
        // The tail starts at the first level that fits its limits with few enough levels left.
        let mut first_tail_level = s.levels;
        if let (Some(locations), Some((width_limit, height_limit))) = (tail, tail_limits(&block)) {
            if s.levels > 1 {
                for level in 0..s.levels {
                    if shift_ceil(cols0, level) <= width_limit
                        && shift_ceil(rows0, level) <= height_limit
                        && (s.levels - level) as usize <= locations.len()
                    {
                        first_tail_level = level;
                        break;
                    }
                }
            }
        }
        // The tail block starts a slice; the larger levels follow it from the smallest up.
        let mut offset = if first_tail_level < s.levels { block.size as u64 } else { 0 };
        for level in (0..s.levels).rev() {
            if level >= first_tail_level {
                let [tail_x, tail_y] = tail.unwrap()[(level - first_tail_level) as usize];
                let mut mip = real(level, block.width, block.height, 0, block.size as u64);
                (mip.tail_x, mip.tail_y, mip.in_tail) = (tail_x, tail_y, true);
                if mip.cols + tail_x > block.width || mip.rows + tail_y > block.height {
                    return Err(format!("level {level} does not fit its place in the tail block"));
                }
                mips[level as usize] = Some(mip);
                continue;
            }
            let pitch = align(shift_ceil(cols0, level), block.width);
            let rows_padded = align(shift_ceil(rows0, level), block.height);
            let size = block.depth as u64 * pitch as u64 * rows_padded as u64 * s.bytes as u64;
            mips[level as usize] = Some(real(level, pitch, rows_padded, offset, size));
            offset += size;
        }
        let slices = if s.volume { s.depth.div_ceil(block.depth) } else { s.layers };
        // Pipe bits are address bits 8 to 11 (16 pipes above a 256-byte pipe interleave), two
        // column bits follow, and the two bank bits a 64 KiB block has room for are bits 14, 15.
        let xor = if family.slice_xor() { ((s.pipe_bank_xor & 0xcf) << 8) & 0xffff } else { 0 };
        Ok(Layout {
            surface: s.clone(),
            block: Some(block),
            first_tail_level,
            slice_size: offset,
            slices,
            total_size: offset * slices as u64,
            base_align: block.size,
            mips: mips.into_iter().map(Option::unwrap).collect(),
            xs: (0..block.periods()[0]).map(|x| block.offset(x, 0, 0)).collect(),
            ys: (0..block.periods()[1]).map(|y| block.offset(0, y, 0)).collect(),
            zs: (0..block.periods()[2]).map(|z| block.offset(0, 0, z)).collect(),
            xor,
        })
    }

    /// Byte offset, from the start of the texture, of element (x, y) of slice z of a level.
    /// z is the array layer, or the depth plane of a 3D texture.
    pub fn offset(&self, level: u32, x: u32, y: u32, z: u32) -> u64 {
        let mip = &self.mips[level as usize];
        let Some(block) = &self.block else {
            return z as u64 * self.slice_size
                + mip.offset
                + (y as u64 * mip.pitch as u64 + x as u64) * self.surface.bytes as u64;
        };
        combine(self.row_base(mip, block, y, z), self.in_row(mip, block, x), block.size as u64 - 1)
    }

    /// The part of an element's offset that is the same along a row, less the x terms.
    fn row_base(&self, mip: &Mip, block: &Block, y: u32, z: u32) -> u64 {
        let columns = (mip.pitch / block.width) as u64;
        let y_swizzle = self.ys[((y + mip.tail_y) & (self.ys.len() as u32 - 1)) as usize];
        let z_swizzle = self.zs[(z & (self.zs.len() as u32 - 1)) as usize];
        (z / block.depth) as u64 * self.slice_size
            + mip.offset
            + (y / block.height) as u64 * columns * block.size as u64
            + (y_swizzle ^ z_swizzle ^ self.xor) as u64
    }

    /// The x terms: the block along the row, and the in-block bits. [`combine`] joins them with
    /// the row's.
    fn in_row(&self, mip: &Mip, block: &Block, x: u32) -> u64 {
        (x / block.width) as u64 * block.size as u64
            + self.xs[((x + mip.tail_x) & (self.xs.len() as u32 - 1)) as usize] as u64
    }

    /// Calls `f(index of the element in its row, byte offset in the texture)` for every element
    /// of one row.
    fn row(
        &self,
        level: u32,
        y: u32,
        z: u32,
        mut f: impl FnMut(usize, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        let mip = &self.mips[level as usize];
        let bytes = self.surface.bytes as u64;
        match &self.block {
            None => {
                let start = z as u64 * self.slice_size + mip.offset + y as u64 * mip.pitch as u64 * bytes;
                for x in 0..mip.cols as u64 {
                    f(x as usize, (start + x * bytes) as usize)?;
                }
            }
            Some(block) => {
                let base = self.row_base(mip, block, y, z);
                let mask = block.size as u64 - 1;
                for x in 0..mip.cols {
                    let part = self.in_row(mip, block, x);
                    f(x as usize, combine(base, part, mask) as usize)?;
                }
            }
        }
        Ok(())
    }

    /// One past the last byte any element occupies. This can be less than `total_size`: the
    /// padding at the end of the last block is not part of any element.
    pub fn used_size(&self) -> u64 {
        let mut end = 0;
        for (level, mip) in self.mips.iter().enumerate() {
            for z in 0..mip.slices(&self.surface) {
                for y in 0..mip.rows {
                    let _ = self.row(level as u32, y, z, |_, at| {
                        end = end.max(at as u64 + self.surface.bytes as u64);
                        Ok(())
                    });
                }
            }
        }
        end
    }
}

/// One mip level as plain rows of elements, with no padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    /// Size in texels.
    pub width: u32,
    pub height: u32,
    /// Size in elements: `cols` per row, `rows` rows. Equal to the texel size except for
    /// block-compressed formats.
    pub cols: u32,
    pub rows: u32,
    /// Array layers, or the depth planes this level of a 3D texture has.
    pub slices: u32,
    /// Bytes per element.
    pub bytes: u32,
    /// `slices * rows * cols * bytes` bytes: slice by slice, row by row.
    pub data: Vec<u8>,
}

impl Level {
    pub fn slice_bytes(&self) -> usize {
        self.rows as usize * self.cols as usize * self.bytes as usize
    }

    /// The rows of one slice.
    pub fn slice(&self, z: u32) -> &[u8] {
        let n = self.slice_bytes();
        &self.data[z as usize * n..][..n]
    }

    pub fn element(&self, x: u32, y: u32, z: u32) -> &[u8] {
        let at =
            ((z as usize * self.rows as usize + y as usize) * self.cols as usize + x as usize) * self.bytes as usize;
        &self.data[at..at + self.bytes as usize]
    }
}

/// Reads PS5 texture memory into plain levels. `memory` starts at the texture's base address;
/// it may be shorter than the layout's total size as long as it covers every element.
pub fn detile(surface: &Surface, memory: &[u8]) -> Result<Vec<Level>, String> {
    let layout = Layout::new(surface)?;
    let bytes = surface.bytes as usize;
    let mut levels = Vec::with_capacity(layout.mips.len());
    for (index, mip) in layout.mips.iter().enumerate() {
        let mut level = mip.blank(surface);
        let row_bytes = mip.cols as usize * bytes;
        for z in 0..level.slices {
            for y in 0..mip.rows {
                let start = (z as usize * mip.rows as usize + y as usize) * row_bytes;
                let row = &mut level.data[start..start + row_bytes];
                layout.row(index as u32, y, z, |x, at| {
                    let from = memory.get(at..at + bytes).ok_or_else(|| short(memory.len(), at, index, x, y, z))?;
                    row[x * bytes..(x + 1) * bytes].copy_from_slice(from);
                    Ok(())
                })?;
            }
        }
        levels.push(level);
    }
    Ok(levels)
}

/// Writes plain levels into PS5 texture memory, touching only the bytes of elements: padding
/// in `memory` keeps its contents. `memory` may be shorter than the layout's total size as long
/// as it covers every element.
pub fn tile_into(surface: &Surface, levels: &[Level], memory: &mut [u8]) -> Result<(), String> {
    let layout = Layout::new(surface)?;
    let bytes = surface.bytes as usize;
    if levels.len() != layout.mips.len() {
        return Err(format!("{} levels given for a texture with {}", levels.len(), layout.mips.len()));
    }
    for (index, (mip, level)) in layout.mips.iter().zip(levels).enumerate() {
        let shape = mip.blank(surface);
        if (level.cols, level.rows, level.slices, level.bytes) != (shape.cols, shape.rows, shape.slices, shape.bytes)
            || level.data.len() != shape.data.len()
        {
            return Err(format!(
                "level {index} is {}x{}x{} elements of {} bytes ({} bytes of data), the texture's is {}x{}x{} of {}",
                level.cols,
                level.rows,
                level.slices,
                level.bytes,
                level.data.len(),
                shape.cols,
                shape.rows,
                shape.slices,
                shape.bytes
            ));
        }
        let row_bytes = mip.cols as usize * bytes;
        let size = memory.len();
        for z in 0..level.slices {
            for y in 0..mip.rows {
                let start = (z as usize * mip.rows as usize + y as usize) * row_bytes;
                let row = &level.data[start..start + row_bytes];
                layout.row(index as u32, y, z, |x, at| {
                    let to = memory.get_mut(at..at + bytes).ok_or_else(|| short(size, at, index, x, y, z))?;
                    to.copy_from_slice(&row[x * bytes..(x + 1) * bytes]);
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

fn rgba8_render_target_layout(
    surface: &Surface,
    rgba_bytes: usize,
    tiled_bytes: usize,
) -> Result<Layout, String> {
    if surface.mode != R_X_64KB
        || surface.bytes != 4
        || surface.texels != 1
        || surface.depth != 1
        || surface.layers != 1
        || surface.levels != 1
        || surface.volume
    {
        return Err("RGBA8 render target copy requires one 2D 64KB_R_X level".into());
    }
    let layout = Layout::new(surface)?;
    if tiled_bytes as u64 != layout.total_size {
        return Err(format!(
            "guest tiled target needs {} bytes",
            layout.total_size
        ));
    }
    let mip = &layout.mips[0];
    if rgba_bytes != mip.cols as usize * mip.rows as usize * 4 {
        return Err("RGBA8 render target rows do not match its dimensions".into());
    }
    Ok(layout)
}

/// Writes tightly packed RGBA8 pixels to one complete 64KB_R_X render target.
/// The destination's padding keeps its existing contents.
pub fn tile_rgba8_render_target_into(
    surface: &Surface,
    rgba: &[u8],
    memory: &mut [u8],
) -> Result<(), String> {
    let layout = rgba8_render_target_layout(surface, rgba.len(), memory.len())?;
    let geometry = Rgba8Rows::new(&layout);
    let tile_bands = |first_band: usize, memory: &mut [u8]| {
        let base = first_band * geometry.band_bytes();
        let bands = first_band..first_band + memory.len().div_ceil(geometry.band_bytes());
        geometry.visit(bands, |row, block, y, xs| {
            let tiled = &mut memory[block.start - base..block.end - base];
            let (runs, tail) = rgba[row].as_chunks::<16>();
            for (pixels, &x) in runs.iter().zip(xs) {
                let at = x ^ y;
                tiled[at..at + 16].copy_from_slice(pixels);
            }
            if !tail.is_empty() {
                let at = xs[runs.len()] ^ y;
                tiled[at..at + tail.len()].copy_from_slice(tail);
            }
        });
    };
    let bands = geometry.bands();
    let workers = tile_workers(memory.len(), bands);
    if workers < 2 {
        tile_bands(0, memory);
        return Ok(());
    }
    let per_worker = bands.div_ceil(workers);
    std::thread::scope(|scope| {
        for (index, part) in memory
            .chunks_mut(per_worker * geometry.band_bytes())
            .enumerate()
        {
            let tile_bands = &tile_bands;
            scope.spawn(move || tile_bands(index * per_worker, part));
        }
    });
    Ok(())
}

/// Reads one complete 64KB_R_X RGBA8 render target into tightly packed rows.
/// Only logical pixels are copied from the guest allocation.
pub fn detile_rgba8_render_target_into(
    surface: &Surface,
    memory: &[u8],
    rgba: &mut [std::mem::MaybeUninit<u8>],
) -> Result<(), String> {
    let layout = rgba8_render_target_layout(surface, rgba.len(), memory.len())?;
    let geometry = Rgba8Rows::new(&layout);
    let band_rows_bytes = geometry.block_height * geometry.row_bytes;
    let detile_bands = |first_band: usize, rgba: &mut [std::mem::MaybeUninit<u8>]| {
        let base = first_band * band_rows_bytes;
        let bands = first_band..first_band + rgba.len().div_ceil(band_rows_bytes);
        geometry.visit(bands, |row, block, y, xs| {
            let tiled = &memory[block];
            let (runs, tail) = rgba[row.start - base..row.end - base].as_chunks_mut::<16>();
            for (pixels, &x) in runs.iter_mut().zip(xs) {
                let at = x ^ y;
                pixels.write_copy_of_slice(&tiled[at..at + 16]);
            }
            if !tail.is_empty() {
                let at = xs[runs.len()] ^ y;
                tail.write_copy_of_slice(&tiled[at..at + tail.len()]);
            }
        });
    };
    let bands = geometry.bands();
    let workers = tile_workers(memory.len(), bands);
    if workers < 2 {
        detile_bands(0, rgba);
        return Ok(());
    }
    let per_worker = bands.div_ceil(workers);
    std::thread::scope(|scope| {
        for (index, part) in rgba.chunks_mut(per_worker * band_rows_bytes).enumerate() {
            let detile_bands = &detile_bands;
            scope.spawn(move || detile_bands(index * per_worker, part));
        }
    });
    Ok(())
}

/// Bands of blocks are disjoint in both images, so a large target is copied by several
/// threads: a 3840 x 2160 image is 33 MiB of scattered 16-byte runs. More than four threads
/// gain nothing, because the copy is bound by memory bandwidth.
fn tile_workers(tiled_bytes: usize, bands: usize) -> usize {
    const PARALLEL_BYTES: usize = 4 << 20;
    const WORKERS: usize = 8;
    if tiled_bytes < PARALLEL_BYTES {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(WORKERS)
        .min(bands)
}

fn visit_rgba8_render_target_rows(
    layout: &Layout,
    visit: impl FnMut(std::ops::Range<usize>, std::ops::Range<usize>, usize, &[usize]),
) {
    let geometry = Rgba8Rows::new(layout);
    geometry.visit(0..geometry.bands(), visit);
}

/// The row runs of one RGBA8 64KB_R_X render target, band of blocks by band.
struct Rgba8Rows {
    rows: usize,
    row_bytes: usize,
    block_bytes: usize,
    block_row_bytes: usize,
    block_height: usize,
    columns: usize,
    x_swizzle: Vec<usize>,
    y_swizzle: Vec<usize>,
}

impl Rgba8Rows {
    fn new(layout: &Layout) -> Self {
        let mip = &layout.mips[0];
        let block = layout.block.as_ref().expect("RGBA8 render target block");
        let block_bytes = block.size as usize;
        let mask = block_bytes - 1;
        Self {
            rows: mip.rows as usize,
            row_bytes: mip.cols as usize * 4,
            block_bytes,
            block_row_bytes: block.width as usize * 4,
            block_height: block.height as usize,
            columns: (mip.pitch / block.width) as usize,
            // Four aligned pixels are contiguous in R_X. The same runs serve both
            // directions and omit the padding to the right and below the image.
            x_swizzle: (0..block.width)
                .step_by(4)
                .map(|x| layout.in_row(mip, block, x) as usize & mask)
                .collect(),
            y_swizzle: (0..block.height)
                .map(|y| layout.row_base(mip, block, y, 0) as usize & mask)
                .collect(),
        }
    }

    fn bands(&self) -> usize {
        self.rows.div_ceil(self.block_height)
    }

    /// Tiled bytes of one band: a full row of blocks.
    fn band_bytes(&self) -> usize {
        self.columns * self.block_bytes
    }

    /// Calls `visit(logical row bytes, block bytes, row swizzle, run swizzles)` for each row
    /// run of the given bands.
    fn visit(
        &self,
        bands: std::ops::Range<usize>,
        mut visit: impl FnMut(std::ops::Range<usize>, std::ops::Range<usize>, usize, &[usize]),
    ) {
        for band in bands.start..bands.end.min(self.bands()) {
            let start_y = band * self.block_height;
            let rows = (self.rows - start_y).min(self.block_height);
            for column in 0..self.columns {
                let start = (band * self.columns + column) * self.block_bytes;
                let left = column * self.block_row_bytes;
                let right = (left + self.block_row_bytes).min(self.row_bytes);
                for (row, &y) in self.y_swizzle[..rows].iter().enumerate() {
                    let offset = (start_y + row) * self.row_bytes;
                    visit(
                        offset + left..offset + right,
                        start..start + self.block_bytes,
                        y,
                        &self.x_swizzle,
                    );
                }
            }
        }
    }
}

/// Plain levels as PS5 texture memory of the layout's total size, padding zero.
pub fn tile(surface: &Surface, levels: &[Level]) -> Result<Vec<u8>, String> {
    let mut memory = vec![0; Layout::new(surface)?.total_size as usize];
    tile_into(surface, levels, &mut memory)?;
    Ok(memory)
}

/// The same texels in another tile mode: the surface description to use with the result, and
/// its memory. This is how texture memory the iGPU cannot address in place (the X and T modes)
/// becomes a copy it can (`S_64KB`, or `LINEAR`), and how the copy's contents go back.
pub fn retile(surface: &Surface, memory: &[u8], mode: u32) -> Result<(Surface, Vec<u8>), String> {
    let to = surface.with_mode(mode);
    let out = tile(&to, &detile(surface, memory)?)?;
    Ok((to, out))
}

/// Joins the row part and the x part of an offset. Both are a multiple of the block size plus
/// in-block swizzle bits; the multiples add, the in-block bits combine by XOR.
fn combine(base: u64, part: u64, mask: u64) -> u64 {
    (base & !mask) + (part & !mask) + ((base ^ part) & mask)
}

fn short(size: usize, at: usize, level: usize, x: usize, y: u32, z: u32) -> String {
    format!("element ({x}, {y}, {z}) of level {level} is at byte {at:#x}, beyond the {size:#x} bytes given")
}

#[cfg(test)]
mod render_target_copy_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn surface(width: u32, height: u32, pipe_bank_xor: u32) -> Surface {
        Surface {
            mode: R_X_64KB,
            bytes: 4,
            texels: 1,
            width,
            height,
            depth: 1,
            layers: 1,
            levels: 1,
            volume: false,
            pipe_bank_xor,
        }
    }

    fn pattern(size: usize) -> Vec<u8> {
        (0..size)
            .map(|i| (i ^ (i >> 5) ^ (i >> 11)) as u8)
            .collect()
    }

    fn scalar_copy(surface: &Surface, rgba: &[u8], memory: &mut [u8]) {
        let layout = Layout::new(surface).unwrap();
        assert_eq!(memory.len() as u64, layout.total_size);
        let level = Level {
            width: surface.width,
            height: surface.height,
            cols: surface.width,
            rows: surface.height,
            slices: 1,
            bytes: 4,
            data: rgba.to_vec(),
        };
        tile_into(surface, &[level], memory).unwrap();
    }

    fn check(surface: &Surface) {
        let rgba = pattern((surface.width * surface.height * 4) as usize);
        let size = Layout::new(surface).unwrap().total_size as usize;
        let mut expected = pattern(size);
        let mut actual = expected.clone();
        scalar_copy(surface, &rgba, &mut expected);
        tile_rgba8_render_target_into(surface, &rgba, &mut actual).unwrap();
        assert!(
            actual == expected,
            "{}x{}, XOR {:#x}",
            surface.width,
            surface.height,
            surface.pipe_bank_xor
        );
        let mut recovered = Vec::with_capacity(rgba.len());
        detile_rgba8_render_target_into(
            surface,
            &expected,
            &mut recovered.spare_capacity_mut()[..rgba.len()],
        )
        .unwrap();
        // The specialized detiler initialized the full logical image on success.
        unsafe { recovered.set_len(rgba.len()) };
        assert_eq!(recovered, rgba);
    }

    #[test]
    fn rgba8_render_targets_copied_by_several_threads_match_scalar_swizzle() {
        // Large enough to be split across threads, with whole and partial last bands.
        for (w, h, xor) in [(3840, 2160, 0), (2560, 1440, 0x91), (1281, 1100, 0xcf)] {
            check(&surface(w, h, xor));
        }
    }

    #[test]
    fn rgba8_render_target_runs_match_scalar_swizzle_and_keep_padding() {
        for xor in 0..=0xff {
            check(&surface(5, 9, xor));
        }
        for (w, h) in [
            (1, 1),
            (2, 127),
            (3, 128),
            (4, 129),
            (127, 129),
            (128, 128),
            (129, 127),
            (257, 260),
            (513, 257),
        ] {
            for xor in [0, 0x91, 0xcf] {
                check(&surface(w, h, xor));
            }
        }
    }

    #[test]
    fn rgba8_render_target_runs_require_complete_matching_views() {
        let surface = surface(5, 9, 0xff);
        let mut memory = vec![0xa5; 65536];
        let rgba = [0; 5 * 9 * 4];
        assert!(tile_rgba8_render_target_into(&surface, &rgba[..4], &mut memory).is_err());
        assert!(tile_rgba8_render_target_into(&surface, &rgba, &mut memory[..65535]).is_err());
        assert!(
            tile_rgba8_render_target_into(&surface.with_mode(LINEAR), &rgba, &mut memory).is_err()
        );
        assert!(memory.iter().all(|&byte| byte == 0xa5));
        let mut recovered = [std::mem::MaybeUninit::new(0x75); 5 * 9 * 4];
        assert!(detile_rgba8_render_target_into(&surface, &memory[..65535], &mut recovered).is_err());
        assert!(detile_rgba8_render_target_into(&surface, &memory, &mut recovered[..4]).is_err());
        // Both calls rejected the shape before modifying the initialized sentinel bytes.
        assert!(
            recovered
                .into_iter()
                .all(|byte| unsafe { byte.assume_init() } == 0x75)
        );
    }

    #[test]
    #[ignore = "CPU 4K comparison and timing, run in release mode"]
    fn compare_rgba8_render_target_copy_at_4k() {
        let surface = surface(3840, 2160, 0);
        let rgba = pattern((surface.width * surface.height * 4) as usize);
        let size = Layout::new(&surface).unwrap().total_size as usize;
        let mut scalar = vec![0xa5; size];
        let mut grouped = scalar.clone();
        let mut scalar_times = Vec::new();
        let mut grouped_times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            scalar_copy(&surface, black_box(&rgba), black_box(&mut scalar));
            scalar_times.push(start.elapsed());
            let start = Instant::now();
            tile_rgba8_render_target_into(&surface, black_box(&rgba), black_box(&mut grouped))
                .unwrap();
            grouped_times.push(start.elapsed());
        }
        assert!(scalar == grouped);
        scalar_times.sort_unstable();
        grouped_times.sort_unstable();
        eprintln!(
            "3840x2160 RGBA8 CPU swizzle median: scalar {:?}, grouped {:?}",
            scalar_times[2], grouped_times[2]
        );
    }
}
