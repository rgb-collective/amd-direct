//! Hardware probe: PS5-style texture descriptors (T#), samplers (S#) and texture memory layouts
//! on the Raphael iGPU.
//!
//! `tex-probe [fmt=NAME,..] [mode=NAME,..] [shape=NAME,..] [out=FILE]` runs the cases (all
//! formats and shapes in LINEAR, 256B_S, 4KB_S and 64KB_S unless narrowed; 64KB_S_T and the
//! 2560x1440 shape `2d-screen` only when named). Each case lays a texture out in memory the way the PS5 does for one tile mode,
//! describes it with a T# built the way the game builds them (RESOURCE_LEVEL 0, PERF_MOD 7, the
//! game's DST_SEL per channel count, MAX_MIP and BASE/LAST_LEVEL for the mip chain) and runs
//! shaders/tex_probe.s over it: image_load of every texel of every level, image_sample with a
//! point and a bilinear S# at and between texel centres, and image_store of a second random
//! image followed by a comparison of the whole buffer. Every result is checked against a CPU
//! model. With TEX_PROBE_DUMP set, every result is printed next to the bytes of its element.
//!
//! Filtering is checked at three kinds of position: texel centres (bit for bit), fractions that
//! are multiples of 1/8 texel against the exact filter, and fractions between two steps of
//! 1/256 texel against a filter whose weights are rounded to 1/256, which is what the hardware
//! does: at such positions it differs from the exact filter by up to half a step of the
//! difference between neighbouring texels per axis.
//!
//! `tex-probe-map [mode numbers]` reads the hardware's own in-block address equations.
//! `isa-tex-layouts` checks the layout model alone, without the GPU; `isa-tex-layouts sweep`
//! prints the model over a fixed set of sizes for comparison with another implementation.
//!
//! Sources of the layout code: the in-block swizzle equations and the block dimensions are the
//! ones in Kyty's guest_gpu/tile.cpp (Standard256B, Standard4KB, Standard64KB, their 3D forms and
//! Prt64KB); the mip chain order, the mip tail rule and the position of each tail level follow
//! Gfx10Lib::ComputeSurfaceInfoMacroTiled / MicroTiled / HwlComputeSurfaceInfoLinear in Mesa's
//! addrlib (ref/mesa/addrlib/gfx10addrlib.cpp), which is the same layout Kyty's tables encode.

use crate::amdgpu::{Buffer, Context, DOMAIN_GTT, Device, Sparse};
use crate::{open, pm4, run};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tex_probe.bin"));

/// Texture memory is placed here, at addresses of the kind the game uses, inside a sparse
/// stretch so that an access outside the buffer reads zero instead of stopping the queue.
const SPACE_VA: u64 = 0x10_6000_0000;
const SPACE_SIZE: u64 = 256 << 20;
/// Threads per dispatch at most; larger tests are run in pieces.
const CHUNK: usize = 32768;
const GUARD: u8 = 0xA5;

// ---------------------------------------------------------------------------------------------
// Formats

#[derive(Clone, Copy, PartialEq)]
enum Ch {
    Unorm,
    Uint,
    Float,
}

#[derive(Clone, Copy)]
enum Kind {
    /// Channels from the least significant bit up, in R, G, B, A order.
    Plain(&'static [(u32, Ch)]),
    /// R and G as 11-bit floats in bits 0..10 and 11..21, B as a 10-bit float in bits 22..31.
    F10_11_11,
    /// Three 9-bit mantissas (R lowest) and a shared 5-bit exponent in bits 27..31.
    Rgb9e5,
    Bc1,
    Bc7,
}

struct Fmt {
    /// The 9-bit FORMAT number of the T#, the same on the PS5 and on GFX10.
    id: u32,
    name: &'static str,
    /// Bytes per addressable element: a texel, or a 4x4 block for the compressed formats.
    bytes: u32,
    kind: Kind,
    /// DST_SEL_X..W as the game sets them for this channel count.
    dst_sel: u32,
    store: bool,
}

const U: Ch = Ch::Unorm;
const I: Ch = Ch::Uint;
const F: Ch = Ch::Float;

static FORMATS: &[Fmt] = &[
    Fmt { id: 56, name: "8_8_8_8_UNORM", bytes: 4, kind: Kind::Plain(&[(8, U), (8, U), (8, U), (8, U)]), dst_sel: 0xFAC, store: true },
    Fmt { id: 71, name: "16_16_16_16_FLOAT", bytes: 8, kind: Kind::Plain(&[(16, F), (16, F), (16, F), (16, F)]), dst_sel: 0xFAC, store: true },
    Fmt { id: 36, name: "10_11_11_FLOAT", bytes: 4, kind: Kind::F10_11_11, dst_sel: 0x3AC, store: true },
    Fmt { id: 22, name: "32_FLOAT", bytes: 4, kind: Kind::Plain(&[(32, F)]), dst_sel: 0x204, store: true },
    Fmt { id: 169, name: "BC1_UNORM", bytes: 8, kind: Kind::Bc1, dst_sel: 0xFAC, store: false },
    Fmt { id: 181, name: "BC7_UNORM", bytes: 16, kind: Kind::Bc7, dst_sel: 0xFAC, store: false },
    // Further formats the game's descriptors carry; between them every element size is covered.
    Fmt { id: 1, name: "8_UNORM", bytes: 1, kind: Kind::Plain(&[(8, U)]), dst_sel: 0x204, store: true },
    Fmt { id: 5, name: "8_UINT", bytes: 1, kind: Kind::Plain(&[(8, I)]), dst_sel: 0x204, store: true },
    Fmt { id: 13, name: "16_FLOAT", bytes: 2, kind: Kind::Plain(&[(16, F)]), dst_sel: 0x204, store: true },
    Fmt { id: 20, name: "32_UINT", bytes: 4, kind: Kind::Plain(&[(32, I)]), dst_sel: 0x204, store: true },
    Fmt { id: 29, name: "16_16_FLOAT", bytes: 4, kind: Kind::Plain(&[(16, F), (16, F)]), dst_sel: 0x22C, store: true },
    Fmt { id: 50, name: "2_10_10_10_UNORM", bytes: 4, kind: Kind::Plain(&[(10, U), (10, U), (10, U), (2, U)]), dst_sel: 0xFAC, store: true },
    Fmt { id: 56, name: "8_8_8_8_UNORM:zyxw", bytes: 4, kind: Kind::Plain(&[(8, U), (8, U), (8, U), (8, U)]), dst_sel: 0xF2E, store: true },
    Fmt { id: 64, name: "32_32_FLOAT", bytes: 8, kind: Kind::Plain(&[(32, F), (32, F)]), dst_sel: 0x22C, store: true },
    Fmt { id: 77, name: "32_32_32_32_FLOAT", bytes: 16, kind: Kind::Plain(&[(32, F), (32, F), (32, F), (32, F)]), dst_sel: 0xFAC, store: true },
    Fmt { id: 132, name: "5_9_9_9_FLOAT", bytes: 4, kind: Kind::Rgb9e5, dst_sel: 0x3AC, store: true },
    Fmt { id: 7, name: "16_UNORM", bytes: 2, kind: Kind::Plain(&[(16, U)]), dst_sel: 0x204, store: true },
    Fmt { id: 11, name: "16_UINT", bytes: 2, kind: Kind::Plain(&[(16, I)]), dst_sel: 0x204, store: true },
    Fmt { id: 14, name: "8_8_UNORM", bytes: 2, kind: Kind::Plain(&[(8, U), (8, U)]), dst_sel: 0x22C, store: true },
    Fmt { id: 23, name: "16_16_UNORM", bytes: 4, kind: Kind::Plain(&[(16, U), (16, U)]), dst_sel: 0x22C, store: true },
    Fmt { id: 60, name: "8_8_8_8_UINT", bytes: 4, kind: Kind::Plain(&[(8, I), (8, I), (8, I), (8, I)]), dst_sel: 0xFAC, store: true },
];

impl Fmt {
    fn is_int(&self) -> bool {
        matches!(self.kind, Kind::Plain(c) if c.iter().any(|c| c.1 == Ch::Uint))
    }
    /// Texels per element along each axis.
    fn blk(&self) -> u32 {
        if matches!(self.kind, Kind::Bc1 | Kind::Bc7) { 4 } else { 1 }
    }
}

struct Rng(u64, bool);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed, false)
    }
    /// With `on`, shared-exponent elements are generated in the one form an encoder produces
    /// (largest mantissa at least 256), so a store of their values gives the same bits back.
    fn canonical(&mut self, on: bool) {
        self.1 = on;
    }
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    /// A normal float with `mant` mantissa bits and a 5-bit exponent between 2^-4 and 2^4.
    fn small_float(&mut self, mant: u32) -> u32 {
        let r = self.next();
        ((11 + (r >> 20) % 9) << mant) | (r & ((1 << mant) - 1))
    }
    fn f16(&mut self) -> u32 {
        (self.next() & 0x8000) | self.small_float(10)
    }
    fn f32(&mut self) -> u32 {
        let r = self.next();
        (self.next() & 0x8000_0000) | ((123 + (r >> 24) % 9) << 23) | (r & 0x7F_FFFF)
    }
}

fn half_to_f32(h: u32) -> f32 {
    let v = small_to_f32(h & 0x7FFF, 10);
    if h & 0x8000 != 0 { -v } else { v }
}

/// An unsigned float with a 5-bit exponent (bias 15) above `mant` mantissa bits.
fn small_to_f32(v: u32, mant: u32) -> f32 {
    let (e, m) = (v >> mant, (v & ((1 << mant) - 1)) as f32 / (1u32 << mant) as f32);
    match e {
        0 => m * 2f32.powi(-14),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
    }
}

fn expand(v: u32, bits: u32) -> u32 {
    (v << (8 - bits)) | (v >> (2 * bits - 8))
}

/// Writes one random element of the format.
fn gen_element(f: &Fmt, r: &mut Rng, out: &mut [u8]) {
    match f.kind {
        Kind::Plain(ch) => {
            let (mut acc, mut pos) = (0u128, 0);
            for &(bits, c) in ch {
                let v = match (c, bits) {
                    (Ch::Float, 16) => r.f16(),
                    (Ch::Float, _) => r.f32(),
                    _ => r.next() & (((1u64 << bits) - 1) as u32),
                };
                acc |= (v as u128) << pos;
                pos += bits;
            }
            out.copy_from_slice(&acc.to_le_bytes()[..out.len()]);
        }
        Kind::F10_11_11 => {
            let v = r.small_float(6) | (r.small_float(6) << 11) | (r.small_float(5) << 22);
            out.copy_from_slice(&v.to_le_bytes());
        }
        Kind::Rgb9e5 => {
            let mut v = (r.next() & 0x7FF_FFFF) | ((12 + r.next() % 7) << 27);
            if r.1 {
                v |= 0x100 << (9 * (r.next() % 3));
            }
            out.copy_from_slice(&v.to_le_bytes());
        }
        Kind::Bc1 => {
            // Both orders of the two colours occur, so both the four-colour and the
            // three-colour-plus-transparent forms are covered.
            out[..4].copy_from_slice(&r.next().to_le_bytes());
            out[4..].copy_from_slice(&r.next().to_le_bytes());
        }
        Kind::Bc7 => {
            // Mode 6: one subset, 7-bit RGBA endpoints with one extra low bit each, 4-bit indices.
            let mut v = (r.next() as u128) | ((r.next() as u128) << 32) | ((r.next() as u128) << 64) | ((r.next() as u128) << 96);
            v = (v & !0x7F) | 0x40;
            out.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Decodes one element into its texels (one, or sixteen in row order), as R, G, B, A bit
/// patterns of what a shader reads before DST_SEL: floats for normalized and float formats,
/// integers for integer formats, absent channels 0 and absent alpha one.
fn decode_element(f: &Fmt, b: &[u8], out: &mut [[u32; 4]; 16]) {
    let one = if f.is_int() { 1 } else { 1f32.to_bits() };
    let fb = |v: f32| v.to_bits();
    match f.kind {
        Kind::Plain(ch) => {
            let mut raw = [0u8; 16];
            raw[..b.len()].copy_from_slice(b);
            let acc = u128::from_le_bytes(raw);
            let mut px = [0, 0, 0, one];
            let mut pos = 0;
            for (i, &(bits, c)) in ch.iter().enumerate() {
                let v = ((acc >> pos) & ((1u128 << bits) - 1)) as u32;
                pos += bits;
                px[i] = match (c, bits) {
                    (Ch::Unorm, _) => fb(v as f32 / ((1u32 << bits) - 1) as f32),
                    (Ch::Float, 16) => fb(half_to_f32(v)),
                    _ => v,
                };
            }
            out[0] = px;
        }
        Kind::F10_11_11 => {
            let v = u32::from_le_bytes(b.try_into().unwrap());
            out[0] = [fb(small_to_f32(v & 0x7FF, 6)), fb(small_to_f32((v >> 11) & 0x7FF, 6)), fb(small_to_f32(v >> 22, 5)), one];
        }
        Kind::Rgb9e5 => {
            let v = u32::from_le_bytes(b.try_into().unwrap());
            let scale = 2f32.powi((v >> 27) as i32 - 24);
            out[0] = [fb((v & 0x1FF) as f32 * scale), fb(((v >> 9) & 0x1FF) as f32 * scale), fb(((v >> 18) & 0x1FF) as f32 * scale), one];
        }
        Kind::Bc1 => {
            let c: [u32; 2] = [u16::from_le_bytes([b[0], b[1]]) as u32, u16::from_le_bytes([b[2], b[3]]) as u32];
            // The two colours expanded to 8 bits, then the interpolation AMD's decoder does:
            // thirds as (43 a + 21 b + 32) >> 6, the midpoint rounded up.
            let rgb = |c: u32| [expand(c >> 11, 5), expand((c >> 5) & 63, 6), expand(c & 31, 5)];
            let (a, z) = (rgb(c[0]), rgb(c[1]));
            let px = |v: [u32; 3]| [fb(v[0] as f32 / 255.0), fb(v[1] as f32 / 255.0), fb(v[2] as f32 / 255.0), fb(1.0)];
            let third = |a: [u32; 3], z: [u32; 3]| px(std::array::from_fn(|i| (43 * a[i] + 21 * z[i] + 32) >> 6));
            let pal = if c[0] > c[1] {
                [px(a), px(z), third(a, z), third(z, a)]
            } else {
                [px(a), px(z), px(std::array::from_fn(|i| (a[i] + z[i] + 1) >> 1)), [0; 4]]
            };
            let idx = u32::from_le_bytes(b[4..8].try_into().unwrap());
            for (i, o) in out.iter_mut().enumerate() {
                *o = pal[((idx >> (2 * i)) & 3) as usize];
            }
        }
        Kind::Bc7 => {
            const W: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
            let v = u128::from_le_bytes(b.try_into().unwrap());
            let field = |pos: u32, bits: u32| ((v >> pos) & ((1u128 << bits) - 1)) as u32;
            let p = [field(63, 1), field(64, 1)];
            let e: [[u32; 2]; 4] = std::array::from_fn(|c| std::array::from_fn(|k| (field(7 + 14 * c as u32 + 7 * k as u32, 7) << 1) | p[k]));
            let mut pos = 65;
            for (i, o) in out.iter_mut().enumerate() {
                let bits = if i == 0 { 3 } else { 4 };
                let w = W[field(pos, bits) as usize];
                pos += bits;
                *o = std::array::from_fn(|c| fb((((64 - w) * e[c][0] + w * e[c][1] + 32) >> 6) as f32 / 255.0));
            }
        }
    }
}

/// Applies DST_SEL: what the shader sees in X, Y, Z, W.
fn swizzle(f: &Fmt, c: [u32; 4]) -> [u32; 4] {
    let one = if f.is_int() { 1 } else { 1f32.to_bits() };
    std::array::from_fn(|i| match (f.dst_sel >> (3 * i)) & 7 {
        0 => 0,
        1 => one,
        s => c[(s - 4) as usize],
    })
}

// ---------------------------------------------------------------------------------------------
// Texture memory layout

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Linear,
    S256,
    S4K,
    S64K,
    Prt,
}

impl Mode {
    /// The T#'s tile mode number (addrlib's swizzle mode).
    fn sw_mode(self) -> u32 {
        match self {
            Mode::Linear => 0,
            Mode::S256 => 1,
            Mode::S4K => 5,
            Mode::S64K => 9,
            Mode::Prt => 0x11,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Mode::Linear => "LINEAR",
            Mode::S256 => "256B_S",
            Mode::S4K => "4KB_S",
            Mode::S64K => "64KB_S",
            Mode::Prt => "64KB_S_T",
        }
    }
    fn block_size(self) -> u32 {
        match self {
            Mode::Linear | Mode::S256 => 256,
            Mode::S4K => 4096,
            Mode::S64K | Mode::Prt => 65536,
        }
    }
}

/// Block width, height and depth in elements; index is log2(bytes per element).
fn block_dims(mode: Mode, volume: bool, bpe: u32) -> [u32; 3] {
    const THIN_256: [[u32; 3]; 5] = [[4, 4, 0], [4, 3, 0], [3, 3, 0], [3, 2, 0], [2, 2, 0]];
    const THIN_4K: [[u32; 3]; 5] = [[6, 6, 0], [6, 5, 0], [5, 5, 0], [5, 4, 0], [4, 4, 0]];
    const THIN_64K: [[u32; 3]; 5] = [[8, 8, 0], [8, 7, 0], [7, 7, 0], [7, 6, 0], [6, 6, 0]];
    const THICK_4K: [[u32; 3]; 5] = [[4, 4, 4], [3, 4, 4], [3, 4, 3], [3, 3, 3], [2, 3, 3]];
    const THICK_64K: [[u32; 3]; 5] = [[6, 5, 5], [5, 5, 5], [5, 5, 4], [5, 4, 4], [4, 4, 4]];
    let i = bpe.trailing_zeros() as usize;
    let l = match (mode, volume) {
        (Mode::Linear, _) => return [256 / bpe, 1, 1],
        (Mode::S256, _) => THIN_256[i],
        (Mode::S4K, false) => THIN_4K[i],
        (Mode::S4K, true) => THICK_4K[i],
        (_, false) => THIN_64K[i],
        (_, true) => THICK_64K[i],
    };
    [1 << l[0], 1 << l[1], 1 << l[2]]
}

fn bit(v: u32, from: u32, to: u32) -> u32 {
    ((v >> from) & 1) << to
}

/// Byte offset of element (x, y) in a 4 KiB block of a 2D surface.
fn s4k_2d(x: u32, y: u32, bpe: u32) -> u32 {
    let t = |v: u32, sh: u32, m: u32| (v << sh) & m;
    match bpe {
        1 => t(y, 4, 0x1f0) ^ t(y, 5, 0x400) ^ (x & 0xf) ^ t(x, 5, 0x200) ^ t(x, 6, 0x800),
        2 => t(y, 4, 0x070) ^ t(y, 5, 0x100) ^ t(y, 6, 0x400) ^ t(x, 1, 0x00e) ^ t(x, 4, 0x080) ^ t(x, 5, 0x200) ^ t(x, 6, 0x800),
        4 => t(y, 4, 0x070) ^ t(y, 5, 0x100) ^ t(y, 6, 0x400) ^ t(x, 2, 0x00c) ^ t(x, 5, 0x080) ^ t(x, 6, 0x200) ^ t(x, 7, 0x800),
        8 => t(y, 4, 0x030) ^ t(y, 6, 0x100) ^ t(y, 7, 0x400) ^ t(x, 3, 0x008) ^ t(x, 5, 0x0c0) ^ t(x, 6, 0x200) ^ t(x, 7, 0x800),
        _ => t(y, 4, 0x030) ^ t(y, 6, 0x100) ^ t(y, 7, 0x400) ^ t(x, 6, 0x0c0) ^ t(x, 7, 0x200) ^ t(x, 8, 0x800),
    }
}

/// Byte offset of element (x, y, z) in a 4 KiB block of a 3D surface.
fn s4k_3d(x: u32, y: u32, z: u32, bpe: u32) -> u32 {
    let t = |v: u32, sh: u32, m: u32| (v << sh) & m;
    let zs = t(z, 4, 0x10) ^ t(z, 6, 0x80) ^ t(z, 8, 0x400);
    let zl = t(z, 2, 0x4) ^ t(z, 3, 0x10) ^ t(z, 5, 0x80) ^ t(z, 7, 0x400);
    let yl = t(y, 3, 0x8) ^ t(y, 4, 0x20) ^ t(y, 6, 0x100) ^ t(y, 8, 0x800);
    let ys = t(y, 5, 0x20) ^ t(y, 7, 0x100) ^ t(y, 9, 0x800);
    match bpe {
        1 => (x & 0x3) ^ t(x, 4, 0x40) ^ t(x, 6, 0x200) ^ yl ^ zl,
        2 => t(x, 1, 0x2) ^ t(x, 5, 0x40) ^ t(x, 7, 0x200) ^ yl ^ zl,
        4 => t(x, 2, 0x4) ^ t(x, 5, 0x40) ^ t(x, 7, 0x200) ^ yl ^ zs,
        8 => t(x, 3, 0x8) ^ t(x, 5, 0x40) ^ t(x, 7, 0x200) ^ ys ^ zs,
        _ => t(x, 6, 0x40) ^ t(x, 8, 0x200) ^ ys ^ zs,
    }
}

/// Byte offset of an element inside its block. Coordinates are relative to the block.
fn in_block(mode: Mode, volume: bool, bpe: u32, x: u32, y: u32, z: u32) -> u32 {
    let i = bpe.trailing_zeros() as usize;
    match (mode, volume) {
        (Mode::Linear, _) => unreachable!(),
        (Mode::S256, _) => s4k_2d(x, y, bpe) & 0xff,
        (Mode::S4K, false) => s4k_2d(x, y, bpe),
        (Mode::S4K, true) => s4k_3d(x, y, z, bpe),
        (_, false) => {
            const HI: [[u32; 4]; 5] = [[6, 6, 7, 7], [5, 6, 6, 7], [5, 5, 6, 6], [4, 5, 5, 6], [4, 4, 5, 5]];
            const PRT: [[u32; 4]; 5] = [[7, 7, 6, 6], [7, 6, 6, 5], [6, 6, 5, 5], [6, 5, 5, 4], [5, 5, 4, 4]];
            let (h, p) = (HI[i], PRT[i]);
            let o = s4k_2d(x, y, bpe) ^ bit(y, h[0], 12) ^ bit(x, h[1], 13) ^ bit(y, h[2], 14) ^ bit(x, h[3], 15);
            if mode == Mode::Prt {
                o ^ bit(x, p[0], 8) ^ bit(y, p[1], 9) ^ bit(x, p[2], 10) ^ bit(y, p[3], 11)
            } else {
                o
            }
        }
        (_, true) => {
            const HI: [[u32; 4]; 5] = [[4, 4, 4, 5], [3, 4, 4, 4], [3, 3, 4, 4], [3, 3, 3, 4], [2, 3, 3, 3]];
            const PRT: [[u32; 4]; 5] = [[4, 5, 4, 4], [4, 4, 3, 4], [4, 4, 3, 3], [3, 4, 3, 3], [3, 3, 2, 3]];
            let (h, p) = (HI[i], PRT[i]);
            let o = s4k_3d(x, y, z, bpe) ^ bit(x, h[0], 12) ^ bit(z, h[1], 13) ^ bit(y, h[2], 14) ^ bit(x, h[3], 15);
            if mode == Mode::Prt {
                o ^ bit(y, p[0], 10) ^ bit(x, p[1], 10) ^ bit(x, p[2], 11) ^ bit(z, p[3], 11)
            } else {
                o
            }
        }
    }
}

fn shift_ceil(v: u32, s: u32) -> u32 {
    ((v as u64 + (1u64 << s) - 1) >> s) as u32
}

struct Mip {
    /// Byte offset inside one slice (a layer, or a slab of block-depth slices of a 3D surface).
    offset: u64,
    /// Padded width in elements.
    pitch: u32,
    /// Where the level sits inside the shared tail block, in elements.
    tail: [u32; 2],
}

struct Surface {
    mode: Mode,
    volume: bool,
    bpe: u32,
    block: [u32; 3],
    mips: Vec<Mip>,
    first_tail: u32,
    slice_stride: u64,
    total: u64,
}

impl Surface {
    /// `w0`, `h0` in elements; `depth` slices of a 3D surface, or layers.
    fn new(mode: Mode, bpe: u32, volume: bool, w0: u32, h0: u32, depth: u32, levels: u32) -> Surface {
        let block = block_dims(mode, volume, bpe);
        let mut mips: Vec<Mip> = (0..levels).map(|_| Mip { offset: 0, pitch: 0, tail: [0, 0] }).collect();
        if mode == Mode::Linear {
            // Per slice: every level, smallest first; rows are padded to 256 bytes.
            let mut offset = 0u64;
            for l in (0..levels).rev() {
                let pitch = shift_ceil(w0, l).next_multiple_of(block[0]);
                mips[l as usize] = Mip { offset, pitch, tail: [0, 0] };
                offset += pitch as u64 * shift_ceil(h0, l) as u64 * bpe as u64;
            }
            return Surface { mode, volume, bpe, block, mips, first_tail: levels, slice_stride: offset, total: offset * depth as u64 };
        }
        let bs = mode.block_size() as u64;
        // Levels that fit half a block share one tail block, which comes first in the slice.
        let log2 = bs.trailing_zeros();
        let (max_tail, limit) = match (mode, volume) {
            (Mode::S256, _) => (0, [0, 0]),
            (_, false) => (log2 - 4, [block[0] / 2, block[1]]),
            (_, true) => {
                let eff = log2 - (log2 - 8) / 3;
                (if eff <= 11 { 1 + (1 << (eff - 9)) } else { eff - 4 }, if log2 % 3 == 0 { [block[0], block[1] / 2] } else { [block[0] / 2, block[1]] })
            }
        };
        let first_tail = (0..levels)
            .find(|&l| levels > 1 && shift_ceil(w0, l) <= limit[0] && shift_ceil(h0, l) <= limit[1] && levels - l <= max_tail)
            .unwrap_or(levels);
        let mut offset = if first_tail < levels { bs } else { 0 };
        for l in (0..levels).rev() {
            if l >= first_tail {
                // Position in units of 256-byte blocks, from the level's rank in the tail.
                let m = max_tail - 1 - (l - first_tail);
                let o = if m > 6 { 16 << m } else { m << 8 };
                let x = ((o >> 9) & 1) | ((o >> 10) & 2) | ((o >> 11) & 4) | ((o >> 12) & 8) | ((o >> 13) & 16) | ((o >> 14) & 32);
                let y = ((o >> 8) & 1) | ((o >> 9) & 2) | ((o >> 10) & 4) | ((o >> 11) & 8) | ((o >> 12) & 16) | ((o >> 13) & 32);
                let unit = block_dims(Mode::S256, false, bpe);
                let unit3 = [[8, 4], [4, 4], [4, 4], [4, 2], [2, 2]][bpe.trailing_zeros() as usize];
                let u = if volume { unit3 } else { [unit[0], unit[1]] };
                mips[l as usize] = Mip { offset: 0, pitch: block[0], tail: [x * u[0], y * u[1]] };
                continue;
            }
            let pitch = shift_ceil(w0, l).next_multiple_of(block[0]);
            let height = shift_ceil(h0, l).next_multiple_of(block[1]);
            mips[l as usize] = Mip { offset, pitch, tail: [0, 0] };
            offset += block[2] as u64 * pitch as u64 * height as u64 * bpe as u64;
        }
        let slices = if volume { depth.div_ceil(block[2]) } else { depth };
        Surface { mode, volume, bpe, block, mips, first_tail, slice_stride: offset, total: offset * slices as u64 }
    }

    /// Byte offset of element (x, y) of slice or layer z of a level.
    fn addr(&self, level: u32, x: u32, y: u32, z: u32) -> u64 {
        let m = &self.mips[level as usize];
        if self.mode == Mode::Linear {
            return z as u64 * self.slice_stride + m.offset + (y as u64 * m.pitch as u64 + x as u64) * self.bpe as u64;
        }
        let [bw, bh, bd] = self.block;
        let slice = if self.volume { z / bd } else { z };
        let blk = (y / bh) as u64 * (m.pitch / bw) as u64 + (x / bw) as u64;
        let o = in_block(self.mode, self.volume, self.bpe, (x + m.tail[0]) % bw, (y + m.tail[1]) % bh, if self.volume { z % bd } else { 0 });
        slice as u64 * self.slice_stride + m.offset + blk * self.mode.block_size() as u64 + o as u64
    }
}

// ---------------------------------------------------------------------------------------------
// Test textures

#[derive(Clone, Copy, PartialEq, Debug)]
enum Shape {
    /// One row, linear: the only layout a 1D texture has.
    D1,
    D2,
    /// One level of 640x360 texels: many blocks to a row in every mode.
    Wide,
    D2Mips,
    Array,
    Cube,
    D3,
    D3Mips,
    /// One level smaller than a block in every mode.
    Tiny,
    /// A mip chain whose level 0 is exactly as large as the mip tail allows, so the whole chain
    /// shares one block (where the mode has a tail).
    TailOnly,
    /// A mip chain more than two blocks high: the padded height of level 1 depends on the
    /// level's height being rounded up.
    Tall,
    /// One level of 2560x1440 texels; only run when named.
    Screen,
    /// A 3D mip chain that lies entirely in the mip tail.
    D3Tail,
}

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::D1 => "1d",
            Shape::D2 => "2d",
            Shape::Wide => "2d-wide",
            Shape::D2Mips => "2d-mips",
            Shape::Array => "array",
            Shape::Cube => "cube",
            Shape::D3 => "3d",
            Shape::D3Mips => "3d-mips",
            Shape::Tiny => "2d-tiny",
            Shape::TailOnly => "2d-tail",
            Shape::Tall => "2d-tall",
            Shape::Screen => "2d-screen",
            Shape::D3Tail => "3d-tail",
        }
    }
    fn volume(self) -> bool {
        matches!(self, Shape::D3 | Shape::D3Mips | Shape::D3Tail)
    }
    /// Dimension number of the shader's operations: 0 = 2D, 1 = 3D, 2 = 2D array, 3 = cube,
    /// 4 = 1D.
    fn dim(self) -> u32 {
        match self {
            Shape::D1 => 4,
            Shape::D2 | Shape::Wide | Shape::D2Mips | Shape::Tiny | Shape::TailOnly | Shape::Tall | Shape::Screen => 0,
            Shape::D3 | Shape::D3Mips | Shape::D3Tail => 1,
            Shape::Array => 2,
            Shape::Cube => 3,
        }
    }
    /// The T#'s TYPE.
    fn ty(self) -> u32 {
        [9, 10, 13, 11, 8][self.dim() as usize]
    }
}

struct Level {
    /// Size in texels; `d` is the depth of a 3D level or the layer count.
    w: u32,
    h: u32,
    d: u32,
    /// What a shader reads from each texel (after DST_SEL).
    px: Vec<[u32; 4]>,
}

impl Level {
    fn at(&self, x: u32, y: u32, z: u32) -> [u32; 4] {
        self.px[((z * self.h + y) * self.w + x) as usize]
    }
}

struct Tex {
    fmt: &'static Fmt,
    mode: Mode,
    shape: Shape,
    w: u32,
    h: u32,
    /// Depth of a 3D texture or number of layers.
    d: u32,
    levels: u32,
    surf: Surface,
    /// GPU address of the texture and its offset inside the buffer.
    base: u64,
    base_off: usize,
    img: Vec<Level>,
    /// The whole buffer as it should read.
    expect: Vec<u8>,
}

impl Tex {
    fn new(fmt: &'static Fmt, mode: Mode, shape: Shape) -> Tex {
        let vol = shape.volume();
        let [bw, bh, bd] = block_dims(mode, vol, fmt.bytes);
        let lin = mode == Mode::Linear;
        // Sizes in elements: more than one block each way and not a multiple of anything, so the
        // padding and the rounding of the mip sizes both matter.
        let (we, he, d) = match shape {
            Shape::D1 => (bw + 5, 1, 1),
            Shape::D2 => (bw + 5, if lin { 37 } else { bh + 3 }, 1),
            Shape::Wide => (640 / fmt.blk(), 360 / fmt.blk(), 1),
            Shape::D2Mips => (2 * bw + 1, if lin { 33 } else { bh + 1 }, 1),
            Shape::Array => (bw + 1, if lin { 19 } else { bh + 1 }, 3),
            Shape::Cube => {
                let s = if lin || mode.block_size() == 65536 { bw.max(bh) / 2 + 1 } else { bw.max(bh) + 1 };
                (s, s, 6)
            }
            Shape::D3 => (bw + 3, if lin { 9 } else { bh + 2 }, if lin { 5 } else { bd + 3 }),
            Shape::D3Mips => (if lin { bw + 1 } else { 2 * bw + 1 }, if lin { 9 } else { bh + 1 }, if lin { 6 } else { 2 * bd + 1 }),
            Shape::Tiny => (3, 2, 1),
            // The tail takes levels up to half a block: half the width, or for 4 KiB blocks of a
            // 3D surface half the height.
            Shape::TailOnly => (if lin { 9 } else { bw / 2 }, if lin { 5 } else { bh }, 1),
            Shape::Tall => (bw + 1, if lin { 75 } else { 2 * bh + 1 }, 1),
            Shape::Screen => (2560 / fmt.blk(), 1440 / fmt.blk(), 1),
            Shape::D3Tail => {
                if lin {
                    (5, 3, 4)
                } else if mode.block_size() == 4096 {
                    (bw, bh / 2, bd)
                } else {
                    (bw / 2, bh, bd)
                }
            }
        };
        let k = fmt.blk();
        let (w, h) = match (k, shape) {
            (1, _) => (we, he),
            (_, Shape::Wide | Shape::Screen) => (k * we, k * he),
            // Whole blocks, so the level 0 size in elements is exactly the tail's limit.
            (_, Shape::TailOnly) => (k * we, k * he),
            (_, Shape::Cube) => (k * we - 1, k * he - 1),
            _ => (k * we - 1, k * he - 2),
        };
        let levels = match shape {
            Shape::D1 | Shape::D2 | Shape::Wide | Shape::D3 | Shape::Tiny | Shape::Screen => 1,
            _ => 32 - w.max(h).max(if vol { d } else { 1 }).leading_zeros(),
        };
        let surf = Surface::new(mode, fmt.bytes, vol, we, he, d, levels);
        // The base is aligned to the block size and to nothing more.
        let base_off = match mode.block_size() {
            256 => 0x300,
            4096 => 0x1000,
            _ => 0x10000,
        };
        Tex { fmt, mode, shape, w, h, d, levels, surf, base: SPACE_VA + (1 << 20) + base_off as u64, base_off, img: Vec::new(), expect: Vec::new() }
    }

    fn name(&self) -> String {
        format!("{:8} {:8} {:19} {}x{}x{} L{}", self.shape.name(), self.mode.name(), self.fmt.name, self.w, self.h, self.d, self.levels)
    }

    fn level_size(&self, l: u32) -> (u32, u32, u32) {
        let d = if self.shape.volume() { (self.d >> l).max(1) } else { self.d };
        ((self.w >> l).max(1), (self.h >> l).max(1), d)
    }

    /// Writes random elements for a whole level into `expect` and returns what they decode to.
    fn fill_level(&mut self, l: u32, r: &mut Rng) -> Level {
        let (w, h, d) = self.level_size(l);
        let k = self.fmt.blk();
        let (we, he) = (w.div_ceil(k), h.div_ceil(k));
        let n = self.fmt.bytes as usize;
        let mut px = vec![[0u32; 4]; (w * h * d) as usize];
        let mut texels = [[0u32; 4]; 16];
        for z in 0..d {
            for ye in 0..he {
                for xe in 0..we {
                    let a = self.base_off + self.surf.addr(l, xe, ye, z) as usize;
                    let el = &mut self.expect[a..a + n];
                    gen_element(self.fmt, r, el);
                    decode_element(self.fmt, el, &mut texels);
                    for j in 0..k {
                        for i in 0..k {
                            let (x, y) = (xe * k + i, ye * k + j);
                            if x < w && y < h {
                                px[((z * h + y) * w + x) as usize] = swizzle(self.fmt, texels[(j * 4 + i) as usize]);
                            }
                        }
                    }
                }
            }
        }
        Level { w, h, d, px }
    }

    /// Every element address is distinct, aligned and inside the surface.
    fn check_layout(&self) -> Result<(), String> {
        let n = self.fmt.bytes as u64;
        let mut seen = vec![false; (self.surf.total / n) as usize];
        let k = self.fmt.blk();
        for l in 0..self.levels {
            let (w, h, d) = self.level_size(l);
            for z in 0..d {
                for y in 0..h.div_ceil(k) {
                    for x in 0..w.div_ceil(k) {
                        let a = self.surf.addr(l, x, y, z);
                        if a % n != 0 || a + n > self.surf.total || std::mem::replace(&mut seen[(a / n) as usize], true) {
                            return Err(format!("layout model: level {l} element ({x},{y},{z}) at {a:#x} collides or is outside {:#x}", self.surf.total));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The T#. `view` restricts it to one level (BASE_LEVEL = LAST_LEVEL), `ty` overrides TYPE.
    fn tsharp(&self, view: Option<u32>, ty: Option<u32>) -> [u32; 8] {
        let a = self.base >> 8;
        let (base_level, last_level) = view.map_or((0, self.levels - 1), |l| (l, l));
        [
            a as u32,
            ((a >> 32) as u32 & 0xFF) | (self.fmt.id << 20) | (((self.w - 1) & 3) << 30),
            ((self.w - 1) >> 2) | ((self.h - 1) << 14),
            self.fmt.dst_sel | (base_level << 12) | (last_level << 16) | (self.mode.sw_mode() << 20) | (ty.unwrap_or(self.shape.ty()) << 28),
            // DEPTH: last slice of a 3D texture, last layer of an array or cube.
            if matches!(self.shape.dim(), 0 | 4) { 0 } else { self.d - 1 },
            // MAX_MIP and PERF_MOD 7.
            ((self.levels - 1) << 4) | (7 << 20),
            0,
            0,
        ]
    }
}

/// The game's immediate sampler: clamp to the last texel, LOD 0..15.996, and the filter word.
fn ssharp(filter_word: u32) -> [u32; 4] {
    [0x92, 0x00FF_F000, filter_word, 0]
}
/// Point XY, point Z, point mip.
const S_POINT: u32 = 0x0500_0000;
/// Bilinear XY, linear Z, linear mip: the filter word of the game's immediate samplers.
const S_LINEAR: u32 = 0x0A50_0000;
/// Bilinear XY, linear Z, point mip: the game's other immediate filter word.
const S_LINEAR_MIP_POINT: u32 = 0x0650_0000;

// ---------------------------------------------------------------------------------------------
// Running and checking

struct Rig<'d> {
    dev: &'d Device,
    ctx: Context<'d>,
    code: Buffer<'d>,
    table: Buffer<'d>,
    inp: Buffer<'d>,
    out: Buffer<'d>,
    dispatches: usize,
    threads: usize,
    gpu: Duration,
}

impl<'d> Rig<'d> {
    fn new(dev: &'d Device) -> Result<Rig<'d>, String> {
        let mut code = dev.alloc(4096, DOMAIN_GTT)?;
        code.write(0, CODE);
        Ok(Rig {
            dev,
            ctx: dev.context()?,
            code,
            table: dev.alloc(4096, DOMAIN_GTT)?,
            inp: dev.alloc((CHUNK * 32) as u64, DOMAIN_GTT)?,
            out: dev.alloc((CHUNK * 16) as u64, DOMAIN_GTT)?,
            dispatches: 0,
            threads: 0,
            gpu: Duration::ZERO,
        })
    }

    /// Runs one operation of the probe shader over the records; returns one result per record.
    fn exec(&mut self, tex: &Buffer, op: u32, t: &[u32; 8], s: &[u32; 4], recs: &[[u32; 8]]) -> Result<Vec<[u32; 4]>, String> {
        let mut res = Vec::with_capacity(recs.len());
        for chunk in recs.chunks(CHUNK) {
            let groups = chunk.len().div_ceil(64);
            let n = groups * 64;
            let d = self.inp.dwords();
            // Threads past the end repeat the last record, which changes nothing.
            for i in 0..n {
                d[i * 8..i * 8 + 8].copy_from_slice(&chunk[i.min(chunk.len() - 1)]);
            }
            self.out.dwords()[..n * 4].fill(0xDEAD_BEEF);
            let (iv, ov) = (self.inp.va, self.out.va);
            let tb = self.table.dwords();
            tb[..8].copy_from_slice(t);
            tb[8..12].copy_from_slice(s);
            tb[12..17].copy_from_slice(&[iv as u32, (iv >> 32) as u32, ov as u32, (ov >> 32) as u32, op]);
            let d = pm4::Dispatch {
                code_va: self.code.va,
                rsrc1: pm4::rsrc1(16, false),
                rsrc2: pm4::rsrc2(2, [true, false, false], 0),
                rsrc3: 0,
                threads: [64, 1, 1],
                groups: [groups as u32, 1, 1],
                user_data: vec![self.table.va as u32, (self.table.va >> 32) as u32],
                wave32: false,
            };
            self.gpu += run(self.dev, &self.ctx, &d, &[&self.code, &self.table, &self.inp, &self.out, tex])?;
            self.dispatches += 1;
            self.threads += n;
            let o = self.out.dwords();
            res.extend((0..chunk.len()).map(|i| [o[i * 4], o[i * 4 + 1], o[i * 4 + 2], o[i * 4 + 3]]));
        }
        Ok(res)
    }
}

#[derive(Clone, Copy)]
enum Want {
    /// These bits.
    Bits([u32; 4]),
    /// Within `tol` of `val` per component.
    Near { val: [f64; 4], tol: [f64; 4] },
}

#[derive(Default)]
struct Tally {
    n: usize,
    exact: usize,
    /// Not the expected bits, but within one unit in the last place (or within the tolerance).
    near: usize,
    bad: usize,
    max_ulp: u32,
    /// Largest error as a fraction of the tolerance.
    max_frac: f64,
    first_bad: Option<String>,
}

impl Tally {
    fn add(&mut self, what: &dyn Fn() -> String, got: [u32; 4], want: Want, int: bool) {
        self.n += 1;
        match want {
            Want::Bits(b) => {
                if got == b {
                    self.exact += 1;
                    return;
                }
                let ulp = (0..4).map(|i| if int { u32::MAX } else { ulp_distance(got[i], b[i]) }).max().unwrap();
                if ulp <= 1 {
                    self.near += 1;
                    self.max_ulp = self.max_ulp.max(ulp);
                } else {
                    self.bad += 1;
                    self.first_bad.get_or_insert_with(|| format!("{}: got {got:08x?} want {b:08x?}", what()));
                }
            }
            Want::Near { val, tol } => {
                let g: [f64; 4] = std::array::from_fn(|i| f32::from_bits(got[i]) as f64);
                if (0..4).all(|i| got[i] == (val[i] as f32).to_bits()) {
                    self.exact += 1;
                    return;
                }
                let frac = (0..4).map(|i| ((g[i] - val[i]).abs() / tol[i].max(1e-30)).min(1e9)).fold(0.0, f64::max);
                if frac <= 1.0 && g.iter().all(|v| v.is_finite()) {
                    self.near += 1;
                    self.max_frac = self.max_frac.max(frac);
                    self.max_ulp = self.max_ulp.max((0..4).map(|i| ulp_distance(got[i], (val[i] as f32).to_bits())).max().unwrap());
                } else {
                    self.bad += 1;
                    self.first_bad.get_or_insert_with(|| format!("{}: got {g:.6?} want {val:.6?} (tolerance {:.6?})", what(), tol));
                }
            }
        }
    }

    fn merge(&mut self, o: Tally) {
        self.n += o.n;
        self.exact += o.exact;
        self.near += o.near;
        self.bad += o.bad;
        self.max_ulp = self.max_ulp.max(o.max_ulp);
        self.max_frac = self.max_frac.max(o.max_frac);
        if self.first_bad.is_none() {
            self.first_bad = o.first_bad;
        }
    }

    /// One table cell.
    fn cell(&self) -> String {
        if self.n == 0 {
            return "-".into();
        }
        if self.bad > 0 {
            return format!("FAIL {}/{}", self.bad, self.n);
        }
        if self.near == 0 {
            return format!("exact {}", self.n);
        }
        // Small differences are given in units in the last place of the expected float, larger
        // ones as a fraction of the tolerance.
        if self.max_ulp <= 16 {
            format!("{}ulp ({}/{} exact)", self.max_ulp, self.exact, self.n)
        } else {
            format!("tol {:.2} ({}/{} exact)", self.max_frac, self.exact, self.n)
        }
    }
}

fn ulp_distance(a: u32, b: u32) -> u32 {
    let key = |v: u32| if v & 0x8000_0000 != 0 { -((v & 0x7FFF_FFFF) as i64) } else { v as i64 };
    (key(a) - key(b)).unsigned_abs().min(u32::MAX as u64) as u32
}

/// One coordinate set to run and what it should give.
struct Probe {
    rec: [u32; 8],
    want: Want,
    at: (u32, u32, u32, u32),
}

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    Point,
    LinearCentre,
    LinearBetween,
    /// Between texels at fractions that are not multiples of 1/256 of a texel, compared against
    /// a filter whose weights are rounded to 1/256.
    LinearOdd,
}

/// Offsets from the texel centre, in texels, for the filtered probes between texels.
const BETWEEN: [[f64; 3]; 4] = [[0.25, 0.25, 0.25], [0.5, 0.5, 0.5], [0.5, 0.0, 0.125], [0.125, 0.375, 0.75]];
/// The same for fractions that fall between two steps of 1/256 texel: 0.3 is 76.8 steps, 0.55 is
/// 140.8 and 0.9 is 230.4, so rounding and truncating the weight give different results.
const ODD: [[f64; 3]; 3] = [[0.3, 0.55, 0.9], [0.55, 0.9, 0.3], [0.9, 0.3, 0.55]];

/// Number of coordinates an operation takes for a dimension; a mip or LOD operand comes next.
fn coord_count(dim: u32) -> usize {
    match dim {
        0 => 2,
        4 => 1,
        _ => 3,
    }
}

/// Sampling probes for every texel of a level. `lod` is the level operand the shader passes.
fn sample_probes(t: &Tex, lv: &Level, level: u32, lod: Option<u32>, filter: Filter) -> Vec<Probe> {
    let dim = t.shape.dim();
    let vol = t.shape.volume();
    let f = |v: f64| (v as f32).to_bits();
    let mut out = Vec::with_capacity(lv.px.len());
    for z in 0..lv.d {
        for y in 0..lv.h {
            for x in 0..lv.w {
                let off = match filter {
                    Filter::Point => [[0.0; 3], [0.25, -0.25, 0.25], [-0.25, 0.25, -0.25]][((x + y + z) % 3) as usize],
                    Filter::LinearCentre => [0.0; 3],
                    Filter::LinearBetween => BETWEEN[((x + 3 * y + 5 * z) % 4) as usize],
                    Filter::LinearOdd => ODD[((x + y + z) % 3) as usize],
                };
                // Position in texels.
                let p = [x as f64 + 0.5 + off[0], y as f64 + 0.5 + off[1], z as f64 + 0.5 + if vol { off[2] } else { 0.0 }];
                let want = if filter == Filter::Point {
                    Want::Bits(lv.at(x, y, z))
                } else {
                    // The cube's faces are filtered across their edges; only the inside is modelled.
                    if dim == 3 && (x == 0 || y == 0 || x + 1 >= lv.w || y + 1 >= lv.h) {
                        continue;
                    }
                    linear_ref(t, lv, p, z, filter == Filter::LinearOdd)
                };
                let (u, v) = (p[0] / lv.w as f64, p[1] / lv.h as f64);
                let third = match dim {
                    0 | 4 => 0,
                    1 => f(p[2] / lv.d as f64),
                    _ => f(z as f64),
                };
                // The cube takes face coordinates between 1 and 2 and the face number.
                let (u, v) = if dim == 3 { (1.0 + u, 1.0 + v) } else { (u, v) };
                let mut rec = [f(u), f(v), third, 0, 0, 0, 0, 0];
                if let Some(l) = lod {
                    rec[coord_count(dim)] = f(l as f64);
                }
                out.push(Probe { rec, want, at: (x, y, z, level) });
            }
        }
    }
    out
}

/// Bilinear (trilinear for 3D) filtering at position `p` (texels), clamped to the edge.
/// With `steps`, each weight is rounded to the nearest 1/256 first: the hardware places a sample
/// in steps of 1/256 texel, so only then does the model give its values at arbitrary positions
/// (with exact weights the result is off by up to half a step of the texel difference per axis,
/// and with truncated weights by up to a whole step).
/// The tolerance is one 1/256 weight step per filtered axis over the range of the texels near
/// the footprint, which is what a filter with 8-bit weights may differ by.
fn linear_ref(t: &Tex, lv: &Level, p: [f64; 3], layer: u32, steps: bool) -> Want {
    let vol = t.shape.volume();
    let axis = |v: f64, n: u32| {
        let b = (v - 0.5).floor();
        let mut f = v - 0.5 - b;
        if steps {
            f = (f * 256.0).round() / 256.0;
        }
        (b as i64, f, n as i64 - 1)
    };
    let (x0, wx, mx) = axis(p[0], lv.w);
    let (y0, wy, my) = axis(p[1], lv.h);
    let (z0, wz, mz) = if vol { axis(p[2], lv.d) } else { (layer as i64, 0.0, layer as i64) };
    let texel = |x: i64, y: i64, z: i64| lv.at(x.clamp(0, mx) as u32, y.clamp(0, my) as u32, z.clamp(if vol { 0 } else { z }, mz) as u32).map(|b| f32::from_bits(b) as f64);
    let mut val = [0.0; 4];
    let (mut lo, mut hi) = ([f64::MAX; 4], [f64::MIN; 4]);
    for dz in if vol { -1..3 } else { 0..1 } {
        for dy in -1..3 {
            for dx in -1..3 {
                let c = texel(x0 + dx, y0 + dy, z0 + dz);
                let w = |d: i64, f: f64| match d {
                    0 => 1.0 - f,
                    1 => f,
                    _ => 0.0,
                };
                let weight = w(dx, wx) * w(dy, wy) * if vol { w(dz, wz) } else { 1.0 };
                for i in 0..4 {
                    val[i] += weight * c[i];
                    lo[i] = lo[i].min(c[i]);
                    hi[i] = hi[i].max(c[i]);
                }
            }
        }
    }
    let axes = if vol { 3.0 } else { 2.0 };
    Want::Near { val, tol: std::array::from_fn(|i| (hi[i] - lo[i]) * axes / 256.0 + val[i].abs() * 1e-6 + 1e-7) }
}

fn check(t: &Tex, probes: &[Probe], got: &[[u32; 4]], what: &str) -> Tally {
    let mut tally = Tally::default();
    let dump = std::env::var("TEX_PROBE_DUMP").is_ok();
    for (p, g) in probes.iter().zip(got) {
        let (x, y, z, l) = p.at;
        if dump {
            let k = t.fmt.blk();
            let a = t.base_off + t.surf.addr(l, x / k, y / k, z) as usize;
            println!("dump {what} L{l} ({x},{y},{z}) el {:02x?} got {:08x?} = {:?}", &t.expect[a..a + t.fmt.bytes as usize], g, g.map(f32::from_bits));
        }
        tally.add(&|| format!("{what} level {l} ({x},{y},{z})"), *g, p.want, t.fmt.is_int());
    }
    tally
}

#[derive(Default)]
struct CaseResult {
    name: String,
    resinfo: String,
    load: Tally,
    store: Tally,
    point: Tally,
    centre: Tally,
    between: Tally,
    odd: Tally,
    /// image_load with the cube instruction dimension on a cube-typed T#.
    cube_load: Tally,
}

fn run_case(rig: &mut Rig, space: &Sparse, t: &mut Tex, rng: &mut Rng) -> Result<CaseResult, String> {
    t.check_layout()?;
    let size = (t.base_off as u64 + t.surf.total + 0x10000).next_multiple_of(4096);
    let mut mem = space.alloc(SPACE_VA + (1 << 20), size, DOMAIN_GTT)?;
    t.expect = vec![GUARD; size as usize];
    t.img.clear();
    for l in 0..t.levels {
        let lv = t.fill_level(l, rng);
        t.img.push(lv);
    }
    mem.bytes().copy_from_slice(&t.expect);

    let mut res = CaseResult { name: t.name(), ..Default::default() };
    let dim = t.shape.dim();
    let int = t.fmt.is_int();
    let cube = t.shape == Shape::Cube;
    // A cube is read and written texel by texel through a 2D-array T# over the same memory.
    let (ldim, lty) = if cube { (2, Some(13)) } else { (dim, None) };
    let full = t.tsharp(None, None);
    let none = [0u32; 4];

    // image_get_resinfo at level 0.
    let r = rig.exec(&mem, 40 + dim, &full, &none, &[[0; 8]])?[0];
    // Width, height (0 for 1D), depth or layer count (0 for 1D and 2D), level count.
    let want = [t.w, if dim == 4 { 0 } else { t.h }, if matches!(dim, 0 | 4) { 0 } else { t.d }, t.levels];
    res.resinfo = if r == want { format!("ok ({},{},{},{})", r[0], r[1], r[2], r[3]) } else { format!("FAIL got {r:?}") };

    // image_load: level 0 as the game does it, every level with image_load_mip, and every
    // further level through a one-level view.
    let coords = |lv: &Level, l: u32, mip: bool| -> Vec<Probe> {
        let mut v = Vec::with_capacity(lv.px.len());
        for z in 0..lv.d {
            for y in 0..lv.h {
                for x in 0..lv.w {
                    let mut rec = [x, y, z, 0, 0, 0, 0, 0];
                    if mip {
                        rec[coord_count(ldim)] = l;
                    }
                    let px = lv.at(x, y, z);
                    v.push(Probe { rec, want: Want::Bits(px), at: (x, y, z, l) });
                }
            }
        }
        v
    };
    let recs = |p: &[Probe]| p.iter().map(|p| p.rec).collect::<Vec<_>>();
    if t.fmt.blk() == 1 {
        let p = coords(&t.img[0], 0, false);
        res.load.merge(check(t, &p, &rig.exec(&mem, ldim, &t.tsharp(None, lty), &none, &recs(&p))?, "image_load"));
        if t.levels > 1 {
            let p: Vec<Probe> = (0..t.levels).flat_map(|l| coords(&t.img[l as usize], l, true)).collect();
            res.load.merge(check(t, &p, &rig.exec(&mem, 8 + ldim, &t.tsharp(None, lty), &none, &recs(&p))?, "image_load_mip"));
            for l in 1..t.levels {
                let p = coords(&t.img[l as usize], l, false);
                res.load.merge(check(t, &p, &rig.exec(&mem, ldim, &t.tsharp(Some(l), lty), &none, &recs(&p))?, "image_load through a view"));
            }
        }
        if cube {
            let p = coords(&t.img[0], 0, false);
            res.cube_load = check(t, &p, &rig.exec(&mem, 3, &full, &none, &recs(&p))?, "image_load dim cube");
        }
    }

    // Sampling: level 0 with image_sample_lz, every level with image_sample_l and its number as
    // the LOD, and every further level with image_sample_lz through a one-level view.
    for (filter, word) in [(Filter::Point, S_POINT), (Filter::LinearCentre, S_LINEAR_MIP_POINT), (Filter::LinearBetween, S_LINEAR), (Filter::LinearOdd, S_LINEAR)] {
        if int && filter != Filter::Point {
            continue;
        }
        let s = ssharp(word);
        let mut tally = Tally::default();
        let p = sample_probes(t, &t.img[0], 0, None, filter);
        tally.merge(check(t, &p, &rig.exec(&mem, 24 + dim, &full, &s, &recs(&p))?, "image_sample_lz"));
        if t.levels > 1 {
            let p: Vec<Probe> = (0..t.levels).flat_map(|l| sample_probes(t, &t.img[l as usize], l, Some(l), filter)).collect();
            tally.merge(check(t, &p, &rig.exec(&mem, 32 + dim, &full, &s, &recs(&p))?, "image_sample_l"));
            for l in 1..t.levels {
                let p = sample_probes(t, &t.img[l as usize], l, None, filter);
                tally.merge(check(t, &p, &rig.exec(&mem, 24 + dim, &t.tsharp(Some(l), None), &s, &recs(&p))?, "image_sample_lz through a view"));
            }
        }
        match filter {
            Filter::Point => res.point = tally,
            Filter::LinearCentre => res.centre = tally,
            Filter::LinearBetween => res.between = tally,
            Filter::LinearOdd => res.odd = tally,
        }
    }

    // image_store of a new random image, level by level (further levels through views), then
    // the whole buffer is compared: the stored texels and everything around them.
    if t.fmt.store {
        rng.canonical(true);
        for l in 0..t.levels {
            let lv = t.fill_level(l, rng);
            let mut r = Vec::with_capacity(lv.px.len());
            for z in 0..lv.d {
                for y in 0..lv.h {
                    for x in 0..lv.w {
                        let c = lv.at(x, y, z);
                        r.push([x, y, z, 0, c[0], c[1], c[2], c[3]]);
                    }
                }
            }
            let view = if l == 0 { t.tsharp(None, lty) } else { t.tsharp(Some(l), lty) };
            rig.exec(&mem, 16 + ldim, &view, &none, &r)?;
            t.img[l as usize] = lv;
        }
        rng.canonical(false);
        let got = mem.bytes();
        let n = t.fmt.bytes as usize;
        let (lo, hi) = (t.base_off, t.base_off + t.surf.total as usize);
        res.store.n = t.surf.total as usize / n;
        res.store.exact = res.store.n;
        for e in 0..res.store.n {
            let a = lo + e * n;
            if got[a..a + n] != t.expect[a..a + n] {
                res.store.bad += 1;
                res.store.exact -= 1;
                res.store.first_bad.get_or_insert_with(|| format!("image_store: element at byte {:#x} holds {:02x?}, should hold {:02x?}", e * n, &got[a..a + n], &t.expect[a..a + n]));
            }
        }
        let outside = (0..lo).chain(hi..got.len()).filter(|&i| got[i] != GUARD).count();
        if outside != 0 {
            res.store.bad += outside;
            res.store.first_bad.get_or_insert_with(|| format!("image_store: {outside} bytes outside the surface changed"));
        }
    }
    Ok(res)
}

/// `tex-probe-map [mode numbers]`: reads the hardware's own in-block address equation of a tile
/// mode. One block of a 2D texture is filled so that every element holds its own byte offset;
/// image_load of every coordinate then tells where the hardware looked. Each offset bit is
/// printed as the XOR of coordinate bits that drive it, next to the PS5 layout's where this file
/// models that mode.
pub fn cmd_map(args: &[String]) -> Result<(), String> {
    let dev = open()?;
    let space = dev.sparse(SPACE_VA, SPACE_SIZE)?;
    let mut rig = Rig::new(&dev)?;
    let mut modes: Vec<u32> = args.iter().skip(2).filter_map(|a| u32::from_str_radix(a.trim_start_matches("0x"), 16).ok()).collect();
    if modes.is_empty() {
        modes = vec![1, 5, 9, 0x11];
    }
    let va = SPACE_VA + (1 << 20);
    for sw in modes {
        let model = [Mode::S256, Mode::S4K, Mode::S64K, Mode::Prt].into_iter().find(|m| m.sw_mode() == sw);
        let block_size: u32 = match sw {
            1 => 256,
            4..=7 => 4096,
            _ => 65536,
        };
        let shape_of = match block_size {
            256 => Mode::S256,
            4096 => Mode::S4K,
            _ => Mode::S64K,
        };
        // Unsigned formats of 1, 2, 4, 8 and 16 bytes; the first channel carries the offset.
        for (bpe, fmt) in [(1u32, 5u32), (2, 11), (4, 20), (8, 62), (16, 75)] {
            let [bw, bh, _] = block_dims(shape_of, false, bpe);
            let mut mem = space.alloc(va, block_size as u64 + 0x10000, DOMAIN_GTT)?;
            let recs: Vec<[u32; 8]> = (0..bw * bh).map(|i| [i % bw, i / bw, 0, 0, 0, 0, 0, 0]).collect();
            let t = [(va >> 8) as u32, ((va >> 40) as u32 & 0xFF) | (fmt << 20) | (((bw - 1) & 3) << 30), ((bw - 1) >> 2) | ((bh - 1) << 14), 0x204 | (sw << 20) | (9 << 28), 0, 7 << 20, 0, 0];
            // One-byte elements hold only part of an offset, so they take one pass per byte.
            let mut got = vec![0u32; (bw * bh) as usize];
            for pass in 0..if bpe == 1 { 2 } else { 1 } {
                let b = mem.bytes();
                for o in (0..block_size).step_by(bpe as usize) {
                    let v = (o >> (8 * pass)).to_le_bytes();
                    let n = (bpe as usize).min(4);
                    b[o as usize..o as usize + n].copy_from_slice(&v[..n]);
                }
                for (g, r) in got.iter_mut().zip(rig.exec(&mem, 0, &t, &[0; 4], &recs)?) {
                    *g |= r[0] << (8 * pass);
                }
            }
            let at = |x: u32, y: u32| got[(y * bw + x) as usize];
            let sx: Vec<u32> = (0..bw.trailing_zeros()).map(|i| at(1 << i, 0) ^ at(0, 0)).collect();
            let sy: Vec<u32> = (0..bh.trailing_zeros()).map(|i| at(0, 1 << i) ^ at(0, 0)).collect();
            let compose = |x: u32, y: u32| at(0, 0) ^ sx.iter().enumerate().filter(|(i, _)| x >> i & 1 != 0).fold(0, |a, (_, v)| a ^ v) ^ sy.iter().enumerate().filter(|(i, _)| y >> i & 1 != 0).fold(0, |a, (_, v)| a ^ v);
            let linear = (0..bw * bh).all(|i| compose(i % bw, i / bw) == at(i % bw, i / bw));
            let mut distinct = got.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let eq = |f: &dyn Fn(u32, u32) -> u32| -> String {
                (bpe.trailing_zeros()..block_size.trailing_zeros())
                    .map(|bit| {
                        let mut src: Vec<String> = (0..bw.trailing_zeros()).filter(|&i| (f(1 << i, 0) ^ f(0, 0)) >> bit & 1 != 0).map(|i| format!("x{i}")).collect();
                        src.extend((0..bh.trailing_zeros()).filter(|&i| (f(0, 1 << i) ^ f(0, 0)) >> bit & 1 != 0).map(|i| format!("y{i}")));
                        if src.is_empty() { "0".into() } else { src.join("^") }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            println!("mode {sw:#04x}, {bpe:2} bytes per element, block {bw}x{bh}: origin at {:#x}, {} distinct offsets of {}, {}", at(0, 0), distinct.len(), bw * bh, if linear { "XOR-linear in the coordinate bits" } else { "NOT XOR-linear" });
            println!("    this GPU  (offset bits {}..{}): {}", bpe.trailing_zeros(), block_size.trailing_zeros() - 1, eq(&at));
            if let Some(m) = model {
                let ps5 = |x: u32, y: u32| in_block(m, false, bpe, x, y, 0);
                let same = (0..bw * bh).filter(|&i| ps5(i % bw, i / bw) == at(i % bw, i / bw)).count();
                println!("    PS5 layout                    : {}", eq(&ps5));
                println!("    {} of {} elements at the PS5 layout's address", same, bw * bh);
            }
        }
    }
    Ok(())
}

/// `isa-tex-layouts sweep`: prints the layout model over a fixed set of sizes, one line per
/// surface (`L mode volume bytes w h d levels ft=.. slice=.. total=.. [offset pitch tail_x
/// tail_y]..`) and one per block shape (`B mode volume bytes bw bh bd hash`, the hash being
/// FNV-1a over every in-block offset in z, y, x order). The same lines can be produced from
/// another implementation of the layout and the two compared as text.
fn sweep() {
    const S2: [u32; 32] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 127, 128, 129, 200, 255, 256, 257, 300, 511, 512, 513, 640, 1000];
    const S3: [u32; 15] = [1, 2, 3, 5, 8, 9, 16, 17, 31, 32, 33, 64, 65, 100, 129];
    let full = |m: u32| 32 - m.leading_zeros();
    let one = |mode: Mode, vol: bool, bpe: u32, w: u32, h: u32, d: u32, levels: u32| {
        let s = Surface::new(mode, bpe, vol, w, h, d, levels);
        let mut line = format!("L {} {} {bpe} {w} {h} {d} {levels} ft={} slice={} total={}", mode.sw_mode(), vol as u32, s.first_tail, s.slice_stride, s.total);
        for m in &s.mips {
            let _ = write!(line, " [{} {} {} {}]", m.offset, m.pitch, m.tail[0], m.tail[1]);
        }
        println!("{line}");
    };
    for mode in [Mode::Linear, Mode::S256, Mode::S4K, Mode::S64K, Mode::Prt] {
        for vol in [false, true] {
            if vol && matches!(mode, Mode::Linear | Mode::S256) {
                continue;
            }
            for bpe in [1, 2, 4, 8, 16] {
                if mode != Mode::Linear {
                    let [bw, bh, bd] = block_dims(mode, vol, bpe);
                    let mut hash = 0xcbf2_9ce4_8422_2325u64;
                    for z in 0..bd {
                        for y in 0..bh {
                            for x in 0..bw {
                                for b in in_block(mode, vol, bpe, x, y, z).to_le_bytes() {
                                    hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
                                }
                            }
                        }
                    }
                    println!("B {} {} {bpe} {bw} {bh} {bd} {hash:016x}", mode.sw_mode(), vol as u32);
                }
                if !vol {
                    for w in S2 {
                        for h in S2 {
                            for d in [1, 3] {
                                let f = full(w.max(h));
                                one(mode, false, bpe, w, h, d, 1);
                                if f > 1 {
                                    one(mode, false, bpe, w, h, d, f);
                                }
                                if f > 2 {
                                    one(mode, false, bpe, w, h, d, 2);
                                }
                                if f > 3 {
                                    one(mode, false, bpe, w, h, d, f - 1);
                                }
                            }
                        }
                    }
                } else {
                    for w in S3 {
                        for h in S3 {
                            for d in S3 {
                                let f = full(w.max(h).max(d));
                                one(mode, true, bpe, w, h, d, 1);
                                if f > 1 {
                                    one(mode, true, bpe, w, h, d, f);
                                }
                                if f > 2 {
                                    one(mode, true, bpe, w, h, d, 2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

const ALL_SHAPES: [Shape; 13] = [
    Shape::D1,
    Shape::D2,
    Shape::Wide,
    Shape::D2Mips,
    Shape::Array,
    Shape::Cube,
    Shape::D3,
    Shape::D3Mips,
    Shape::Tiny,
    Shape::TailOnly,
    Shape::Tall,
    Shape::Screen,
    Shape::D3Tail,
];

/// Checks the layout model of every case on the CPU, without the GPU.
pub fn cmd_layouts(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "sweep") {
        sweep();
        return Ok(());
    }
    let mut n = 0;
    for mode in [Mode::Linear, Mode::S256, Mode::S4K, Mode::S64K, Mode::Prt] {
        for shape in ALL_SHAPES {
            for fmt in FORMATS.iter().filter(|f| !(shape.volume() && (mode == Mode::S256 || f.blk() != 1)) && !(shape == Shape::D1 && (mode != Mode::Linear || f.blk() != 1))) {
                let t = Tex::new(fmt, mode, shape);
                t.check_layout().map_err(|e| format!("{}: {e}", t.name()))?;
                println!("{}  {} bytes, first tail level {}", t.name(), t.surf.total, t.surf.first_tail);
                n += 1;
            }
        }
    }
    println!("{n} layouts: every element has its own place inside the surface");
    Ok(())
}

pub fn cmd(args: &[String]) -> Result<(), String> {
    let dev = open()?;
    let cfg = dev.gb_addr_cfg()?;
    let (pipes, pkrs) = (1u32 << (cfg & 7), 1u32 << ((cfg >> 8) & 7));
    println!(
        "GB_ADDR_CONFIG {cfg:#010x}: {pipes} pipes (NUM_PIPES {}), {pkrs} packers (NUM_PKRS {}), PIPE_INTERLEAVE_SIZE {}, MAX_COMPRESSED_FRAGS {}",
        cfg & 7,
        (cfg >> 8) & 7,
        (cfg >> 3) & 7,
        (cfg >> 6) & 3
    );
    println!("  the PS5 lays out its pipe-dependent modes (64KB_S_T, 64KB_Z_X, 64KB_R_X) for 16 pipes: {}", if pipes == 16 { "same pipe count here" } else { "not this pipe count" });

    let arg = |k: &str| -> Vec<&str> { args.iter().filter_map(|a| a.strip_prefix(k)).flat_map(|v| v.split(',')).collect() };
    let (fmts, modes, shapes) = (arg("fmt="), arg("mode="), arg("shape="));
    let all_modes = [Mode::Linear, Mode::S256, Mode::S4K, Mode::S64K, Mode::Prt];
    let all_shapes = ALL_SHAPES;
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    let space = dev.sparse(SPACE_VA, SPACE_SIZE)?;
    let mut rig = Rig::new(&dev)?;
    let start = Instant::now();
    let mut table = String::new();
    let _ = writeln!(table, "{:8} {:8} {:19} {:16} | {:22} | {:26} | {:14} | {:26} | {:26} | {:26} | {:26}", "shape", "layout", "format", "size", "resinfo", "load", "store", "sample point", "bilinear at centres", "bilinear between", "bilinear 1/256 weights");
    let mut failures = Vec::new();
    let (mut cases, mut failed) = (0, 0);
    for &mode in &all_modes {
        // The PRT mode is only run when asked for: it is expected not to match.
        if if modes.is_empty() { mode == Mode::Prt } else { !modes.iter().any(|m| mode.name().eq_ignore_ascii_case(m)) } {
            continue;
        }
        for &shape in &all_shapes {
            // The screen-sized texture is large and only run when asked for.
            if if shapes.is_empty() { shape == Shape::Screen } else { !shapes.contains(&shape.name()) } {
                continue;
            }
            // 256-byte blocks exist for 2D surfaces only, and a 1D texture is always linear.
            if shape.volume() && mode == Mode::S256 || shape == Shape::D1 && mode != Mode::Linear {
                continue;
            }
            for fmt in FORMATS {
                if !fmts.is_empty() && !fmts.iter().any(|f| fmt.name.eq_ignore_ascii_case(f)) {
                    continue;
                }
                if (shape.volume() || shape == Shape::D1) && fmt.blk() != 1 {
                    continue;
                }
                let mut t = Tex::new(fmt, mode, shape);
                eprintln!("running {}", t.name());
                let r = run_case(&mut rig, &space, &mut t, &mut rng).map_err(|e| format!("{}: {e}", t.name()))?;
                let mut line = format!(
                    "{} | {:22} | {:26} | {:14} | {:26} | {:26} | {:26} | {:26}",
                    format!("{:8} {:8} {:19} {:16}", t.shape.name(), t.mode.name(), t.fmt.name, format!("{}x{}x{} L{}", t.w, t.h, t.d, t.levels)),
                    r.resinfo,
                    r.load.cell(),
                    r.store.cell(),
                    r.point.cell(),
                    r.centre.cell(),
                    r.between.cell(),
                    r.odd.cell()
                );
                if r.cube_load.n != 0 {
                    let _ = write!(line, " | load dim cube: {}", r.cube_load.cell());
                }
                println!("{line}");
                let _ = writeln!(table, "{line}");
                cases += 1;
                let bad: Vec<&String> = [&r.load, &r.store, &r.point, &r.centre, &r.between, &r.odd, &r.cube_load].iter().filter_map(|t| t.first_bad.as_ref()).collect();
                if !bad.is_empty() || r.resinfo.starts_with("FAIL") {
                    failed += 1;
                    failures.push(format!("{}\n{}", r.name, bad.iter().map(|b| format!("    {b}\n")).collect::<String>()));
                }
            }
        }
    }
    println!("\n{cases} cases, {failed} with a failure; {} dispatches, {} threads, {:?} on the GPU, {:?} in all", rig.dispatches, rig.threads, rig.gpu, start.elapsed());
    for f in &failures {
        print!("{f}");
    }
    if let Some(path) = args.iter().find_map(|a| a.strip_prefix("out=")) {
        std::fs::write(path, table).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}
