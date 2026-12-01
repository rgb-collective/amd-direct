//! Checks of the layouts from two sides.
//!
//! Against Mesa's addrlib, which describes the same hardware family from AMD's side: the
//! in-block element orders against its swizzle pattern tables, the mip chain and tail against
//! a model of its surface computation written here from its source (gfx10addrlib.cpp), and
//! whole textures against element addresses computed by addrlib's own code, built from its
//! source (addrlib_vectors.rs).
//!
//! Against the emulator this module's layouts were taken from: element addresses computed by
//! its own code for a set of textures (kyty_vectors.rs), and fixed values from its tests.

use super::addrlib_rows::{ROWS, Row};
use super::addrlib_vectors::VECTORS as ADDRLIB_VECTORS;
use super::kyty_vectors::VECTORS;
use super::*;
use std::collections::{BTreeMap, BTreeSet};

// ---------------------------------------------------------------------------------------------
// addrlib patterns

/// One address bit of a pattern: the coordinate bits XORed into it.
type Terms = Vec<(char, u32)>;

fn terms(text: &str) -> Terms {
    if text == "0" {
        return Vec::new();
    }
    text.split('^')
        .map(|t| {
            let t = t.trim();
            (t.chars().next().unwrap(), t[1..].parse().unwrap())
        })
        .collect()
}

struct Pattern {
    bits: Vec<Terms>,
}

impl Pattern {
    fn new<S: AsRef<str>>(bits: &[S]) -> Pattern {
        Pattern { bits: bits.iter().map(|b| terms(b.as_ref())).collect() }
    }

    /// The offset inside the block, as addrlib's ComputeOffsetFromSwizzlePattern forms it.
    fn eval(&self, x: u32, y: u32, z: u32) -> u32 {
        let mut offset = 0;
        for (n, bit) in self.bits.iter().enumerate() {
            let mut v = 0;
            for &(axis, index) in bit {
                v ^= match axis {
                    'X' => x >> index,
                    'Y' => y >> index,
                    'Z' => z >> index,
                    other => panic!("pattern term {other}{index}"),
                } & 1;
            }
            offset |= v << n;
        }
        offset
    }

    /// The pattern as a set of terms per bit, for comparing patterns with each other.
    fn sets(&self) -> Vec<BTreeSet<(char, u32)>> {
        self.bits.iter().map(|b| b.iter().copied().collect()).collect()
    }
}

fn family_named(name: &str) -> Family {
    *FAMILIES.iter().find(|f| f.name() == name).unwrap()
}

fn row_of(family: Family, log2: usize) -> &'static Row {
    ROWS.iter().find(|r| r.family == family.name() && r.row == 20 + log2).unwrap()
}

/// The module's equation as term sets, found by setting one coordinate bit at a time. More
/// bits are offered than a block has, so a dependence on a bit outside the block would show.
fn module_sets(block: &Block) -> Vec<BTreeSet<(char, u32)>> {
    let mut sets = vec![BTreeSet::new(); 20];
    for (axis, count) in [('X', 14), ('Y', 14), ('Z', 8)] {
        for index in 0..count {
            let v = 1u32 << index;
            let offset = match axis {
                'X' => block.offset(v, 0, 0),
                'Y' => block.offset(0, v, 0),
                _ => block.offset(0, 0, v),
            };
            for (n, set) in sets.iter_mut().enumerate() {
                if offset >> n & 1 == 1 {
                    set.insert((axis, index));
                }
            }
        }
    }
    sets
}

/// The PS5 rows: every family's equation, at every element size, equals the row of the
/// addrlib table for 16 pipes without RB+, for every coordinate of a block.
#[test]
fn equations_equal_the_addrlib_rows() {
    assert_eq!(ROWS.len(), 9 * 5);
    for row in ROWS {
        let family = family_named(row.family);
        let log2 = row.row - 20;
        let bytes = 1u32 << log2;
        let block = match Block::new(family, bytes) {
            Ok(block) => block,
            Err(_) => {
                // The one row without a counterpart here: depth with 16-byte elements.
                assert_eq!((family, bytes), (Family::Depth, 16), "{}", row.comment);
                continue;
            }
        };
        assert_eq!(block.width * block.height * block.depth * block.bytes, block.size);
        let pattern = Pattern::new(&row.bits);
        // The pattern reads no coordinate bit beyond the periods the module assumes. For the
        // S and T modes those are the block's size, so only the position inside the block
        // counts; the X modes read x and y up to bit 7 and four bits of the slice number.
        let periods = block.periods();
        let mut outside_block = BTreeSet::new();
        for bit in &pattern.bits {
            for &(axis, index) in bit {
                let (period, size) = match axis {
                    'X' => (periods[0], block.width),
                    'Y' => (periods[1], block.height),
                    'Z' => (periods[2], if family.slice_xor() { 16 } else { block.depth }),
                    _ => (0, 0),
                };
                assert!(1u32 << index < period, "{}: term {axis}{index}", row.comment);
                if 1u32 << index >= size {
                    outside_block.insert(format!("{axis}{index}"));
                }
            }
        }
        // Which rows reach beyond their block: the X modes with 8-byte elements (block 128x64)
        // through y6, and with 16-byte elements (block 64x64) through x6 and y6.
        let expected: &[&str] = match (family.slice_xor(), bytes) {
            (true, 8) => &["Y6"],
            (true, 16) => &["X6", "Y6"],
            _ => &[],
        };
        assert_eq!(outside_block.iter().map(String::as_str).collect::<Vec<_>>(), expected, "{}", row.comment);

        let mut seen = vec![false; (block.size / bytes) as usize];
        for z in 0..periods[2] {
            for block_y in (0..periods[1]).step_by(block.height as usize) {
                for block_x in (0..periods[0]).step_by(block.width as usize) {
                    // Each element has its own place: one per plane in a thin block, one per
                    // (x, y, z) in a thick one.
                    if !family.thick() || z == 0 {
                        seen.fill(false);
                    }
                    for y in block_y..block_y + block.height {
                        for x in block_x..block_x + block.width {
                            let offset = block.offset(x, y, z);
                            assert_eq!(offset, pattern.eval(x, y, z), "{} at ({x}, {y}, {z})", row.comment);
                            assert_eq!(offset % bytes, 0);
                            assert!(!std::mem::replace(&mut seen[(offset / bytes) as usize], true), "{}", row.comment);
                        }
                    }
                    if !family.thick() || z == periods[2] - 1 {
                        assert!(seen.iter().all(|&s| s), "{}", row.comment);
                    }
                }
            }
        }
    }
}

/// The X modes place the same in-block position differently in neighbouring blocks once the
/// block is smaller than 128x128 elements.
#[test]
fn x_modes_depend_on_the_block_position() {
    for family in [Family::RenderTarget, Family::Depth] {
        // 4-byte elements, block 128x128: the next block repeats the layout.
        let b = Block::new(family, 4).unwrap();
        assert_eq!((b.width, b.height), (128, 128));
        assert_eq!(b.offset(128 + 5, 128 + 9, 0), b.offset(5, 9, 0));
        // 8-byte elements, block 128x64: y6 is the parity of the block row and flips bit 11.
        let b = Block::new(family, 8).unwrap();
        assert_eq!((b.width, b.height), (128, 64));
        assert_eq!(b.offset(5, 64 + 9, 0), b.offset(5, 9, 0) ^ 0x800);
        assert_eq!(b.offset(128 + 5, 9, 0), b.offset(5, 9, 0));
    }
    // 16-byte elements, block 64x64: x6 flips bit 10 and y6 bit 11.
    let b = Block::new(Family::RenderTarget, 16).unwrap();
    assert_eq!((b.width, b.height), (64, 64));
    assert_eq!(b.offset(64 + 5, 9, 0), b.offset(5, 9, 0) ^ 0x400);
    assert_eq!(b.offset(5, 64 + 9, 0), b.offset(5, 9, 0) ^ 0x800);
    assert_eq!(b.offset(64 + 5, 64 + 9, 0), b.offset(5, 9, 0) ^ 0xc00);
    // The slice number does the same to bits 8 to 11, bit-reversed.
    assert_eq!(b.offset(5, 9, 0b0001), b.offset(5, 9, 0) ^ 0x800);
    assert_eq!(b.offset(5, 9, 0b1000), b.offset(5, 9, 0) ^ 0x100);
    assert_eq!(b.offset(5, 9, 16), b.offset(5, 9, 0));
}

// ---------------------------------------------------------------------------------------------
// The header itself

struct Header {
    /// PATINFO table name -> rows of (nibble indices, comment).
    tables: BTreeMap<String, Vec<([usize; 4], String)>>,
    /// Nibble table name -> rows of bit texts.
    nibbles: BTreeMap<String, Vec<Vec<String>>>,
}

impl Header {
    fn read() -> Header {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/ref/mesa/addrlib/gfx10SwizzlePattern.h");
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            panic!("{path}: {e}. It is Mesa's src/amd/addrlib/src/gfx10/gfx10SwizzlePattern.h; see docs/rdna4-workers.md for where reference source goes.")
        });
        let mut header = Header { tables: BTreeMap::new(), nibbles: BTreeMap::new() };
        let (mut table, mut nibble) = (None::<String>, None::<String>);
        for line in text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("const ADDR_SW_PATINFO ") {
                table = Some(rest.split('[').next().unwrap().to_string());
                nibble = None;
            } else if let Some(rest) = line.strip_prefix("const UINT_64 ") {
                nibble = Some(rest.split('[').next().unwrap().to_string());
                table = None;
            } else if line.starts_with("};") {
                (table, nibble) = (None, None);
            } else if line.starts_with('{') && line.contains('}') {
                let inner = &line[1..line.find('}').unwrap()];
                let items: Vec<&str> = inner.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                if let Some(name) = &table {
                    let n: Vec<usize> = items.iter().map(|s| s.parse().unwrap()).collect();
                    let comment = line.split("//").nth(1).unwrap().trim().to_string();
                    header.tables.entry(name.clone()).or_default().push(([n[1], n[2], n[3], n[4]], comment));
                } else if let Some(name) = &nibble {
                    header.nibbles.entry(name.clone()).or_default().push(items.iter().map(|s| s.to_string()).collect());
                }
            }
        }
        header
    }

    /// The 20 address bits of one PATINFO row, as GetSwizzlePatternFromPatternInfo assembles
    /// them.
    fn resolve(&self, table: &str, row: usize) -> (Vec<String>, &str) {
        let (n, comment) = &self.tables[table][row];
        let mut bits = Vec::new();
        for (name, index) in ["NIBBLE01", "NIBBLE2", "NIBBLE3", "NIBBLE4"].iter().zip(n) {
            bits.extend(self.nibbles[&format!("GFX10_SW_PATTERN_{name}")][*index].iter().cloned());
        }
        assert_eq!(bits.len(), 20);
        (bits, comment)
    }
}

/// The embedded rows are the header's rows, and the header's other rows say which pipe
/// configurations lay texels out like the PS5: every one for the S modes, only 16 pipes for
/// the T mode, and only 16 pipes without RB+ for the X modes.
#[test]
fn header_rows_and_pipe_configurations() {
    let header = Header::read();
    for row in ROWS {
        let (bits, comment) = header.resolve(row.table, row.row);
        assert_eq!(comment, row.comment);
        assert_eq!(&bits[..16], &row.bits[..]);
        assert!(bits[16..].iter().all(|b| b == "0"));
    }

    for family in FAMILIES {
        let base = row_of(family, 0).table;
        for (table, groups) in [(base.to_string(), 7), (base.replace("_PATINFO", "_RBPLUS_PATINFO"), 15)] {
            let rows = &header.tables[&table];
            assert_eq!(rows.len(), groups * 5, "{table}");
            let mut matching = Vec::new();
            for group in 0..groups {
                let mut equal = 0;
                let mut sizes = 0;
                for log2 in 0..5 {
                    let Ok(block) = Block::new(family, 1 << log2) else { continue };
                    let (bits, _) = header.resolve(&table, group * 5 + log2);
                    sizes += 1;
                    equal += (Pattern::new(&bits).sets() == module_sets(&block)) as u32;
                }
                // A pipe configuration matches at every element size or at none.
                assert!(equal == 0 || equal == sizes, "{table} group {group}: {equal} of {sizes} sizes match");
                if equal == sizes {
                    let comment = &rows[group * 5].1;
                    matching.push(comment.split(" 1 bpe").next().unwrap().to_string());
                }
            }
            let rb_plus = table.contains("RBPLUS");
            let expected: Vec<String> = match family {
                Family::S256 | Family::S4K | Family::S4K3D | Family::S64K | Family::S64K3D => {
                    assert_eq!(matching.len(), groups, "{table}");
                    matching.clone()
                }
                Family::Prt | Family::Prt3D if rb_plus => {
                    vec!["16 pipes (4 PKRs)".into(), "16 pipes (8 PKRs)".into(), "16 pipes (16 PKRs)".into()]
                }
                Family::RenderTarget | Family::Depth if rb_plus => Vec::new(),
                _ => vec!["16 pipes".into()],
            };
            println!(
                "{:12} {table}: {} of {groups} pipe configurations match: {matching:?}",
                family.name(),
                matching.len()
            );
            assert_eq!(matching, expected, "{table}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// A model of addrlib's surface computation (Gfx10Lib::ComputeSurfaceInfoMacroTiled,
// ComputeSurfaceInfoMicroTiled, HwlComputeSurfaceInfoLinear and the matching
// ComputeSurfaceAddrFromCoord functions), for a part with 16 pipes, a 256-byte pipe
// interleave, no RB+ and the depth-stencil mip tail fix.

const BLOCK256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

fn pow2_align(v: u32, a: u32) -> u32 {
    v.div_ceil(a) * a
}

fn mip_size(v: u32, level: u32) -> u32 {
    let v = v.max(1);
    (v >> level) + (v & ((1 << level) - 1) != 0) as u32
}

fn block_size_log2(mode: u32) -> u32 {
    match mode {
        S_256B => 8,
        S_4KB => 12,
        _ => 16,
    }
}

/// IsThick: the standard modes on a 3D resource.
fn thick(mode: u32, volume: bool) -> bool {
    volume && matches!(mode, S_4KB | S_64KB | S_T_64KB)
}

/// ComputeThinBlockDimension (one sample) and ComputeThickBlockDimension.
fn addrlib_block(mode: u32, volume: bool, log2_bytes: usize) -> [u32; 3] {
    let log2_block = block_size_log2(mode);
    if thick(mode, volume) {
        let in_1kb = log2_block - 10;
        let (average, rest) = (in_1kb / 3, in_1kb % 3);
        let [w, h, d] = BLOCK1K_3D[log2_bytes];
        [w << average, h << (average + rest / 2), d << (average + (rest != 0) as u32)]
    } else {
        let elements = log2_block - log2_bytes as u32;
        let log2_width = (elements + 1) / 2;
        [1 << log2_width, 1 << (elements - log2_width), 1]
    }
}

/// GetMaxNumMipsInTail.
fn max_mips_in_tail(log2_block: u32, thin: bool) -> u32 {
    let mut effective = log2_block;
    if !thin {
        effective -= (log2_block - 8) / 3;
    }
    if effective <= 11 { 1 + (1 << (effective - 9)) } else { effective - 4 }
}

/// GetMipTailDim, with the adjustment ComputeSurfaceInfoMacroTiled makes for depth modes.
fn tail_max_dim(mode: u32, volume: bool, log2_bytes: usize) -> [u32; 2] {
    let log2_block = block_size_log2(mode);
    let [mut w, mut h, _] = addrlib_block(mode, volume, log2_bytes);
    if thick(mode, volume) {
        match log2_block % 3 {
            0 => h >>= 1,
            1 => w >>= 1,
            _ => {}
        }
    } else if log2_block & 1 == 1 {
        h >>= 1;
    } else {
        w >>= 1;
    }
    if mode == Z_X_64KB && log2_bytes <= 1 {
        w /= BLOCK256_2D[log2_bytes][0] / BLOCK256_2D[2][0];
        h /= BLOCK256_2D[log2_bytes][1] / BLOCK256_2D[2][1];
    }
    [w, h]
}

/// The position of the level `index` levels into the tail, in elements.
fn tail_coord(mode: u32, volume: bool, log2_bytes: usize, index: u32) -> ([u32; 2], u32) {
    let log2_block = block_size_log2(mode);
    let thin = !thick(mode, volume);
    let m = max_mips_in_tail(log2_block, thin) - 1 - index;
    let mip_offset: u32 = if m > 6 { 16 << m } else { m << 8 };
    let mut x = (mip_offset >> 9 & 1)
        | (mip_offset >> 10 & 2)
        | (mip_offset >> 11 & 4)
        | (mip_offset >> 12 & 8)
        | (mip_offset >> 13 & 16)
        | (mip_offset >> 14 & 32);
    let mut y = (mip_offset >> 8 & 1)
        | (mip_offset >> 9 & 2)
        | (mip_offset >> 10 & 4)
        | (mip_offset >> 11 & 8)
        | (mip_offset >> 12 & 16)
        | (mip_offset >> 13 & 32);
    if log2_block & 1 == 1 {
        std::mem::swap(&mut x, &mut y);
        if log2_bytes & 1 == 1 {
            y = y << 1 | x & 1;
            x >>= 1;
        }
    }
    let unit = if thin { BLOCK256_2D[log2_bytes] } else { [BLOCK256_3D[log2_bytes][0], BLOCK256_3D[log2_bytes][1]] };
    ([x * unit[0], y * unit[1]], mip_offset)
}

struct ModelMip {
    pitch: u32,
    macro_block_offset: u64,
    /// mipTailCoordX/Y; applied when the tail offset is not zero, as addrlib does.
    tail: Option<([u32; 2], u32)>,
}

struct Model {
    mode: u32,
    bytes: u32,
    block: [u32; 3],
    thin: bool,
    /// sliceSize: bytes of the mip chain of one slice (one depth plane's share for thick).
    slice_size: u64,
    surf_size: u64,
    first_in_tail: u32,
    mips: Vec<ModelMip>,
    pattern: Option<Pattern>,
    pipe_bank_xor: u32,
}

impl Model {
    /// `cols`, `rows`: level 0 in elements. `slices`: array layers, or depth.
    fn new(s: &Surface) -> Model {
        let log2_bytes = s.bytes.trailing_zeros() as usize;
        let (cols, rows) = (s.width.div_ceil(s.texels), s.height.div_ceil(s.texels));
        let num_slices = if s.volume { s.depth } else { s.layers };
        let bytes = s.bytes as u64;
        let mut mips = Vec::new();

        if s.mode == LINEAR {
            let pitch_align = 256 / s.bytes;
            let mut slice_size = 0;
            for level in (0..s.levels).rev() {
                let pitch = pow2_align(mip_size(cols, level), pitch_align);
                mips.push(ModelMip { pitch, macro_block_offset: slice_size, tail: None });
                slice_size += pitch as u64 * mip_size(rows, level) as u64 * bytes;
            }
            mips.reverse();
            return Model {
                mode: s.mode,
                bytes: s.bytes,
                block: [pitch_align, 1, 1],
                thin: true,
                slice_size,
                surf_size: slice_size * num_slices as u64,
                first_in_tail: s.levels,
                mips,
                pattern: None,
                pipe_bank_xor: 0,
            };
        }

        let family = Family::of(s.mode, s.volume).unwrap().unwrap();
        let pattern = Some(Pattern::new(&row_of(family, log2_bytes).bits));
        let block = addrlib_block(s.mode, s.volume, log2_bytes);
        let [bw, bh, bd] = block;
        let thin = !thick(s.mode, s.volume);
        let log2_block = block_size_log2(s.mode);
        let block_size = 1u64 << log2_block;
        // addrlib masks the pipe-bank XOR to the pipe bits and the bank bits a block has.
        let bank_bits = if log2_block > 8 + 4 + 2 { (log2_block - 14).min(4) } else { 0 };
        let pipe_bank_mask = 0xf | ((1 << bank_bits) - 1) << (4 + 2);
        let xor = matches!(s.mode, Z_X_64KB | R_X_64KB);
        let pipe_bank_xor = if xor { ((s.pipe_bank_xor & pipe_bank_mask) << 8) & (block_size as u32 - 1) } else { 0 };

        if s.mode == S_256B {
            // Micro-tiled: no tail, smallest level first.
            let mut slice_size = 0;
            for level in (0..s.levels).rev() {
                let pitch = pow2_align(mip_size(cols, level), bw);
                let height = pow2_align(mip_size(rows, level), bh);
                mips.push(ModelMip { pitch, macro_block_offset: slice_size, tail: None });
                slice_size += pitch as u64 * height as u64 * bytes;
            }
            mips.reverse();
            let surf_size = slice_size * num_slices as u64;
            return Model {
                mode: s.mode,
                bytes: s.bytes,
                block,
                thin,
                slice_size,
                surf_size,
                first_in_tail: s.levels,
                mips,
                pattern,
                pipe_bank_xor,
            };
        }

        let aligned_slices = pow2_align(num_slices, bd);
        if s.levels == 1 {
            let pitch = pow2_align(cols, bw);
            let slice_size = pitch as u64 * pow2_align(rows, bh) as u64 * bytes;
            mips.push(ModelMip { pitch, macro_block_offset: 0, tail: None });
            return Model {
                mode: s.mode,
                bytes: s.bytes,
                block,
                thin,
                slice_size,
                surf_size: slice_size * aligned_slices as u64,
                first_in_tail: 1,
                mips,
                pattern,
                pipe_bank_xor,
            };
        }

        let tail_dim = tail_max_dim(s.mode, s.volume, log2_bytes);
        let max_in_tail = max_mips_in_tail(log2_block, thin);
        let mut first_in_tail = s.levels;
        let mut chain = 0u64;
        let mut pitches = Vec::new();
        let mut mip_slice_sizes = Vec::new();
        for level in 0..s.levels {
            let (w, h) = (mip_size(cols, level), mip_size(rows, level));
            if w <= tail_dim[0] && h <= tail_dim[1] && s.levels - level <= max_in_tail {
                first_in_tail = level;
                chain += block_size / bd as u64;
                break;
            }
            let pitch = pow2_align(w, bw);
            let slice = pitch as u64 * pow2_align(h, bh) as u64 * bytes;
            pitches.push(pitch);
            mip_slice_sizes.push(slice * bd as u64);
            chain += slice;
        }
        let mut macro_block_offset = if first_in_tail != s.levels { block_size } else { 0 };
        let mut outside = Vec::new();
        for level in (0..first_in_tail as usize).rev() {
            outside.push(ModelMip { pitch: pitches[level], macro_block_offset, tail: None });
            macro_block_offset += mip_slice_sizes[level];
        }
        outside.reverse();
        mips.extend(outside);
        let mut pitch = tail_dim[0];
        for level in first_in_tail..s.levels {
            let unit = if thin { BLOCK256_2D[log2_bytes][0] } else { BLOCK256_3D[log2_bytes][0] };
            mips.push(ModelMip {
                pitch,
                macro_block_offset: 0,
                tail: Some(tail_coord(s.mode, s.volume, log2_bytes, level - first_in_tail)),
            });
            pitch = (pitch >> 1).max(unit);
        }
        Model {
            mode: s.mode,
            bytes: s.bytes,
            block,
            thin,
            slice_size: chain,
            surf_size: chain * aligned_slices as u64,
            first_in_tail,
            mips,
            pattern,
            pipe_bank_xor,
        }
    }

    /// ComputeSurfaceAddrFromCoord: `slice` is the array layer or depth plane.
    fn addr(&self, level: u32, x: u32, y: u32, slice: u32) -> u64 {
        let mip = &self.mips[level as usize];
        if self.mode == LINEAR {
            return self.slice_size * slice as u64
                + mip.macro_block_offset
                + (y as u64 * mip.pitch as u64 + x as u64) * self.bytes as u64;
        }
        let [bw, bh, bd] = self.block;
        let (slice_size, slice_id) =
            if self.thin { (self.slice_size, slice) } else { (self.slice_size * bd as u64, slice / bd) };
        let (mut sx, mut sy) = (x, y);
        if let Some(([tx, ty], tail_offset)) = mip.tail {
            if tail_offset != 0 {
                (sx, sy) = (x + tx, y + ty);
            }
        }
        let block_index = (y / bh) as u64 * (mip.pitch / bw) as u64 + (x / bw) as u64;
        let block_offset = self.pattern.as_ref().unwrap().eval(sx, sy, slice);
        slice_size * slice_id as u64
            + mip.macro_block_offset
            + (block_index << block_size_log2(self.mode))
            + (block_offset ^ self.pipe_bank_xor) as u64
    }
}

/// Block shapes, tail capacity, tail limits and tail positions are addrlib's.
#[test]
fn blocks_and_tails_equal_addrlib() {
    for mode in MODES {
        for volume in [false, true] {
            let Ok(Some(family)) = Family::of(mode, volume) else { continue };
            for log2 in 0..5usize {
                let Ok(block) = Block::new(family, 1 << log2) else { continue };
                assert_eq!(block.size, 1 << block_size_log2(mode));
                assert_eq!(
                    [block.width, block.height, block.depth],
                    addrlib_block(mode, volume, log2),
                    "{family:?} {log2}"
                );
                if mode == S_256B {
                    assert!(tail_locations(family, log2).is_none() && tail_limits(&block).is_none());
                    continue;
                }
                let locations = tail_locations(family, log2).unwrap();
                let max = max_mips_in_tail(block_size_log2(mode), !thick(mode, volume));
                assert_eq!(locations.len() as u32, max, "{family:?} {log2}");
                for index in 0..max {
                    assert_eq!(
                        locations[index as usize],
                        tail_coord(mode, volume, log2, index).0,
                        "{family:?} {log2} {index}"
                    );
                }
                let [w, h] = tail_max_dim(mode, volume, log2);
                assert_eq!(tail_limits(&block), Some((w, h)), "{family:?} {log2}");
            }
        }
    }
}

fn surface(mode: u32, bytes: u32, texels: u32, size: [u32; 3], slices: u32, levels: u32, volume: bool) -> Surface {
    Surface {
        mode,
        bytes,
        texels,
        width: size[0],
        height: size[1],
        depth: if volume { size[2] } else { 1 },
        layers: if volume { 1 } else { slices },
        levels,
        volume,
        pipe_bank_xor: 0,
    }
}

/// Textures of every mode and element size that exercise several blocks per row, sizes that
/// are not powers of two, full mip chains with tails, array layers and several block slices.
fn sample_surfaces() -> Vec<Surface> {
    let mut out = Vec::new();
    for mode in MODES {
        for bytes in [1, 2, 4, 8, 16] {
            if mode == Z_X_64KB && bytes == 16 {
                continue;
            }
            // The last has more levels than its size gives it texels for, which is the only way
            // a thin tail can be asked to hold more levels than it has places.
            for (w, h, layers, levels) in [
                (1, 1, 1, 1),
                (300, 200, 1, 1),
                (260, 130, 3, 9),
                (33, 517, 2, 10),
                (16, 16, 1, 5),
                (64, 64, 18, 7),
                (4, 4, 1, 13),
            ] {
                out.push(surface(mode, bytes, 1, [w, h, 1], layers, levels, false));
            }
            if bytes >= 8 && mode != Z_X_64KB {
                // Block-compressed: 4x4 texels per element.
                out.push(surface(mode, bytes, 4, [259, 131, 1], 2, 9, false));
                out.push(surface(mode, bytes, 4, [1030, 6, 1], 1, 11, false));
            }
            if mode == S_256B {
                continue;
            }
            // The last is deep and narrow: its level count comes from the depth, so the first
            // levels fit the tail's size but not its number of places.
            for (w, h, d, levels) in
                [(40, 36, 70, 1), (40, 36, 70, 6), (9, 5, 3, 3), (130, 70, 33, 8), (8, 8, 64, 4), (16, 8, 200, 8)]
            {
                out.push(surface(mode, bytes, 1, [w, h, d], 1, levels, true));
            }
        }
    }
    // The X modes with a pipe-bank XOR value.
    for (mode, pipe_bank_xor) in [(R_X_64KB, 0x45), (R_X_64KB, 0xff), (Z_X_64KB, 0x8a)] {
        let mut s = surface(mode, 4, 1, [300, 200, 1], 3, 5, false);
        s.pipe_bank_xor = pipe_bank_xor;
        out.push(s);
    }
    out
}

/// Every element of every sample texture is where addrlib puts it, no two elements share a
/// place, and all of them lie inside the surface.
#[test]
fn every_element_is_where_addrlib_puts_it() {
    let mut elements = 0u64;
    for s in sample_surfaces() {
        let layout = Layout::new(&s).unwrap_or_else(|e| panic!("{s:?}: {e}"));
        let model = Model::new(&s);
        assert_eq!(layout.total_size, model.surf_size, "{s:?}");
        assert_eq!(layout.first_tail_level, model.first_in_tail, "{s:?}");
        let per_plane = if model.thin { model.slice_size } else { model.slice_size * model.block[2] as u64 };
        assert_eq!(layout.slice_size, per_plane, "{s:?}");
        let mut used = vec![false; (layout.total_size / s.bytes as u64) as usize];
        for (level, mip) in layout.mips.iter().enumerate() {
            let level = level as u32;
            // The real size of a level never exceeds the size the layout reserves for it.
            let (w, h, d) = s.level_texels(level);
            assert_eq!((mip.width, mip.height, mip.depth), (w, h, d));
            assert_eq!((mip.cols, mip.rows), (w.div_ceil(s.texels), h.div_ceil(s.texels)));
            for z in 0..mip.slices(&s) {
                for y in 0..mip.rows {
                    for x in 0..mip.cols {
                        let at = layout.offset(level, x, y, z);
                        assert_eq!(at, model.addr(level, x, y, z), "{s:?} level {level} ({x}, {y}, {z})");
                        assert_eq!(at % s.bytes as u64, 0);
                        assert!(
                            !std::mem::replace(&mut used[(at / s.bytes as u64) as usize], true),
                            "{s:?} level {level} ({x}, {y}, {z})"
                        );
                        elements += 1;
                    }
                }
            }
        }
        assert!(layout.used_size() <= layout.total_size);
    }
    println!("{elements} elements compared");
}

// ---------------------------------------------------------------------------------------------
// Fixed vectors from the emulator (KytyPS5 tests/ShaderRecompilerComputeTests.cpp and the
// static assertions of src/graphics/guest_gpu/tile.cpp)

#[test]
fn emulator_vectors() {
    let at = |family, bytes, x, y, z| Block::new(family, bytes).unwrap().offset(x, y, z);
    assert_eq!(at(Family::S64K, 4, 64, 0, 0), 0x8000);
    assert_eq!(at(Family::Prt, 4, 64, 0, 0), 0x8100);
    assert_eq!(at(Family::S64K3D, 4, 16, 0, 0), 0x8000);
    assert_eq!(at(Family::Prt3D, 4, 16, 0, 0), 0x8400);
    assert_eq!(at(Family::RenderTarget, 4, 0, 0, 1), 0x800);
    assert_eq!(at(Family::Depth, 4, 0, 0, 15), 0xf00);
    let b = Block::new(Family::S64K3D, 4).unwrap();
    assert_eq!((b.width, b.height, b.depth), (32, 32, 16));

    assert_eq!(at(Family::Depth, 1, 2, 0, 0), 0x04);
    assert_eq!(at(Family::Depth, 1, 0, 1, 0), 0x02);
    assert_eq!(at(Family::Depth, 1, 3, 5, 0), 0x27);
    assert_eq!(at(Family::Depth, 2, 2, 0, 0), 0x08);
    assert_eq!(at(Family::Depth, 2, 0, 1, 0), 0x04);
    assert_eq!(at(Family::Depth, 2, 3, 5, 0), 0x4e);
    assert_eq!(at(Family::Depth, 4, 2, 0, 0), 0x10);
    assert_eq!(at(Family::Depth, 4, 0, 1, 0), 0x08);
    assert_eq!(at(Family::Depth, 4, 3, 5, 0), 0x9c);

    // 256B_S, 4-byte elements, 65x33, 7 levels.
    let l = Layout::new(&surface(S_256B, 4, 1, [65, 33, 1], 1, 7, false)).unwrap();
    assert_eq!((l.total_size, l.base_align), (0x4700, 0x100));
    assert_eq!((l.mips[0].pitch, l.mips[0].rows_padded), (72, 40));
    let offsets: Vec<u64> = l.mips.iter().map(|m| m.offset).collect();
    let sizes: Vec<u64> = l.mips.iter().map(|m| m.size).collect();
    assert_eq!(offsets, [0x1a00, 0xb00, 0x500, 0x300, 0x200, 0x100, 0]);
    assert_eq!(sizes, [0x2d00, 0xf00, 0x600, 0x200, 0x100, 0x100, 0x100]);

    // 64KB_S, 4-byte elements, 256x256, 5 levels, 6 layers.
    let l = Layout::new(&surface(S_64KB, 4, 1, [256, 256, 1], 6, 5, false)).unwrap();
    assert_eq!((l.total_size, l.slice_size), (0x240000, 0x60000));
    assert_eq!(l.mips[0].offset + l.mips[0].size * 6, 0x1a0000);

    // BC3 (16-byte blocks of 4x4 texels) in 4KB_S: at 32x64 texels level 0 starts the tail, at
    // 64x64 it is too wide for it and level 1 does.
    for (width, levels) in [(32, 7), (64, 7), (64, 1), (32, 1)] {
        let l = Layout::new(&surface(S_4KB, 16, 4, [width, 64, 1], 1, levels, false)).unwrap();
        assert_eq!(l.first_tail_level, if width == 32 && levels > 1 { 0 } else { 1 });
        assert_eq!(l.total_size, if width == 64 && levels > 1 { 0x2000 } else { 0x1000 });
    }
    // BC5 in 64KB_S, 1024x1024 with a full mip chain.
    let l = Layout::new(&surface(S_64KB, 16, 4, [1024, 1024, 1], 1, 11, false)).unwrap();
    assert_eq!(l.total_size, 0x160000);
}

/// Every element of every texture in kyty_vectors.rs is where the emulator's own code puts it,
/// and where the emulator has no layout this module has none either.
#[test]
fn emulator_element_addresses() {
    let mut elements = 0;
    for v in VECTORS {
        let f = format(v.format).unwrap();
        let s = if v.volume {
            Surface::new_3d(v.mode, f, v.size[0], v.size[1], v.size[2], v.levels)
        } else {
            Surface::new_2d(v.mode, f, v.size[0], v.size[1], v.layers, v.levels)
        };
        let Some((total_size, slice_size, first_tail_level, count, hash)) = v.layout else {
            assert!(Layout::new(&s).is_err(), "{s:?}");
            continue;
        };
        let layout = Layout::new(&s).unwrap_or_else(|e| panic!("{s:?}: {e}"));
        assert_eq!(
            (layout.total_size, layout.slice_size, layout.first_tail_level),
            (total_size, slice_size, first_tail_level),
            "{s:?}"
        );
        assert_eq!(address_hash(&layout), (count, hash), "{s:?}");
        elements += count;
    }
    println!("{} textures, {elements} elements", VECTORS.len());
}

/// The number of elements of a texture and the FNV-1a hash of their byte offsets as
/// little-endian u64 values: levels in order, each slice by slice and row by row. This is what
/// the vector tools print for the emulator's code and for addrlib's.
fn address_hash(layout: &Layout) -> (u64, u64) {
    let (mut fnv, mut n) = (0xcbf29ce484222325u64, 0u64);
    for (level, mip) in layout.mips.iter().enumerate() {
        for z in 0..mip.slices(&layout.surface) {
            for y in 0..mip.rows {
                layout
                    .row(level as u32, y, z, |_, at| {
                        for byte in (at as u64).to_le_bytes() {
                            fnv = (fnv ^ byte as u64).wrapping_mul(0x100000001b3);
                        }
                        n += 1;
                        Ok(())
                    })
                    .unwrap();
            }
        }
    }
    (n, fnv)
}

/// Every element of every texture in addrlib_vectors.rs is where addrlib's own code puts it
/// for a 16-pipe part without RB+: sizes around a block and around the mip tail limit, single
/// rows and columns, every kind of level count, layers, volumes around a block depth,
/// block-compressed textures and pipe-bank XOR values. Where addrlib refuses a description
/// this module refuses it too.
#[test]
fn addrlib_element_addresses() {
    let (mut elements, mut refused) = (0, 0);
    for v in ADDRLIB_VECTORS {
        let &super::addrlib_vectors::V(mode, number, size, levels, layers, volume, pipe_bank_xor, expected) = v;
        let f = format(number).unwrap();
        let mut s = if volume {
            Surface::new_3d(mode, f, size[0], size[1], size[2], levels)
        } else {
            Surface::new_2d(mode, f, size[0], size[1], layers, levels)
        };
        s.pipe_bank_xor = pipe_bank_xor;
        let Some((total_size, slice_size, first_tail_level, count, hash)) = expected else {
            assert!(Layout::new(&s).is_err(), "{s:?}");
            refused += 1;
            continue;
        };
        let layout = Layout::new(&s).unwrap_or_else(|e| panic!("{s:?}: {e}"));
        assert_eq!(
            (layout.total_size, layout.slice_size, layout.first_tail_level),
            (total_size, slice_size, first_tail_level),
            "{s:?}"
        );
        assert_eq!(address_hash(&layout), (count, hash), "{s:?}");
        // No two elements share a place and all lie inside the surface.
        let mut used = vec![false; (layout.total_size / s.bytes as u64) as usize];
        for (level, mip) in layout.mips.iter().enumerate() {
            for z in 0..mip.slices(&s) {
                for y in 0..mip.rows {
                    for x in 0..mip.cols {
                        let at = layout.offset(level as u32, x, y, z);
                        assert!(
                            !std::mem::replace(&mut used[(at / s.bytes as u64) as usize], true),
                            "{s:?} level {level} ({x}, {y}, {z})"
                        );
                    }
                }
            }
        }
        elements += count;
    }
    println!("{} textures ({refused} refused), {elements} elements", ADDRLIB_VECTORS.len());
    // The only descriptions addrlib refuses in the set are depth surfaces with 16-byte
    // elements and block-compressed depth surfaces.
    assert_eq!(refused, ADDRLIB_VECTORS.iter().filter(|v| v.0 == Z_X_64KB && matches!(v.1, 77 | 169 | 173)).count());
}

// ---------------------------------------------------------------------------------------------
// Conversion

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn fill(&mut self, out: &mut [u8]) {
        for b in out {
            *b = (self.next() >> 24) as u8;
        }
    }
}

/// detile and tile move every element between the address `Layout::offset` gives (checked
/// against addrlib above) and its place in the plain rows, and touch nothing else.
#[test]
fn detile_and_tile_follow_the_layout() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for s in sample_surfaces() {
        let layout = Layout::new(&s).unwrap();
        let bytes = s.bytes as usize;
        let mut memory = vec![0u8; layout.total_size as usize];
        rng.fill(&mut memory);

        let levels = detile(&s, &memory).unwrap();
        assert_eq!(levels.len(), s.levels as usize);
        for (level, data) in levels.iter().enumerate() {
            let mip = &layout.mips[level];
            assert_eq!((data.width, data.height, data.cols, data.rows), (mip.width, mip.height, mip.cols, mip.rows));
            assert_eq!(data.data.len(), data.slices as usize * data.slice_bytes());
            for z in 0..data.slices {
                for y in 0..data.rows {
                    for x in 0..data.cols {
                        let at = layout.offset(level as u32, x, y, z) as usize;
                        assert_eq!(
                            data.element(x, y, z),
                            &memory[at..at + bytes],
                            "{s:?} level {level} ({x}, {y}, {z})"
                        );
                    }
                }
            }
        }

        // Tiling into other memory replaces exactly the elements.
        let mut other = vec![0u8; memory.len()];
        rng.fill(&mut other);
        let before = other.clone();
        tile_into(&s, &levels, &mut other).unwrap();
        let mut element = vec![false; memory.len()];
        for (level, mip) in layout.mips.iter().enumerate() {
            for z in 0..mip.slices(&s) {
                for y in 0..mip.rows {
                    for x in 0..mip.cols {
                        let at = layout.offset(level as u32, x, y, z) as usize;
                        element[at..at + bytes].fill(true);
                    }
                }
            }
        }
        for (at, &is_element) in element.iter().enumerate() {
            assert_eq!(other[at], if is_element { memory[at] } else { before[at] }, "{s:?} byte {at:#x}");
        }
        assert_eq!(detile(&s, &other).unwrap(), levels);

        // Memory cut off after the last element still converts; one byte less does not.
        let used = layout.used_size() as usize;
        assert_eq!(detile(&s, &memory[..used]).unwrap(), levels);
        assert!(detile(&s, &memory[..used - 1]).is_err());
        assert!(tile_into(&s, &levels, &mut other[..used - 1]).is_err());
    }
}

/// A render target moved to the layouts the iGPU can address and back keeps every texel.
#[test]
fn retile_round_trip() {
    let mut rng = Rng(7);
    for from in [R_X_64KB, Z_X_64KB, S_T_64KB] {
        for (bytes, layers, levels) in [(4, 1, 1), (8, 2, 6), (2, 3, 4)] {
            let s = surface(from, bytes, 1, [321, 179, 1], layers, levels, false);
            let mut memory = vec![0u8; Layout::new(&s).unwrap().total_size as usize];
            rng.fill(&mut memory);
            let texels = detile(&s, &memory).unwrap();
            for to in [LINEAR, S_64KB, S_4KB, S_256B] {
                assert!(same_on_every_gfx10(to));
                let (shadow, shadow_memory) = retile(&s, &memory, to).unwrap();
                assert_eq!(shadow.mode, to);
                assert_eq!(shadow_memory.len() as u64, Layout::new(&shadow).unwrap().total_size);
                assert_eq!(detile(&shadow, &shadow_memory).unwrap(), texels);
                let (back, back_memory) = retile(&shadow, &shadow_memory, from).unwrap();
                assert_eq!(back, s);
                assert_eq!(detile(&back, &back_memory).unwrap(), texels);
            }
        }
    }
}

#[test]
fn rejected_descriptions() {
    let ok = surface(S_64KB, 4, 1, [64, 64, 1], 1, 1, false);
    assert!(Layout::new(&ok).is_ok());
    for bad in [
        Surface { mode: 2, ..ok.clone() },
        Surface { bytes: 12, ..ok.clone() },
        Surface { bytes: 32, ..ok.clone() },
        Surface { levels: 0, ..ok.clone() },
        Surface { levels: 17, ..ok.clone() },
        Surface { width: 0, ..ok.clone() },
        Surface { depth: 2, ..ok.clone() },
        Surface { texels: 2, ..ok.clone() },
        Surface { mode: Z_X_64KB, bytes: 16, ..ok.clone() },
        Surface { mode: Z_X_64KB, bytes: 8, texels: 4, ..ok.clone() },
        Surface { mode: S_256B, volume: true, ..ok.clone() },
        Surface { volume: true, layers: 2, ..ok.clone() },
    ] {
        assert!(Layout::new(&bad).is_err(), "{bad:?}");
    }
    let levels = ok.blank_levels().unwrap();
    assert!(tile(&ok, &levels[..0]).is_err());
    let mut wrong = levels.clone();
    wrong[0].cols = 63;
    assert!(tile(&ok, &wrong).is_err());
}

// ---------------------------------------------------------------------------------------------
// Formats

/// The element size follows from the name, the components are the name's fields from the
/// least significant bit up, and the numbers are Mesa's.
#[test]
fn format_table() {
    let mut last = 0;
    for f in FORMATS {
        assert!(f.number > last, "{}", f.name);
        last = f.number;
        assert_eq!(format(f.number), Some(f));
        assert_eq!(format_named(f.name), Some(f));
        if f.kind == Kind::BlockCompressed {
            let wide = ["BC1", "BC4"].iter().any(|p| f.name.starts_with(p));
            assert_eq!((f.bytes, f.texels), (if wide { 8 } else { 16 }, 4), "{}", f.name);
            continue;
        }
        let fields: Vec<u32> = f.name.split('_').filter_map(|p| p.parse().ok()).collect();
        assert_eq!(fields.iter().sum::<u32>(), f.bytes * 8, "{}", f.name);
        assert_eq!(f.texels, 1);
        // The name lists the fields from the most significant bit down; X is the lowest field.
        assert_eq!(f.comps.len(), fields.len(), "{}", f.name);
        let mut shift = 0;
        for (comp, &bits) in f.comps.iter().zip(fields.iter().rev()) {
            assert_eq!((comp.shift as u32, comp.bits as u32), (shift, bits), "{}", f.name);
            shift += bits;
        }
        assert_eq!(shift, f.bytes * 8, "{}", f.name);
    }
    // Only block-compressed formats are without component fields.
    assert!(FORMATS.iter().all(|f| f.comps.is_empty() == (f.kind == Kind::BlockCompressed)));

    // The packed formats, as (bit offset, width) of X, Y, Z, W, from sources other than the
    // names. The emulator's buffer-fetch table (KytyPS5 shader/recompiler/BufferFormat.h, which
    // names formats from the least significant field up: its 11_11_10 is number 36) gives the
    // first four families, and its texture upload path (the 10_11_11 and 2_10_10_10 colour
    // transforms followed by the BGRA and ABGR component mappings of textureCommon.cpp) agrees
    // on 43 and 44. Mesa's ac_formats.c gives the channel sizes from the least significant bit
    // up for 1_5_5_5 (5, 5, 5, 1), 5_5_5_1 (1, 5, 5, 5), 2_10_10_10 (10, 10, 10, 2) and, as a
    // colour-buffer format, 10_10_10_2 (2, 10, 10, 10).
    let packed: [(u32, &[(u8, u8)]); 7] = [
        (36, &[(0, 11), (11, 11), (22, 10)]),
        (43, &[(0, 10), (10, 11), (21, 11)]),
        (44, &[(0, 2), (2, 10), (12, 10), (22, 10)]),
        (50, &[(0, 10), (10, 10), (20, 10), (30, 2)]),
        (133, &[(0, 5), (5, 6), (11, 5)]),
        (134, &[(0, 5), (5, 5), (10, 5), (15, 1)]),
        (135, &[(0, 1), (1, 5), (6, 5), (11, 5)]),
    ];
    for (number, fields) in packed {
        let f = format(number).unwrap();
        let comps: Vec<(u8, u8)> = f.comps.iter().map(|c| (c.shift, c.bits)).collect();
        assert_eq!(comps, fields, "{}", f.name);
    }
    assert_eq!(format(43).unwrap().name, "11_11_10_FLOAT");
    assert_eq!(format(44).unwrap().name, "10_10_10_2_UNORM");
    assert!(format(0).is_none() && format(131).is_none() && format(183).is_none());

    // Against the register database, when it is there.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/ref/mesa/registers/gfx10-rsrc.json");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}. It is Mesa's src/amd/registers/gfx10-rsrc.json."));
    let mut found = 0;
    for line in text.lines() {
        let Some((_, rest)) = line.split_once("\"name\": \"GFX10_FORMAT_") else { continue };
        let (name, rest) = rest.split_once('"').unwrap();
        let number: u32 = rest.trim_start_matches(", \"value\": ").trim_end_matches([',', '}']).parse().unwrap();
        match format(number) {
            Some(f) => {
                assert_eq!(f.name, name.trim());
                found += 1;
            }
            None => assert!(format_named(name.trim()).is_none()),
        }
    }
    assert_eq!(found, FORMATS.len());
}

#[test]
fn colour_decoding() {
    let decode = |name: &str, raw: u128| {
        let f = format_named(name).unwrap();
        f.decode(&raw.to_le_bytes()[..f.bytes as usize]).unwrap()
    };
    assert_eq!(decode("8_8_8_8_UNORM", 0x40_00_80_ff), [1.0, 128.0 / 255.0, 0.0, 64.0 / 255.0]);
    assert_eq!(decode("32_FLOAT", 0.25f32.to_bits() as u128), [0.25, 0.0, 0.0, 1.0]);
    // Halves: 1.0, 0.5, 2.0, -1.0.
    assert_eq!(decode("16_16_16_16_FLOAT", 0xbc00_4000_3800_3c00), [1.0, 0.5, 2.0, -1.0]);
    assert_eq!(decode("16_FLOAT", 0x0001), [2f32.powi(-24), 0.0, 0.0, 1.0]);
    // 11-bit floats have a 6-bit mantissa, 10-bit floats a 5-bit one, both below a 5-bit
    // exponent biased by 15: 1.0 is 0x3c0 and 0x1e0, 0.5 is 0x380, 2.0 is 0x200 in 10 bits.
    assert_eq!(decode("10_11_11_FLOAT", 0x3c0 | 0x380 << 11 | 0x200 << 22), [1.0, 0.5, 2.0, 1.0]);
    // 11_11_10 has the 10-bit float at the bottom, as X: 1.0 is 0x1e0 there, and 2.0 is 0x400
    // in the 11-bit Z on top.
    assert_eq!(decode("11_11_10_FLOAT", 0x1e0 | 0x380 << 10 | 0x400 << 21), [1.0, 0.5, 2.0, 1.0]);
    assert_eq!(decode("10_11_11_FLOAT", 0x3e0 | 0x1f0 << 22), [1.5, 0.0, 1.5, 1.0]);
    assert_eq!(decode("2_10_10_10_UNORM", 1023 | 511 << 20 | 3 << 30), [1.0, 0.0, 511.0 / 1023.0, 1.0]);
    // 10_10_10_2 has the 2-bit field at the bottom, as X.
    assert_eq!(decode("10_10_10_2_UNORM", 2 | 1023 << 2 | 511 << 22), [2.0 / 3.0, 1.0, 0.0, 511.0 / 1023.0]);
    assert_eq!(decode("5_5_5_1_UNORM", 1 | 31 << 6), [1.0, 0.0, 1.0, 0.0]);
    assert!(format_named("BC1_UNORM").unwrap().decode(&[0; 8]).is_none());
    assert!(format_named("8_8_8_8_UINT").unwrap().decode(&[0; 4]).is_none());

    let one_level = |name: &str, elements: &[u128]| {
        let f = format_named(name).unwrap();
        let s = Surface::new_2d(LINEAR, f, elements.len() as u32, 1, 1, 1);
        let mut levels = s.blank_levels().unwrap();
        for (i, e) in elements.iter().enumerate() {
            levels[0].data[i * f.bytes as usize..][..f.bytes as usize]
                .copy_from_slice(&e.to_le_bytes()[..f.bytes as usize]);
        }
        (f, levels.remove(0))
    };
    let view = View::default();
    let (f, level) = one_level("8_8_8_8_UNORM", &[0x40_00_80_ff, 0xff_10_20_30]);
    assert_eq!(to_rgb8(f, &level, 0, &view).unwrap(), [0xff, 0x80, 0x00, 0x30, 0x20, 0x10]);
    // sRGB textures show their stored bytes.
    let all: Vec<u128> = (0..256u128).map(|v| v | v << 8 | (255 - v) << 16).collect();
    let (f, level) = one_level("8_8_8_8_SRGB", &all);
    let rgb = to_rgb8(f, &level, 0, &view).unwrap();
    for v in 0..256usize {
        assert_eq!(rgb[v * 3..v * 3 + 3], [v as u8, v as u8, 255 - v as u8]);
    }
    // W has no transfer function: selected into a colour channel it shows its stored byte too.
    let alpha: Vec<u128> = (0..256u128).map(|v| v << 24).collect();
    let (f, level) = one_level("8_8_8_8_SRGB", &alpha);
    let rgb = to_rgb8(f, &level, 0, &View { dst_sel: 7 | 7 << 3 | 1 << 6 | 1 << 9, ..view }).unwrap();
    for v in 0..256usize {
        assert_eq!(rgb[v * 3..v * 3 + 3], [v as u8, v as u8, 255]);
    }
    // Linear 0.5 is 188 in sRGB; 1.0 and above clamp to 255; 1.0 compressed is 0.5.
    let (f, level) = one_level("16_16_16_16_FLOAT", &[0x3c00_4000_3c00_3800, 0x3c00_0000_8000_fe00]);
    assert_eq!(to_rgb8(f, &level, 0, &view).unwrap(), [188, 255, 255, 0, 0, 0]);
    assert_eq!(to_rgb8(f, &level, 0, &View { compress: true, ..view }).unwrap()[1], 188);
    assert_eq!(to_rgb8(f, &level, 0, &View { exposure: 2.0, ..view }).unwrap()[0], 255);
    // A one-component float shown as grey through DST_SEL = X, X, X, 1.
    let (f, level) = one_level("32_FLOAT", &[0.5f32.to_bits() as u128]);
    assert_eq!(
        to_rgb8(f, &level, 0, &View { dst_sel: 4 | 4 << 3 | 4 << 6 | 1 << 9, ..view }).unwrap(),
        [188, 188, 188]
    );
    assert_eq!(to_rgb8(f, &level, 0, &view).unwrap(), [188, 0, 0]);
    assert!(to_rgb8(format_named("BC7_UNORM").unwrap(), &level, 0, &view).is_err());
    assert!(to_rgb8(f, &level, 1, &view).is_err());
    assert_eq!(ppm(1, 1, &[1, 2, 3]), b"P6 1 1 255\n\x01\x02\x03");
}

/// An end-to-end picture path: a render target in PS5 memory, to texels, to RGB.
#[test]
fn render_target_to_picture() {
    let f = format_named("8_8_8_8_UNORM").unwrap();
    let s = Surface::new_2d(R_X_64KB, f, 200, 150, 1, 1);
    let mut levels = s.blank_levels().unwrap();
    for y in 0..150u32 {
        for x in 0..200u32 {
            let at = ((y * 200 + x) * 4) as usize;
            levels[0].data[at..at + 4].copy_from_slice(&[x as u8, y as u8, (x ^ y) as u8, 255]);
        }
    }
    let memory = tile(&s, &levels).unwrap();
    assert_eq!(memory.len(), 2 * 2 * 65536);
    // Pixel (129, 3) is in the second block of the first block row; inside the block it is
    // (1, 3), whose address bits by the 16-pipe R_X row for 4-byte elements are x0 at bit 2
    // and y0, y1 at bits 4 and 5.
    let at = 65536 + (1 << 2 | 3 << 4);
    assert_eq!(memory[at..at + 4], [129, 3, 129 ^ 3, 255]);
    let back = detile(&s, &memory).unwrap();
    let rgb = to_rgb8(f, &back[0], 0, &View::default()).unwrap();
    assert_eq!(rgb.len(), 200 * 150 * 3);
    assert_eq!(rgb[(3 * 200 + 129) * 3..][..3], [129, 3, 129 ^ 3]);
}

/// 5_9_9_9: three mantissas without a hidden bit under one exponent, value = m * 2^(e - 24).
#[test]
fn shared_exponent_values() {
    let f = format_named("5_9_9_9_FLOAT").unwrap();
    assert!(f.viewable() && f.is_hdr());
    // Exponent 16: mantissa 256 is 1.0, 128 is 0.5; and 511 at exponent 31 is the largest value.
    let element = (16u32 << 27 | 0 << 18 | 128 << 9 | 256).to_le_bytes();
    assert_eq!(f.decode(&element), Some([1.0, 0.5, 0.0, 1.0]));
    assert_eq!(f.decode(&(31u32 << 27 | 511).to_le_bytes()).unwrap()[0], 65408.0);
    let level = Level { width: 1, height: 1, cols: 1, rows: 1, slices: 1, bytes: 4, data: element.to_vec() };
    // Linear light: 1.0 is white, 0.5 is sRGB 188; compressed, 1.0 becomes 0.5.
    assert_eq!(to_rgb8(f, &level, 0, &View::default()).unwrap(), [255, 188, 0]);
    assert_eq!(to_rgb8(f, &level, 0, &View { compress: true, ..View::default() }).unwrap()[0], 188);
}
