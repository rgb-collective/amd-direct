//! `image-synth <dir> [--only=N,N..]`: writes complete manifest-format-2 captures
//! (docs/dispatch-capture.md) of two image programs running on a synthetic scene, so the image
//! path of the replayer can be proven before a real image capture exists.
//!
//! - 0afc6c834117edb6 copies an image: a bounds record from a buffer, image_load, image_store.
//! - 5d22dde2e0bee300 halves an image with 13 bilinear taps and luma-weighted averages, and
//!   stores either float RGB or a hand-packed 5_9_9_9 dword, chosen by bit 5 of a flag word.
//!   Its source and target are separate textures, or two levels of one.
//!
//! What a capture holds (tables, T#s, user data, the flag) is laid out here as the programs
//! read it; the emulator's side of each capture, the "after" bytes, comes from a CPU model that
//! executes the program's own instructions (LLVM's text of them, out/oracle2/<hash>.txt) one
//! thread group at a time, with its own T# reading, texel decoding and encoding, and a bilinear
//! filter with exact weights. The model shares nothing with the replay: not the instruction
//! decoder's lowering, not the descriptor code, not the comparison. It shares `tile` for the
//! memory layouts of the texture bytes it hands out, and the decoder for instruction lengths
//! (branch targets).
//!
//! Must be run where out/cs and out/oracle2 are.

use crate::font;
use amd_direct::tile::{self, Layout, Level, Surface};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const COPY: &str = "0afc6c834117edb6";
const DOWNSAMPLE: &str = "5d22dde2e0bee300";

/// The two programs' blocks of the image plan file, as tools/access_export_images.py writes them.
const PLANS: &str = "\
P 0afc6c834117edb6
T 0 U 2 0x0 0x50
V 0 T 0 0x0 r
X 1 T 0 0x10 r 2D lz
X 2 T 0 0x30 w 2D lz
E
P 5d22dde2e0bee300
T 0 U 0 0xb60 0xb68
T 1 T 0 0xb60 0x96c 0x970
T 2 U 2 0x0 0x60
X 0 T 2 0x0 r 2D lz
X 1 T 2 0x40 w 2D lz
X 2 T 2 0x20 w 2D lz
E
";

const UNORM8: u32 = 56;
const HALF4: u32 = 71;
const F10_11_11: u32 = 36;
const UINT32: u32 = 20;

// ---------------------------------------------------------------------------------------------
// Elements

fn element_bytes(format: u32) -> usize {
    match format {
        HALF4 => 8,
        _ => 4,
    }
}

fn half_to_f32(h: u16) -> f32 {
    let (sign, e, m) = (h >> 15, (h >> 10 & 31) as i32, (h & 0x3ff) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if sign != 0 { -v } else { v }
}

/// To the nearest half float, ties to even; or, `toward_zero`, to the next one toward zero.
fn f32_to_half(v: f32, toward_zero: bool) -> u16 {
    let b = v.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    let (field, m) = ((b >> 23 & 0xff) as i32, b & 0x7f_ffff);
    if field == 255 {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e = field - 127;
    // Below half of the smallest half float (2^-24), which includes every f32 denormal.
    if field == 0 || e < -25 {
        return sign;
    }
    if toward_zero && e < -24 {
        return sign;
    }
    if e > 15 {
        return if toward_zero { sign | 0x7bff } else { sign | 0x7c00 };
    }
    // The significand with its hidden bit keeps 11 bits for a normal half float and fewer for
    // a denormal one; the rest decides the rounding.
    let shift = if e >= -14 { 13 } else { 13 + (-14 - e) as u32 };
    let significand = 0x80_0000 | m;
    let (q, r, half) = (significand >> shift, significand & ((1 << shift) - 1), 1u32 << (shift - 1));
    let q = q + (!toward_zero && (r > half || (r == half && q & 1 == 1))) as u32;
    // A normal q has the hidden bit at bit 10, so adding it to the exponent field less one
    // gives the field, and a significand that rounded up to 2 carries into it.
    let out = if e >= -14 { ((e + 14) as u32) << 10 } else { 0 } + q;
    sign | out.min(0x7c00) as u16
}

/// An unsigned float with a 5-bit exponent over `mant` mantissa bits.
fn small_to_f32(v: u32, mant: u32) -> f32 {
    let (e, m) = ((v >> mant) as i32, (v & ((1 << mant) - 1)) as f32 / (1u32 << mant) as f32);
    match e {
        0 => m * 2f32.powi(-14),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m) * 2f32.powi(e - 15),
    }
}

fn f32_to_small(v: f32, mant: u32) -> u32 {
    if !(v > 0.0) {
        return 0;
    }
    let e = v.log2().floor() as i32;
    if e > 15 {
        return 31 << mant;
    }
    if e < -14 {
        return (v / 2f32.powi(-14) * (1u32 << mant) as f32).round() as u32;
    }
    let m = ((v / 2f32.powi(e) - 1.0) * (1u32 << mant) as f32).round() as u32;
    (((e + 15) as u32) << mant) + m
}

/// What image_load gives for one element, before DST_SEL: four dwords, floats as their bits.
fn decode(format: u32, e: &[u8]) -> Result<[u32; 4], String> {
    let one = 1f32.to_bits();
    Ok(match format {
        UNORM8 => std::array::from_fn(|i| (e[i] as f32 / 255.0).to_bits()),
        HALF4 => std::array::from_fn(|i| half_to_f32(u16::from_le_bytes([e[2 * i], e[2 * i + 1]])).to_bits()),
        F10_11_11 => {
            let v = u32::from_le_bytes(e.try_into().unwrap());
            [small_to_f32(v & 0x7ff, 6).to_bits(), small_to_f32(v >> 11 & 0x7ff, 6).to_bits(), small_to_f32(v >> 22, 5).to_bits(), one]
        }
        UINT32 => [u32::from_le_bytes(e.try_into().unwrap()), 0, 0, 1],
        _ => return Err(format!("the model does not read format {format}")),
    })
}

/// What image_store leaves of four dwords. `half_toward_zero`: a half-float component takes
/// the next value toward zero instead of the nearest.
fn encode(format: u32, v: [u32; 4], e: &mut [u8], half_toward_zero: bool) -> Result<(), String> {
    match format {
        UNORM8 => {
            for i in 0..4 {
                let f = f32::from_bits(v[i]);
                e[i] = if f.is_nan() { 0 } else { (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 };
            }
        }
        HALF4 => {
            for i in 0..4 {
                e[2 * i..2 * i + 2].copy_from_slice(&f32_to_half(f32::from_bits(v[i]), half_toward_zero).to_le_bytes());
            }
        }
        F10_11_11 => {
            let f = |i: usize| f32::from_bits(v[i]);
            let w = f32_to_small(f(0), 6) | f32_to_small(f(1), 6) << 11 | f32_to_small(f(2), 5) << 22;
            e.copy_from_slice(&w.to_le_bytes());
        }
        UINT32 => e.copy_from_slice(&v[0].to_le_bytes()),
        _ => return Err(format!("the model does not store format {format}")),
    }
    Ok(())
}

/// DST_SEL as the game sets it per channel count.
fn dst_sel(format: u32) -> u32 {
    match format {
        UNORM8 | HALF4 => 0xfac,
        F10_11_11 => 0x3ac,
        _ => 0x204,
    }
}

fn swizzle(sel: u32, c: [u32; 4], one: u32) -> [u32; 4] {
    std::array::from_fn(|i| match sel >> (3 * i) & 7 {
        0 => 0,
        1 => one,
        s => c[(s as usize).saturating_sub(4).min(3)],
    })
}

// ---------------------------------------------------------------------------------------------
// The model's guest memory and textures

#[derive(Default)]
struct Memory {
    pages: BTreeMap<u64, Vec<u8>>,
}

impl Memory {
    fn write(&mut self, addr: u64, data: &[u8]) {
        for (i, b) in data.iter().enumerate() {
            let a = addr + i as u64;
            self.pages.entry(a & !0xfff).or_insert_with(|| vec![0; 4096])[(a & 0xfff) as usize] = *b;
        }
    }
    fn write_dwords(&mut self, addr: u64, d: &[u32]) {
        self.write(addr, &d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    }
    fn dword(&self, addr: u64) -> Result<u32, String> {
        let mut b = [0u8; 4];
        for (i, o) in b.iter_mut().enumerate() {
            let a = addr + i as u64;
            *o = self.pages.get(&(a & !0xfff)).ok_or(format!("the model reads unmapped memory at {a:#x}"))?[(a & 0xfff) as usize];
        }
        Ok(u32::from_le_bytes(b))
    }
}

/// One level of a 2D texture as the model holds it: rows of elements with no padding.
#[derive(Clone)]
struct Tex {
    /// The base address field of its T#.
    base: u64,
    /// The level of the texture this is: BASE_LEVEL of the one-level view the T# is.
    level: u32,
    format: u32,
    width: u32,
    height: u32,
    elements: Vec<u8>,
}

impl Tex {
    fn element(&self, x: u32, y: u32) -> &[u8] {
        let n = element_bytes(self.format);
        &self.elements[(y * self.width + x) as usize * n..][..n]
    }
    /// What a shader reads at a texel: decoded and passed through DST_SEL.
    fn texel(&self, x: u32, y: u32) -> Result<[u32; 4], String> {
        let one = if self.format == UINT32 { 1 } else { 1f32.to_bits() };
        Ok(swizzle(dst_sel(self.format), decode(self.format, self.element(x, y))?, one))
    }
}

/// The game's T# for one level of a 2D texture of `levels` levels and the given level 0 size.
fn tsharp(base: u64, format: u32, mode: u32, width: u32, height: u32, levels: u32, level: u32, meta: Option<u64>) -> [u32; 8] {
    let (w, h) = (width - 1, height - 1);
    let word3 = dst_sel(format) | level << 12 | level << 16 | mode << 20 | 9 << 28;
    let mut t = [(base >> 8) as u32, (base >> 40) as u32 & 0xff | format << 20 | (w & 3) << 30, w >> 2 | h << 14, word3, 0, (levels - 1) << 4 | 7 << 20, 0, 0];
    if let Some(m) = meta {
        // COMPRESSION_EN with the metadata surface's address.
        t[6] = 1 << 21 | ((m >> 8) as u32 & 0xff) << 24;
        t[7] = (m >> 16) as u32;
    }
    t
}

// ---------------------------------------------------------------------------------------------
// The CPU model: the program's instructions, one wave (one 8x8 thread group) at a time

#[derive(Clone, Debug)]
enum Arg {
    /// Vector registers: one, or the consecutive ones of a range, or the ones of a list.
    V(Vec<usize>, bool),
    S(usize),
    Imm(u32),
    Null,
}

#[derive(Clone, Debug)]
struct Line {
    op: String,
    args: Vec<Arg>,
    dmask: u32,
    div2: bool,
    /// Branches: the line to continue at.
    target: usize,
}

const VCC: usize = 106;
const EXEC: usize = 126;

fn parse_arg(t: &str) -> Result<Arg, String> {
    let t = t.trim();
    let n = |s: &str| s.parse::<usize>().map_err(|_| format!("operand {t}"));
    if let Some(list) = t.strip_prefix('[') {
        let regs: Result<Vec<usize>, String> = list.trim_end_matches(']').split(',').map(|r| n(r.trim().trim_start_matches('v'))).collect();
        return Ok(Arg::V(regs?, false));
    }
    let (neg, body) = match t.strip_prefix("-v") {
        Some(_) => (true, &t[1..]),
        None => (false, t),
    };
    if let Some(r) = body.strip_prefix("v[") {
        let (a, b) = r.trim_end_matches(']').split_once(':').ok_or(format!("operand {t}"))?;
        return Ok(Arg::V((n(a)?..=n(b)?).collect(), neg));
    }
    if let Some(r) = body.strip_prefix("s[") {
        return Ok(Arg::S(n(r.split(':').next().unwrap())?));
    }
    Ok(match body {
        "vcc" | "vcc_lo" => Arg::S(VCC),
        "vcc_hi" => Arg::S(VCC + 1),
        "exec" | "exec_lo" => Arg::S(EXEC),
        "exec_hi" => Arg::S(EXEC + 1),
        "null" => Arg::Null,
        _ if body.starts_with('v') && body[1..].bytes().all(|b| b.is_ascii_digit()) => Arg::V(vec![n(&body[1..])?], neg),
        _ if body.starts_with('s') && body[1..].bytes().all(|b| b.is_ascii_digit()) => Arg::S(n(&body[1..])?),
        _ if body.starts_with("0x") => Arg::Imm(u64::from_str_radix(&body[2..], 16).map_err(|_| format!("operand {t}"))? as u32),
        _ if body.contains('.') => Arg::Imm(body.parse::<f32>().map_err(|_| format!("operand {t}"))?.to_bits()),
        _ => Arg::Imm(body.parse::<i64>().map_err(|_| format!("operand {t}"))? as u32),
    })
}

/// LLVM's text of a program, with the instruction lengths of its code for the branch targets.
fn parse_program(hash: &str) -> Result<Vec<Line>, String> {
    let text = std::fs::read_to_string(format!("out/oracle2/{hash}.txt")).map_err(|e| format!("out/oracle2/{hash}.txt: {e}"))?;
    let code: Vec<u32> = std::fs::read(format!("out/cs/{hash}.bin")).map_err(|e| format!("out/cs/{hash}.bin: {e}"))?.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let offsets: Vec<usize> = amd_direct::isa::check::program_insts(&code).0.iter().map(|(o, _)| *o).collect();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != offsets.len() {
        return Err(format!("{hash}: {} lines of text for {} instructions", lines.len(), offsets.len()));
    }
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let line = line.trim();
        let (op, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        // Operands are separated by commas outside brackets; attributes follow the last one.
        let (mut parts, mut depth, mut cur) = (Vec::new(), 0, String::new());
        for ch in rest.chars() {
            match ch {
                '[' => depth += 1,
                ']' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(std::mem::take(&mut cur));
                    continue;
                }
                _ => {}
            }
            cur.push(ch);
        }
        if !cur.trim().is_empty() {
            parts.push(cur);
        }
        let (mut dmask, mut div2) = (0, false);
        if let Some(last) = parts.last_mut() {
            let l = last.trim().to_string();
            // A bracketed list may hold spaces; attributes are `name:value` words after it.
            let cut = l.char_indices().find(|&(k, c)| c == ' ' && l[..k].matches('[').count() == l[..k].matches(']').count()).map(|(k, _)| k);
            if let Some(k) = cut {
                for attr in l[k..].split_whitespace() {
                    match attr.split_once(':') {
                        Some(("dmask", v)) => dmask = u32::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|_| format!("dmask {v}"))?,
                        Some(("div", "2")) => div2 = true,
                        Some(("div", v)) | Some(("mul", v)) => return Err(format!("the model has no output modifier {v}")),
                        Some(("dst_sel" | "src0_sel" | "src1_sel", "DWORD")) | Some(("dst_unused", _)) | Some(("dim", "SQ_RSRC_IMG_2D")) => {}
                        _ => return Err(format!("the model does not know the attribute {attr} in: {line}")),
                    }
                }
                *last = l[..k].to_string();
            }
        }
        let args: Vec<Arg> = if op.starts_with("s_waitcnt") || op == "s_inst_prefetch" { Vec::new() } else { parts.iter().map(|p| parse_arg(p)).collect::<Result<_, _>>()? };
        let mut target = 0;
        if matches!(op, "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execz" | "s_cbranch_vccz") {
            let Some(Arg::Imm(d)) = args.first() else { return Err(format!("branch without a distance: {line}")) };
            let to = (offsets[i] as i64 + 1 + *d as i16 as i64) as usize;
            target = offsets.iter().position(|&o| o == to).ok_or(format!("branch to dword {to}, which starts no instruction"))?;
        }
        out.push(Line { op: op.to_string(), args, dmask, div2, target });
    }
    Ok(out)
}

struct Wave {
    v: Vec<[u32; 64]>,
    s: [u32; 128],
    scc: bool,
}

impl Wave {
    fn mask(&self, at: usize) -> u64 {
        self.s[at] as u64 | (self.s[at + 1] as u64) << 32
    }
    fn set_mask(&mut self, at: usize, m: u64) {
        (self.s[at], self.s[at + 1]) = (m as u32, (m >> 32) as u32);
    }
    fn get(&self, a: &Arg, lane: usize) -> Result<u32, String> {
        Ok(match a {
            Arg::V(r, neg) => self.v[r[0]][lane] ^ (*neg as u32) << 31,
            Arg::S(n) => self.s[*n],
            Arg::Imm(x) => *x,
            Arg::Null => 0,
        })
    }
}

/// How the GPU the model stands for filters and stores.
#[derive(Clone, Copy, Default)]
struct Host {
    /// Round each filter weight to 1/256, as the iGPU does, instead of using it exactly.
    weight_steps: bool,
    /// A store to a half-float format rounds toward zero instead of to the nearest.
    half_toward_zero: bool,
}

/// Bilinear (or point) sample of level 0 at normalized (u, v), clamped to the last texel.
fn sample(t: &Tex, u: f32, v: f32, linear: bool, how: &Host) -> Result<[u32; 4], String> {
    let axis = |c: f32, n: u32| -> (i64, f64) {
        let p = c as f64 * n as f64 - 0.5;
        if !linear {
            return ((p + 0.5).floor() as i64, 0.0);
        }
        let b = p.floor();
        let mut f = p - b;
        if how.weight_steps {
            f = (f * 256.0).round() / 256.0;
        }
        (b as i64, f)
    };
    let ((x0, fx), (y0, fy)) = (axis(u, t.width), axis(v, t.height));
    let mut acc = [0f64; 4];
    for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
        for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
            if wx * wy == 0.0 {
                continue;
            }
            let c = t.texel((x0 + dx).clamp(0, t.width as i64 - 1) as u32, (y0 + dy).clamp(0, t.height as i64 - 1) as u32)?;
            for i in 0..4 {
                acc[i] += wx * wy * f32::from_bits(c[i]) as f64;
            }
        }
    }
    Ok(acc.map(|a| (a as f32).to_bits()))
}

struct Model<'a> {
    program: &'a [Line],
    memory: &'a Memory,
    textures: &'a mut Vec<Tex>,
    host: Host,
}

impl Model<'_> {
    fn texture(&self, w: &Wave, at: usize) -> Option<usize> {
        let base = (((w.s[at + 1] & 0xff) as u64) << 32 | w.s[at] as u64) << 8;
        // The level a site without a level operand reaches: BASE_LEVEL.
        let level = w.s[at + 3] >> 12 & 0xf;
        self.textures.iter().position(|t| t.base == base && t.level == level && base != 0)
    }

    fn run(&mut self, w: &mut Wave) -> Result<(), String> {
        let f = f32::from_bits;
        let program = self.program;
        let mut pc = 0;
        let mut steps = 0;
        while pc < program.len() {
            steps += 1;
            if steps > 100_000 {
                return Err("the model's program does not end".into());
            }
            let line = &program[pc];
            let a = &line.args;
            pc += 1;
            let exec = w.mask(EXEC);
            // Per-lane operations on vector registers: result from the lane's operand values.
            let lanes = |w: &mut Wave, op: &dyn Fn([u32; 4]) -> u32| -> Result<(), String> {
                let Arg::V(dst, _) = &a[0] else { return Err(format!("{}: destination", line.op)) };
                for lane in (0..64).filter(|l| exec >> l & 1 != 0) {
                    let mut x = [0u32; 4];
                    for (k, arg) in a.iter().skip(1).take(4).enumerate() {
                        x[k] = w.get(arg, lane)?;
                    }
                    w.v[dst[0]][lane] = op(x);
                }
                Ok(())
            };
            let sdst = |a: &Arg| match a {
                Arg::S(n) => Ok(*n),
                _ => Err(format!("{}: scalar destination", line.op)),
            };
            let half = if line.div2 { 0.5 } else { 1.0 };
            match line.op.as_str() {
                "s_inst_prefetch" | "s_waitcnt" | "s_nop" => {}
                "s_endpgm" => return Ok(()),
                "s_branch" => pc = line.target,
                "s_cbranch_scc0" => {
                    if !w.scc {
                        pc = line.target;
                    }
                }
                "s_cbranch_scc1" => {
                    if w.scc {
                        pc = line.target;
                    }
                }
                "s_cbranch_execz" => {
                    if exec == 0 {
                        pc = line.target;
                    }
                }
                "s_lshl_b32" => {
                    let r = w.get(&a[1], 0)? << (w.get(&a[2], 0)? & 31);
                    w.s[sdst(&a[0])?] = r;
                    w.scc = r != 0;
                }
                "s_and_b32" => {
                    let r = w.get(&a[1], 0)? & w.get(&a[2], 0)?;
                    w.s[sdst(&a[0])?] = r;
                    w.scc = r != 0;
                }
                "s_cmp_gt_u32" => w.scc = w.get(&a[0], 0)? > w.get(&a[1], 0)?,
                "s_cmp_lg_u32" => w.scc = w.get(&a[0], 0)? != w.get(&a[1], 0)?,
                "s_cselect_b64" => {
                    let pick = |w: &Wave, x: &Arg| match x {
                        Arg::S(n) => Ok(w.mask(*n)),
                        Arg::Imm(i) => Ok(*i as u64),
                        _ => Err("s_cselect_b64 operand".to_string()),
                    };
                    let m = if w.scc { pick(w, &a[1])? } else { pick(w, &a[2])? };
                    w.set_mask(sdst(&a[0])?, m);
                }
                // A 32-bit literal is zero-extended into the pair.
                "s_mov_b64" => {
                    let x = w.get(&a[1], 0)?;
                    w.set_mask(sdst(&a[0])?, x as u64);
                }
                "s_movk_i32" => w.s[sdst(&a[0])?] = w.get(&a[1], 0)? as i16 as i32 as u32,
                "s_bfm_b32" => w.s[sdst(&a[0])?] = ((1u32 << (w.get(&a[1], 0)? & 31)) - 1) << (w.get(&a[2], 0)? & 31),
                "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" | "s_load_dwordx8" | "s_load_dwordx16" => {
                    let count: usize = line.op.strip_prefix("s_load_dwordx").map_or(1, |n| n.parse().unwrap());
                    let Arg::S(base) = a[1] else { return Err("s_load base".into()) };
                    let at = w.mask(base) + w.get(&a[2], 0)? as u64;
                    let d = sdst(&a[0])?;
                    for k in 0..count {
                        w.s[d + k] = self.memory.dword(at + 4 * k as u64)?;
                    }
                }
                "s_buffer_load_dword" | "s_buffer_load_dwordx2" => {
                    let count = if line.op.ends_with("x2") { 2 } else { 1 };
                    let Arg::S(vs) = a[1] else { return Err("s_buffer_load descriptor".into()) };
                    // The V#'s base address: word 0 and the low 16 bits of word 1.
                    let at = (w.s[vs] as u64 | ((w.s[vs + 1] & 0xffff) as u64) << 32) + w.get(&a[2], 0)? as u64;
                    let d = sdst(&a[0])?;
                    for k in 0..count {
                        w.s[d + k] = self.memory.dword(at + 4 * k as u64)?;
                    }
                }
                "v_mov_b32_e32" => lanes(w, &|x| x[0])?,
                "v_cvt_f32_u32_e32" => lanes(w, &|x| (x[0] as f32).to_bits())?,
                "v_rcp_f32_e32" => lanes(w, &|x| (1.0 / f(x[0])).to_bits())?,
                "v_add_f32_e32" => lanes(w, &|x| (f(x[0]) + f(x[1])).to_bits())?,
                "v_mul_f32_e32" | "v_mul_f32_sdwa" => lanes(w, &|x| (f(x[0]) * f(x[1]) * half).to_bits())?,
                "v_max_f32_e32" => lanes(w, &|x| f(x[0]).max(f(x[1])).to_bits())?,
                // Multiply, round, add, round: the PS5's multiply-adds of this family are not fused.
                "v_mad_f32" | "v_madmk_f32" => lanes(w, &|x| (f(x[0]) * f(x[1]) + f(x[2])).to_bits())?,
                "v_mac_f32_e32" => {
                    let Arg::V(dst, _) = &a[0] else { return Err("v_mac_f32 destination".into()) };
                    for lane in (0..64).filter(|l| exec >> l & 1 != 0) {
                        w.v[dst[0]][lane] = (f(w.get(&a[1], lane)?) * f(w.get(&a[2], lane)?) + f(w.v[dst[0]][lane])).to_bits();
                    }
                }
                "v_med3_f32" => lanes(w, &|x| {
                    let (p, q, r) = (f(x[0]), f(x[1]), f(x[2]));
                    (p.max(q).min(p.min(q).max(r))).to_bits()
                })?,
                "v_max3_f32" => lanes(w, &|x| f(x[0]).max(f(x[1])).max(f(x[2])).to_bits())?,
                "v_add_nc_u32_e32" => lanes(w, &|x| x[0].wrapping_add(x[1]))?,
                "v_and_b32_e32" => lanes(w, &|x| x[0] & x[1])?,
                "v_lshl_add_u32" => lanes(w, &|x| (x[0] << (x[1] & 31)).wrapping_add(x[2]))?,
                "v_lshl_or_b32" => lanes(w, &|x| x[0] << (x[1] & 31) | x[2])?,
                "v_and_or_b32" => lanes(w, &|x| x[0] & x[1] | x[2])?,
                "v_cndmask_b32_e32" => {
                    let Arg::S(m) = a[3] else { return Err("v_cndmask mask".into()) };
                    let (mask, Arg::V(dst, _)) = (w.mask(m), &a[0]) else { return Err("v_cndmask destination".into()) };
                    for lane in (0..64).filter(|l| exec >> l & 1 != 0) {
                        w.v[dst[0]][lane] = if mask >> lane & 1 != 0 { w.get(&a[2], lane)? } else { w.get(&a[1], lane)? };
                    }
                }
                // A v_cmpx of this generation writes only EXEC.
                "v_cmpx_gt_u32_e32" => {
                    let mut m = 0u64;
                    for lane in (0..64).filter(|l| exec >> l & 1 != 0) {
                        m |= ((w.get(&a[0], lane)? > w.get(&a[1], lane)?) as u64) << lane;
                    }
                    w.set_mask(EXEC, m);
                }
                "image_load" | "image_sample_lz" | "image_store" => {
                    let (Arg::V(data, _), Arg::V(coord, _), Arg::S(ts)) = (&a[0], &a[1], &a[2]) else { return Err(format!("{} operands", line.op)) };
                    let (data, cx, cy) = (data[0], coord[0], *coord.get(1).ok_or("image coordinates")?);
                    if w.s[*ts + 3] >> 28 != 9 && w.s[*ts + 3] != 0 {
                        return Err("the model has 2D textures only".into());
                    }
                    let Some(index) = self.texture(w, *ts) else {
                        // A null T#: loads give zero, stores go nowhere.
                        if w.s[*ts] != 0 || w.s[*ts + 1] & 0xff != 0 {
                            return Err(format!("{} of a texture the model does not have", line.op));
                        }
                        continue;
                    };
                    let comps: Vec<usize> = (0..4).filter(|c| line.dmask >> c & 1 != 0).collect();
                    for lane in (0..64).filter(|l| exec >> l & 1 != 0) {
                        match line.op.as_str() {
                            "image_store" => {
                                let (x, y) = (w.v[cx][lane], w.v[cy][lane]);
                                let t = &mut self.textures[index];
                                if x >= t.width || y >= t.height {
                                    continue;
                                }
                                let mut value = [0u32; 4];
                                for (k, c) in comps.iter().enumerate() {
                                    value[*c] = w.v[data + k][lane];
                                }
                                let n = element_bytes(t.format);
                                let (format, at) = (t.format, (y * t.width + x) as usize * n);
                                encode(format, value, &mut t.elements[at..at + n], self.host.half_toward_zero)?;
                            }
                            op => {
                                let t = &self.textures[index];
                                let c = if op == "image_load" {
                                    let (x, y) = (w.v[cx][lane], w.v[cy][lane]);
                                    if x < t.width && y < t.height { t.texel(x, y)? } else { [0; 4] }
                                } else {
                                    let Arg::S(ss) = a[3] else { return Err("image_sample sampler".into()) };
                                    // CLAMP_X and CLAMP_Y 2 (to the last texel); XY filters 0 point, 1 bilinear.
                                    let (s0, s2) = (w.s[ss], w.s[ss + 2]);
                                    if s0 & 0x3f != 0x12 || s2 >> 20 & 0xa != 0 {
                                        return Err(format!("the model has no sampler {s0:#x} .. {s2:#x}"));
                                    }
                                    sample(t, f(w.v[cx][lane]), f(w.v[cy][lane]), s2 >> 20 & 5 != 0, &self.host)?
                                };
                                for (k, comp) in comps.iter().enumerate() {
                                    w.v[data + k][lane] = c[*comp];
                                }
                            }
                        }
                    }
                }
                other => return Err(format!("the model has no {other}")),
            }
        }
        Err("the model's program ran off its end".into())
    }
}

/// Runs a dispatch of 8x8 thread groups on the model.
fn run_model(hash: &str, memory: &Memory, textures: &mut Vec<Tex>, user_data: &[u32], groups: [u32; 2], host: Host) -> Result<(), String> {
    let program = parse_program(hash)?;
    let registers = program
        .iter()
        .flat_map(|l| &l.args)
        .filter_map(|a| match a {
            Arg::V(r, _) => r.iter().max().copied(),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 4;
    let mut model = Model { program: &program, memory, textures, host };
    for gy in 0..groups[1] {
        for gx in 0..groups[0] {
            let mut w = Wave { v: vec![[0; 64]; registers + 1], s: [0; 128], scc: false };
            w.s[..user_data.len()].copy_from_slice(user_data);
            // The thread group id follows the user data; v0 and v1 hold the thread's place in it.
            (w.s[user_data.len()], w.s[user_data.len() + 1]) = (gx, gy);
            for lane in 0..64 {
                (w.v[0][lane], w.v[1][lane]) = (lane as u32 % 8, lane as u32 / 8);
            }
            w.set_mask(EXEC, u64::MAX);
            model.run(&mut w)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The scene

/// A picture with things a wrong texel would show in: gradients, a bright disc, a checkered
/// floor, single-texel detail, colour bars and text. Linear light; the disc is far above 1.
fn scene(width: usize, height: usize, label: &str) -> Vec<[f32; 3]> {
    let (w, h) = (width as f32, height as f32);
    let horizon = height * 58 / 100;
    let mut px = vec![[0f32; 3]; width * height];
    let (sx, sy, sr) = (w * 0.80, h * 0.21, h * 0.075);
    for y in 0..height {
        for x in 0..width {
            let (fx, fy) = (x as f32, y as f32);
            let mut c = if y < horizon {
                let t = fy / horizon as f32;
                [0.08 + 0.80 * t * t, 0.22 + 0.50 * t, 0.75 - 0.30 * t]
            } else {
                // A floor of squares receding to the horizon.
                let d = (y - horizon) as f32 + 3.0;
                let z = 300.0 / d;
                let side = (fx / w - 0.5) * z * 5.0;
                let on = ((side.floor() as i32 + (z * 2.0).floor() as i32) & 1) as f32;
                let near = (d / (height - horizon) as f32).min(1.0).sqrt();
                let a = 0.06 + 0.55 * on * near;
                [a, a * 0.92, a * 0.78]
            };
            let d = ((fx - sx).powi(2) + (fy - sy).powi(2)).sqrt();
            if d < sr {
                c = [40.0, 34.0, 18.0];
            } else {
                let glow = 5.0 * (-(d - sr) / (sr * 0.9)).exp();
                c = [c[0] + glow, c[1] + glow * 0.8, c[2] + glow * 0.45];
            }
            px[y * width + x] = c;
        }
    }
    let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize, f: &dyn Fn(usize, usize) -> Option<[f32; 3]>| {
        for y in y0..y1.min(height) {
            for x in x0..x1.min(width) {
                if let Some(c) = f(x - x0, y - y0) {
                    px[y * width + x] = c;
                }
            }
        }
    };
    let s = height / 90;
    // Eight colour bars and a grey ramp under them.
    let bars = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]];
    let (bw, bx, by) = (6 * s, 4 * s, 62 * s);
    fill(bx, by, bx + 8 * bw, by + 12 * s, &|x, _| Some(bars[x / bw]));
    fill(bx, by + 12 * s, bx + 8 * bw, by + 16 * s, &|x, _| Some([x as f32 / (8 * bw) as f32; 3]));
    // A disc, a square and a triangle.
    fill(60 * s, 60 * s, 80 * s, 80 * s, &|x, y| {
        let (dx, dy) = (x as f32 - 10.0 * s as f32, y as f32 - 10.0 * s as f32);
        (dx * dx + dy * dy < (10 * s * 10 * s) as f32).then_some([0.9, 0.08, 0.05])
    });
    fill(84 * s, 62 * s, 100 * s, 78 * s, &|_, _| Some([0.05, 0.6, 0.12]));
    fill(104 * s, 60 * s, 124 * s, 80 * s, &|x, y| (x.abs_diff(10 * s) * 2 <= y).then_some([0.1, 0.2, 0.95]));
    // Single-texel detail: a checker, vertical and horizontal lines, and a two-texel checker.
    let (dx, dy, n) = (130 * s, 62 * s, 8 * s);
    fill(dx, dy, dx + n, dy + n, &|x, y| Some([((x + y) & 1) as f32; 3]));
    fill(dx + n, dy, dx + 2 * n, dy + n, &|x, _| Some([(x & 1) as f32, 0.2, 1.0 - (x & 1) as f32]));
    fill(dx, dy + n, dx + n, dy + 2 * n, &|_, y| Some([1.0 - (y & 1) as f32, (y & 1) as f32, 0.2]));
    fill(dx + n, dy + n, dx + 2 * n, dy + 2 * n, &|x, y| Some([((x / 2 + y / 2) & 1) as f32; 3]));
    // Text.
    let mut mask = vec![0u32; width * height];
    font::draw(&mut mask, width, 4 * s, 4 * s, (s * 3 / 4).max(1), 1, "AMD-DIRECT IMAGE REPLAY");
    font::draw(&mut mask, width, 4 * s, 12 * s, (s * 3 / 8).max(1), 2, label);
    for (p, m) in px.iter_mut().zip(&mask) {
        match m {
            1 => *p = [1.0, 0.95, 0.85],
            2 => *p = [0.02, 0.02, 0.04],
            _ => {}
        }
    }
    px
}

fn scene_elements(format: u32, scene: &[[f32; 3]]) -> Result<Vec<u8>, String> {
    let n = element_bytes(format);
    let mut out = vec![0u8; scene.len() * n];
    for (c, e) in scene.iter().zip(out.chunks_exact_mut(n)) {
        encode(format, [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), 1f32.to_bits()], e, false)?;
    }
    Ok(out)
}

/// What a target holds before the dispatch: a dim two-tone grid, so texels the program leaves
/// alone are told from texels it writes.
fn backdrop(format: u32, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let n = element_bytes(format);
    let mut out = vec![0u8; (width * height) as usize * n];
    for (i, e) in out.chunks_exact_mut(n).enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        let on = (x / 16 + y / 16) & 1;
        match format {
            // A valid shared-exponent element: mantissas 64 or 160 at exponent 15.
            UINT32 => e.copy_from_slice(&(15u32 << 27 | [64u32, 160][on as usize] * 0x40201).to_le_bytes()),
            _ => {
                let v = [0.125f32, 0.3125][on as usize];
                encode(format, [v.to_bits(), (v * 0.5).to_bits(), v.to_bits(), 1f32.to_bits()], e, false)?;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Captures

/// How a texture's bytes reach the capture.
#[derive(Clone, Copy, PartialEq)]
enum Delivery {
    /// As the PS5 addresses them in the T#'s tile mode.
    Guest,
    /// As tile mode 0, whatever the T# says.
    Linear,
}

#[derive(Clone, Copy)]
struct Kind {
    mode: u32,
    delivery: Delivery,
    /// COMPRESSION_EN set in the T#; the bytes are delivered expanded.
    compressed: bool,
}

const LINEAR: Kind = Kind { mode: tile::LINEAR, delivery: Delivery::Guest, compressed: false };
const S_256B: Kind = Kind { mode: tile::S_256B, delivery: Delivery::Guest, compressed: false };
const S_4KB: Kind = Kind { mode: tile::S_4KB, delivery: Delivery::Guest, compressed: false };
const S_64KB: Kind = Kind { mode: tile::S_64KB, delivery: Delivery::Guest, compressed: false };
const R_X: Kind = Kind { mode: tile::R_X_64KB, delivery: Delivery::Guest, compressed: false };
const R_X_COMPRESSED: Kind = Kind { mode: tile::R_X_64KB, delivery: Delivery::Guest, compressed: true };
const R_X_AS_LINEAR: Kind = Kind { mode: tile::R_X_64KB, delivery: Delivery::Linear, compressed: false };

impl Kind {
    fn name(&self) -> String {
        format!("{}{}{}", tile::mode_name(self.mode), if self.delivery == Delivery::Linear { " delivered linear" } else { "" }, if self.compressed { " compressed" } else { "" })
    }
    /// A base aligned to what the mode needs and to nothing more.
    fn base(&self, region: u64) -> u64 {
        region
            + match self.mode {
                tile::LINEAR => 0x100,
                tile::S_256B => 0x300,
                tile::S_4KB => 0x1000,
                _ => 0x10000,
            }
    }
}

struct Image {
    id: u32,
    access: &'static str,
    kind: Kind,
    /// The level the T# shows.
    tex: Tex,
    /// The same level after the emulator's run.
    after: Option<Vec<u8>>,
    tsharp: [u32; 8],
    /// The texture the level belongs to: its level 0 size and its number of levels.
    size: (u32, u32),
    levels: u32,
}

fn format_name(format: u32) -> &'static str {
    tile::format(format).map_or("?", |f| f.name)
}

impl Image {
    fn new(id: u32, access: &'static str, kind: Kind, region: u64, format: u32, width: u32, height: u32, elements: Vec<u8>) -> Image {
        Image::view(id, access, kind, region, format, (width, height), 1, 0, elements)
    }

    /// A T# that shows one level of a texture of several.
    fn view(id: u32, access: &'static str, kind: Kind, region: u64, format: u32, size: (u32, u32), levels: u32, level: u32, elements: Vec<u8>) -> Image {
        let base = kind.base(region);
        let meta = kind.compressed.then_some(0xfb_c000_0000);
        let (width, height) = level_size(size, level);
        Image { id, access, kind, tsharp: tsharp(base, format, kind.mode, size.0, size.1, levels, level, meta), tex: Tex { base, level, format, width, height, elements }, after: None, size, levels }
    }

    /// The whole texture in the layout its bytes are delivered in.
    fn surface(&self) -> Surface {
        let mode = if self.kind.delivery == Delivery::Linear { tile::LINEAR } else { self.kind.mode };
        Surface::new_2d(mode, tile::format(self.tex.format).unwrap(), self.size.0, self.size.1, 1, self.levels)
    }
}

fn level_size(size: (u32, u32), level: u32) -> (u32, u32) {
    ((size.0 >> level).max(1), (size.1 >> level).max(1))
}

struct Capture {
    hash: &'static str,
    title: String,
    user_data: Vec<u32>,
    groups: [u32; 2],
    memory: Memory,
    /// Table id, address, and the window the program reads.
    tables: Vec<(u32, u64, u64, u64)>,
    /// Buffer id, V#, bytes.
    buffers: Vec<(u32, [u32; 4], Vec<u8>)>,
    images: Vec<Image>,
    /// Images whose T# is null: id and access.
    nulls: Vec<(u32, &'static str)>,
    /// The levels of a texture that no T# shows: base address, level, elements.
    hidden: Vec<(u64, u32, Vec<u8>)>,
    host: Host,
}

impl Capture {
    /// Runs the model: the written images get their `after`.
    fn emulate(&mut self) -> Result<(), String> {
        let mut textures: Vec<Tex> = self.images.iter().map(|i| i.tex.clone()).collect();
        run_model(self.hash, &self.memory, &mut textures, &self.user_data, self.groups, self.host)?;
        for (i, t) in self.images.iter_mut().zip(textures) {
            if i.access.contains('w') {
                i.after = Some(t.elements);
            } else if t.elements != i.tex.elements {
                return Err(format!("the model wrote image {}, which the plan says is only read", i.id));
            }
        }
        Ok(())
    }

    /// The bytes of a texture's range: every level in the delivered layout, each as the image
    /// that shows it holds it (after the emulator's run, if asked and it was written).
    fn texture_bytes(&self, of: &Image, after: bool) -> Result<Vec<u8>, String> {
        let mut levels = Vec::new();
        for l in 0..of.levels {
            let (w, h) = level_size(of.size, l);
            let shown = self.images.iter().find(|i| i.tex.base == of.tex.base && i.tex.level == l);
            let data = match shown {
                Some(i) => i.after.as_ref().filter(|_| after).unwrap_or(&i.tex.elements).clone(),
                None => self.hidden.iter().find(|(b, hl, _)| *b == of.tex.base && *hl == l).ok_or(format!("level {l} of the texture at {:#x} has no contents", of.tex.base))?.2.clone(),
            };
            levels.push(Level { width: w, height: h, cols: w, rows: h, slices: 1, bytes: element_bytes(of.tex.format) as u32, data });
        }
        tile::tile(&of.surface(), &levels)
    }

    fn write(&self, dir: &str, seq: u32) -> Result<String, String> {
        let stem = format!("{seq:06}_{}", self.hash);
        let mut blob: Vec<u8> = Vec::new();
        let mut m = String::new();
        let mut ud = self.user_data.clone();
        ud.resize(16, 0);
        let vgprs = parse_program(self.hash)?.iter().flat_map(|l| l.args.clone()).filter_map(|a| if let Arg::V(r, _) = a { r.into_iter().max() } else { None }).max().unwrap_or(0) + 1;
        let _ = write!(
            m,
            "kdcap 2\nseq {seq}\nframe 1\nhash {}\ncode_addr 0x0\nkind direct\ninitiator 0x41\ndims {} {} 1\nnum_thread 8 8 1\nwave_size 64\nuser_sgprs {}\nuser_data {}\n\
             tgid_en 1 1 0\ntg_size_en 0\ntidig_comp_cnt 1\nlds_size_dwords 0\nscratch_en 0\nfloat_mode 0xc0\nvgprs {vgprs}\nshared_vgprs 0\ndx10_clamp 1\nieee_mode 0\n",
            self.hash,
            self.groups[0],
            self.groups[1],
            self.user_data.len(),
            ud.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(" ")
        );
        let _ = writeln!(m, "synthetic {}", self.title);
        for (id, addr, ..) in &self.tables {
            let _ = writeln!(m, "table {id} {addr:#x}");
        }
        for (id, v, _) in &self.buffers {
            let _ = writeln!(m, "vsharp {id} {:#x} {:#x} {:#x} {:#x}", v[0], v[1], v[2], v[3]);
        }
        let mut all: Vec<(u32, String)> = Vec::new();
        for i in &self.images {
            let layout = Layout::new(&i.surface())?;
            let t = i.tsharp.iter().map(|w| format!(" {w:#x}")).collect::<String>();
            all.push((
                i.id,
                format!(
                    "tsharp {}{t}\nimage {} {} type 9 format {} tile {:#x} width {} height {} depth 1 levels {}-{}/{} layers 0-0 pitch {} compressed {} current host kyty {}\n",
                    i.id,
                    i.id,
                    i.access,
                    i.tex.format,
                    i.kind.mode,
                    i.size.0,
                    i.size.1,
                    i.tex.level,
                    i.tex.level,
                    i.levels,
                    layout.mips[0].pitch,
                    i.kind.compressed as u32,
                    i.id
                ),
            ));
        }
        for (id, access) in &self.nulls {
            all.push((*id, format!("tsharp {id} 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\nimage {id} {access} null\n")));
        }
        all.sort();
        for (_, text) in all {
            m += &text;
        }
        let mut range = |m: &mut String, phase: &str, kind: &str, id: u32, addr: u64, bytes: &[u8], layout: &str| {
            let _ = writeln!(m, "range {phase} {kind} {id} {addr:#x} {} ok {}{layout}", bytes.len(), blob.len());
            blob.extend_from_slice(bytes);
        };
        // Tables: the whole pages that cover the window and 64 bytes more.
        for (id, addr, lo, hi) in &self.tables {
            let (first, last) = ((addr + lo) & !0xfff, (addr + hi + 64 + 0xfff) & !0xfff);
            let mut bytes = Vec::new();
            for page in (first..last).step_by(4096) {
                bytes.extend_from_slice(self.memory.pages.get(&page).map_or(&[0u8; 4096][..], |p| p));
            }
            range(&mut m, "before", "table", *id, first, &bytes, "");
        }
        for (id, v, bytes) in &self.buffers {
            range(&mut m, "before", "buffer", *id, v[0] as u64 | ((v[1] & 0xffff) as u64) << 32, bytes, "");
        }
        let word = |i: &Image| if i.kind.delivery == Delivery::Linear { " linear" } else { " guest" };
        // One range per texture and phase, whatever the number of T#s over it.
        let first = |i: &Image, written: bool| !self.images.iter().any(|j| j.id < i.id && j.tex.base == i.tex.base && (!written || j.after.is_some()));
        for i in self.images.iter().filter(|i| first(i, false)) {
            range(&mut m, "before", "image", i.id, i.tex.base, &self.texture_bytes(i, false)?, word(i));
        }
        for i in self.images.iter().filter(|i| i.after.is_some() && first(i, true)) {
            range(&mut m, "after", "image", i.id, i.tex.base, &self.texture_bytes(i, true)?, word(i));
        }
        m += "end\n";
        std::fs::write(format!("{dir}/{stem}.txt"), m).map_err(|e| e.to_string())?;
        std::fs::write(format!("{dir}/{stem}.bin"), blob).map_err(|e| e.to_string())?;
        Ok(stem)
    }
}

const INPUT: u64 = 0xfb_9000_0000;
const FLOAT_TARGET: u64 = 0xfb_a000_0000;
const PACKED_TARGET: u64 = 0xfb_b000_0000;

/// The copy: table 0 at user data 2:3 holds a V# at +0, the source T# at +0x10 and the target
/// T# at +0x30; the V#'s buffer holds 32-byte records and the record numbered by user data 4
/// starts with the width and height to copy.
fn copy_capture(kind: Kind, format: u32, bounds: Option<(u32, u32)>, target: Option<Kind>) -> Result<Capture, String> {
    let (w, h) = (1280u32, 720u32);
    let target = target.unwrap_or(Kind { compressed: false, ..kind });
    let title = format!("copy {} {} to {}{}", format_name(format), kind.name(), target.name(), bounds.map_or(String::new(), |(a, b)| format!(", the first {a}x{b} only")));
    let label = format!("COPY  {}  {}", format_name(format).replace('_', " "), kind.name().replace('_', " "));
    let source = Image::new(1, "r", kind, INPUT, format, w, h, scene_elements(format, &scene(w as usize, h as usize, &label))?);
    let dest = Image::new(2, "w", target, FLOAT_TARGET, format, w, h, backdrop(format, w, h)?);
    let (table, buffer, record) = (0x10_4b49_e888u64, 0x10_4b40_0100u64, 1u32);
    let vsharp = [buffer as u32, (buffer >> 32) as u32 | 64 << 16, 1, 0x5204];
    let mut records = vec![0u8; 64];
    let (bw, bh) = bounds.unwrap_or((w, h));
    records[32..36].copy_from_slice(&bw.to_le_bytes());
    records[36..40].copy_from_slice(&bh.to_le_bytes());
    let mut memory = Memory::default();
    memory.write_dwords(table, &vsharp);
    memory.write_dwords(table + 0x10, &source.tsharp);
    memory.write_dwords(table + 0x30, &dest.tsharp);
    memory.write(buffer, &records);
    Ok(Capture {
        hash: COPY,
        title,
        user_data: vec![0x0c97_e510, 0x10, table as u32, (table >> 32) as u32, record],
        groups: [w / 8, h / 8],
        memory,
        tables: vec![(0, table, 0, 0x50)],
        buffers: vec![(0, vsharp, records)],
        images: vec![source, dest],
        nulls: Vec::new(),
        hidden: Vec::new(),
        host: Host::default(),
    })
}

/// What the downsample writes: float RGB to the T# at +0x20, or with bit 5 of the flag word set
/// a packed 5_9_9_9 dword to the T# at +0x40.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    Float,
    Packed,
    /// Float, with the other target bound as well.
    FloatBothBound,
}

/// The downsample: table 2 at user data 2:3 holds the source T# at +0, the float target's at
/// +0x20 and the packed target's at +0x40; user data 4..7 are the target's and the source's
/// width and height; the flag word is at +0x96c of the table whose address is at +0xb60 of
/// table 0 (user data 0:1).
fn downsample_capture(kind: Kind, format: u32, target: Target, source_size: (u32, u32), out_kind: Option<Kind>, host: Host) -> Result<Capture, String> {
    let ((sw, sh), (w, h)) = (source_size, (640u32, 360u32));
    let out_kind = out_kind.unwrap_or(Kind { compressed: false, ..kind });
    let packed = target == Target::Packed;
    let title = format!(
        "downsample {sw}x{sh} {} {} to {} {}{}",
        format_name(format),
        kind.name(),
        if packed { "hand-packed 5_9_9_9 in 32_UINT" } else { "16_16_16_16_FLOAT" },
        out_kind.name(),
        match (host.weight_steps, host.half_toward_zero) {
            (false, false) => "",
            (true, false) => "; reference with filter weights in steps of 1/256",
            (false, true) => "; reference with half-float stores rounded toward zero",
            (true, true) => "; reference with filter weights in steps of 1/256 and half-float stores rounded toward zero",
        }
    );
    let label = format!("13 TAPS  {}  {}", format_name(format).replace('_', " "), kind.name().replace('_', " "));
    let source = Image::new(0, "r", kind, INPUT, format, sw, sh, scene_elements(format, &scene(sw as usize, sh as usize, &label))?);
    let float = Image::new(2, "w", out_kind, FLOAT_TARGET, HALF4, w, h, backdrop(HALF4, w, h)?);
    let pack = Image::new(1, "w", out_kind, PACKED_TARGET, UINT32, w, h, backdrop(UINT32, w, h)?);
    let (t0, t1, t2) = (0x10_0745_8a90u64, 0x10_0746_2000u64, 0x10_4c63_abd0u64);
    let mut memory = Memory::default();
    memory.write_dwords(t0 + 0xb60, &[t1 as u32, (t1 >> 32) as u32]);
    // Other bits of the flag word are set too; only bit 5 is read.
    memory.write_dwords(t1 + 0x96c, &[0x0000_1041 | (packed as u32) << 5]);
    memory.write_dwords(t2, &source.tsharp);
    let (mut images, mut nulls) = (vec![source], Vec::new());
    for (image, offset, used) in [(pack, 0x40, packed), (float, 0x20, !packed)] {
        if used || target == Target::FloatBothBound {
            memory.write_dwords(t2 + offset, &image.tsharp);
            images.push(image);
        } else {
            memory.write_dwords(t2 + offset, &[0; 8]);
            nulls.push((image.id, "w"));
        }
    }
    Ok(Capture {
        hash: DOWNSAMPLE,
        title,
        user_data: vec![t0 as u32, (t0 >> 32) as u32, t2 as u32, (t2 >> 32) as u32, w, h, sw, sh],
        groups: [w / 8, h / 8],
        memory,
        tables: vec![(0, t0, 0xb60, 0xb68), (1, t1, 0x96c, 0x970), (2, t2, 0, 0x60)],
        buffers: Vec::new(),
        images,
        nulls,
        hidden: Vec::new(),
        host,
    })
}

/// The downsample from one level of a texture into the next: the source T# and the float
/// target's T# name the same memory and differ in BASE_LEVEL, as the passes of a chain of
/// downsamples do when the chain is one texture. The other levels hold pictures of their own,
/// which the dispatch must leave as they are.
fn chain_capture(kind: Kind, levels: u32, host: Host) -> Result<Capture, String> {
    let (size, format) = ((1280u32, 720u32), HALF4);
    let title = format!(
        "downsample level 0 of a {}x{} {} {} texture of {levels} levels into its level 1{}",
        size.0,
        size.1,
        format_name(format),
        kind.name(),
        if host.half_toward_zero { "; reference with half-float stores rounded toward zero" } else { "" }
    );
    let label = format!("13 TAPS  LEVEL 0 TO 1 OF {levels}  {}", kind.name().replace('_', " "));
    let source = Image::view(0, "r", kind, INPUT, format, size, levels, 0, scene_elements(format, &scene(1280, 720, &label))?);
    let target = Image::view(2, "w", kind, INPUT, format, size, levels, 1, backdrop(format, 640, 360)?);
    let mut hidden = Vec::new();
    for l in 2..levels {
        let (w, h) = level_size(size, l);
        // A ramp across and one down, and the level number in Z.
        let ramp: Vec<[f32; 3]> = (0..w * h).map(|i| [(i % w) as f32 / w as f32, (i / w) as f32 / h as f32, l as f32 / 16.0]).collect();
        hidden.push((source.tex.base, l, scene_elements(format, &ramp)?));
    }
    let (t0, t1, t2) = (0x10_0745_8a90u64, 0x10_0746_2000u64, 0x10_4c63_abd0u64);
    let mut memory = Memory::default();
    memory.write_dwords(t0 + 0xb60, &[t1 as u32, (t1 >> 32) as u32]);
    memory.write_dwords(t1 + 0x96c, &[0x0000_1041]);
    memory.write_dwords(t2, &source.tsharp);
    memory.write_dwords(t2 + 0x20, &target.tsharp);
    memory.write_dwords(t2 + 0x40, &[0; 8]);
    Ok(Capture {
        hash: DOWNSAMPLE,
        title,
        user_data: vec![t0 as u32, (t0 >> 32) as u32, t2 as u32, (t2 >> 32) as u32, 640, 360, 1280, 720],
        groups: [80, 45],
        memory,
        tables: vec![(0, t0, 0xb60, 0xb68), (1, t1, 0x96c, 0x970), (2, t2, 0, 0x60)],
        buffers: Vec::new(),
        images: vec![source, target],
        nulls: vec![(1, "w")],
        hidden,
        host,
    })
}

type Build = Box<dyn Fn() -> Result<Capture, String>>;

fn cases() -> Vec<Build> {
    let mut v: Vec<Build> = Vec::new();
    for format in [UNORM8, HALF4] {
        for kind in [LINEAR, S_256B, R_X_COMPRESSED, R_X_AS_LINEAR] {
            v.push(Box::new(move || copy_capture(kind, format, None, None)));
        }
    }
    v.push(Box::new(|| copy_capture(S_4KB, HALF4, Some((1000, 600)), Some(S_64KB))));
    let full = (1280, 720);
    for (kind, format, target) in [
        (LINEAR, UNORM8, Target::Float),
        (LINEAR, HALF4, Target::Packed),
        (S_256B, UNORM8, Target::Packed),
        (S_256B, HALF4, Target::Float),
        (R_X, UNORM8, Target::Float),
        (R_X, HALF4, Target::Packed),
        (R_X_AS_LINEAR, UNORM8, Target::Packed),
        (R_X_AS_LINEAR, HALF4, Target::Float),
        (R_X_COMPRESSED, F10_11_11, Target::FloatBothBound),
    ] {
        v.push(Box::new(move || downsample_capture(kind, format, target, full, None, Host::default())));
    }
    // A source that is not twice the target: the taps fall between texel corners, where the
    // filter weights are not multiples of 1/256. Four references: exact weights or weights in
    // steps of 1/256, each with a half-float store that rounds to nearest or toward zero.
    for half_toward_zero in [false, true] {
        for weight_steps in [false, true] {
            v.push(Box::new(move || downsample_capture(S_4KB, HALF4, Target::Float, (1024, 576), Some(S_64KB), Host { weight_steps, half_toward_zero })));
        }
    }
    // The first two-to-one downsample again, against a reference whose store rounds toward zero.
    v.push(Box::new(move || downsample_capture(LINEAR, UNORM8, Target::Float, full, None, Host { weight_steps: false, half_toward_zero: true })));
    // One texture read at level 0 and written at level 1: as a shadow copy of four levels, in
    // place with a whole chain (whose small levels share the tail block), and delivered linear.
    let toward_zero = Host { weight_steps: false, half_toward_zero: true };
    v.push(Box::new(move || chain_capture(R_X, 4, Host::default())));
    v.push(Box::new(move || chain_capture(S_64KB, 11, toward_zero)));
    v.push(Box::new(move || chain_capture(R_X_AS_LINEAR, 3, toward_zero)));
    v
}

/// `image-synth <dir> [--only=N,N..]`
pub fn cmd(args: &[String]) -> Result<(), String> {
    let dir = args.get(2).filter(|a| !a.starts_with("--")).ok_or("image-synth <dir> [--only=N,N..]")?;
    let only: Vec<u32> = args.iter().filter_map(|a| a.strip_prefix("--only=")).flat_map(|v| v.split(',')).filter_map(|n| n.parse().ok()).collect();
    std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
    std::fs::write(format!("{dir}/plans.txt"), PLANS).map_err(|e| e.to_string())?;
    let mut index = String::from("stem\tcapture\n");
    for (k, build) in cases().iter().enumerate() {
        let seq = k as u32 + 1;
        if !only.is_empty() && !only.contains(&seq) {
            continue;
        }
        let mut c = build()?;
        c.emulate().map_err(|e| format!("{}: {e}", c.title))?;
        let stem = c.write(dir, seq)?;
        let changed: Vec<String> = c
            .images
            .iter()
            .filter_map(|i| i.after.as_ref().map(|a| (i, a)))
            .map(|(i, a)| {
                let n = element_bytes(i.tex.format);
                format!("image {}: {} of {} texels changed", i.id, a.chunks_exact(n).zip(i.tex.elements.chunks_exact(n)).filter(|(x, y)| x != y).count(), a.len() / n)
            })
            .collect();
        println!("{stem}: {} ({})", c.title, changed.join(", "));
        index += &format!("{stem}\t{}\n", c.title);
    }
    if only.is_empty() {
        std::fs::write(format!("{dir}/index.tsv"), index).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        for h in 0..=0xffffu16 {
            let f = half_to_f32(h);
            if f.is_nan() {
                assert!(half_to_f32(f32_to_half(f, false)).is_nan());
            } else {
                assert_eq!((f32_to_half(f, false), f32_to_half(f, true)), (h, h), "{h:#x} = {f}");
            }
        }
        // Ties go to the even neighbour; a mantissa that rounds up to 2 raises the exponent.
        let (one, next) = (half_to_f32(0x3c00), half_to_f32(0x3c01));
        assert_eq!(f32_to_half((one + next) / 2.0, false), 0x3c00);
        assert_eq!(f32_to_half((next + half_to_f32(0x3c02)) / 2.0, false), 0x3c02);
        assert_eq!(f32_to_half(1.99999, false), 0x4000);
        assert_eq!(f32_to_half(1e9, false), 0x7c00);
        assert_eq!(f32_to_half(half_to_f32(1) * 0.75, false), 1);
        assert_eq!(f32_to_half(half_to_f32(1) * 0.5, false), 0);
        assert_eq!(f32_to_half(half_to_f32(1) * 1.5, false), 2);
        // Toward zero.
        assert_eq!(f32_to_half(1.99999, true), 0x3fff);
        assert_eq!(f32_to_half(-1.99999, true), 0xbfff);
        assert_eq!(f32_to_half(1e9, true), 0x7bff);
        assert_eq!(f32_to_half(half_to_f32(1) * 1.9, true), 1);
        assert_eq!(f32_to_half(half_to_f32(1) * 0.9, true), 0);
    }

    #[test]
    fn operands() {
        assert!(matches!(parse_arg("v[15:17]").unwrap(), Arg::V(r, false) if r == [15, 16, 17]));
        assert!(matches!(parse_arg("[v34, v37]").unwrap(), Arg::V(r, false) if r == [34, 37]));
        assert!(matches!(parse_arg("-v4").unwrap(), Arg::V(r, true) if r == [4]));
        assert!(matches!(parse_arg("s[4:11]").unwrap(), Arg::S(4)));
        assert!(matches!(parse_arg("vcc_hi").unwrap(), Arg::S(107)));
        assert!(matches!(parse_arg("-0.5").unwrap(), Arg::Imm(0xbf00_0000)));
        assert!(matches!(parse_arg("0x3e59999a").unwrap(), Arg::Imm(0x3e59_999a)));
        assert!(matches!(parse_arg("3").unwrap(), Arg::Imm(3)));
    }
}
