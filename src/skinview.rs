//! Point-cloud viewer for the game's character skinning compute programs ("stream skinning"),
//! drawn from the native replay output of a dispatch capture (docs/dispatch-capture.md).
//!
//! One dispatch skins one mesh part of one character. Its job record is table 1 of the plan:
//!   +0x00  vertex stream descriptors of the mesh data, (byte offset << 8) | stride each
//!   +0x28  bone palette base of this frame, +0x2c bone palette base of the previous frame
//!          (indices into the 3x4 matrix buffer; a character has one palette per frame)
//!   +0x30  base into the bone remap buffer
//!   +0x34  output word: bits 23:0 << 4 = byte offset of the chunk, bits 25:24 = which of the
//!          two output buffers (0: V# at pass table +0x260, otherwise +0x270), bit 28 / bit 29 =
//!          position format, bit 30 = the second stream is written
//!   +0x38  vertex count N
//!   +0x3c  index of the character's 48-byte record at pass table + 0x90, +0x40 / +0x44
//!          descriptor indices of mesh data and bone remap
//! The chunk it writes into the byte-addressed output buffer:
//!   +0     N, 0xdeadbeef, six zero dwords
//!   +32    N positions of stride S: float3 (bit 29, S = 12); else x | y << 10 | z << 20 with bit
//!          31 set (bit 28, S = 4); else 64 bits holding y low byte, x 24 bits, y high 16 bits,
//!          z 16 bits (S = 8). The packed forms cover -3..3 per axis.
//!   +32+N*S  with bit 30: N records of 4 + S bytes: the skinned tangent frame as one dword, then
//!          the position skinned with the previous frame's palette, in the same format.
//! A vertex the game's visibility mask excludes gets all ones as its position and no record in
//! the second stream.
//! Positions are in the character's own skinning space, so the parts of one character (same
//! palette) fit together as written. The model matrix that places a character is a 4x4 row
//! matrix at the start of the 128-byte constant block whose V# is at table 0 + 0x40 of the jobs
//! that have one; the eight programs decoded here do not read it (a6cefdb9a3c2fd5e of the same
//! family multiplies the skinned position with it), so it is used for the map only.

use crate::replay::{self, Capture, Range};
use crate::{demo, font};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_int};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

/// The programs whose output layout was read from their code, and whether they have the store
/// sites of the second stream.
const PROGRAMS: [(&str, bool); 8] = [
    ("1e78cde03ccbe58d", true),
    ("2c06745267ef08e5", true),
    ("330912b3cbbafa3f", true),
    ("37d22444fcd4979e", true),
    ("40994ded974c2796", true),
    ("9ef8f844ad1b6666", true),
    ("ed26cbe65641198b", false),
    ("21b8328405933e17", false),
];
const MARKER: u32 = 0xdead_beef;
const JOB_BYTES: usize = 0x48;

const W: usize = 1280;
const H: usize = 720;
const OUT_DIR: &str = "out/view/skin";
const REPLAY_DIR: &str = "out/replay";

const BACKGROUND: u32 = 0xFF0B_0C10;
const WHITE: u32 = 0xFFF2_F2F2;
const DIM: u32 = 0xFF9A_A0AC;
const FAINT: u32 = 0xFF5A_6070;
/// One colour per program, in the order the programs first appear in the capture.
const COLOURS: [u32; 8] = [0xFF9F1C, 0x3FA9FF, 0x6FE06F, 0xFF6AD5, 0xFFE566, 0xA08CFF, 0xF2453D, 0xF2F2F2];
/// Chunks the emulator's own dispatches wrote.
const CONTEXT: u32 = 0x6A7084;

#[derive(Clone, Copy, Debug)]
struct Job {
    n: u32,
    output: u32,
    palette: u32,
    prev_palette: u32,
}

impl Job {
    fn parse(b: &[u8]) -> Job {
        Job { palette: dw(b, 10), prev_palette: dw(b, 11), output: dw(b, 13), n: dw(b, 14) }
    }
    /// Which of the two output buffers: 0 is the V# at pass table + 0x260, 1 the one at + 0x270.
    fn buffer(&self) -> u32 {
        if (self.output >> 24) & 3 == 0 { 0 } else { 1 }
    }
    fn base(&self) -> u64 {
        ((self.output & 0xff_ffff) as u64) << 4
    }
    fn stride(&self) -> usize {
        if self.output & (1 << 29) != 0 {
            12
        } else if self.output & (1 << 28) != 0 {
            4
        } else {
            8
        }
    }
    /// Record size of the second stream, 0 when it is not written.
    fn second(&self) -> usize {
        if self.output & (1 << 30) != 0 { 4 + self.stride() } else { 0 }
    }
    fn size(&self) -> usize {
        32 + self.n as usize * (self.stride() + self.second())
    }
    /// The bytes a dispatch of a program can touch: one with the second stream's store sites
    /// and bit 30 clear stores every thread's record to the one place after the positions.
    fn extent(&self, second_sites: bool) -> usize {
        self.size() + if second_sites && self.second() == 0 { 4 + self.stride() } else { 0 }
    }
}

fn dw(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())
}

fn read_at(path: &str, off: u64, len: usize) -> Option<Vec<u8>> {
    let f = File::open(path).ok()?;
    let mut v = vec![0u8; len];
    f.read_exact_at(&mut v, off).ok()?;
    Some(v)
}

/// A position record, or None for a vertex stored as all ones.
fn position(r: &[u8]) -> Option<[f32; 3]> {
    if r.iter().all(|&b| b == 0xff) {
        return None;
    }
    Some(match r.len() {
        12 => [f32::from_bits(dw(r, 0)), f32::from_bits(dw(r, 1)), f32::from_bits(dw(r, 2))],
        4 => {
            let d = dw(r, 0);
            let c = |v: u32| ((v & 1023) as f32 / 1023.0 - 0.5) * 6.0;
            [c(d), c(d >> 10), c(d >> 20)]
        }
        _ => {
            // Stored as trunc(v * 2^24 / 6 + 2^23 - 0.5) for x and y, 16 bits likewise for z.
            let (a, b) = (dw(r, 0), dw(r, 1));
            let (x, y, z) = (a >> 8, (a & 0xff) | ((b & 0xffff) << 8), b >> 16);
            [(x as f32 - 8388607.0) / 2796202.5, (y as f32 - 8388607.0) / 2796202.5, (z as f32 - 32767.0) / 10922.5]
        }
    })
}

/// The normal of a tangent-frame dword: octahedral, 10 + 10 bits when bit 31 is set, 8 + 8 bits
/// otherwise (the rest of the dword holds the tangent).
fn normal(d: u32) -> [f32; 3] {
    let (x, y) = if d >> 31 != 0 {
        ((d & 1023) as f32 * (2.0 / 1023.0) - 1.0, ((d >> 10) & 1023) as f32 * (2.0 / 1023.0) - 1.0)
    } else {
        ((d & 255) as f32 * (2.0 / 255.0) - 1.0, ((d >> 8) & 255) as f32 * (2.0 / 255.0) - 1.0)
    };
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).clamp(0.0, 1.0);
    let (x, y) = (x + if x >= 0.0 { -t } else { t }, y + if y >= 0.0 { -t } else { t });
    let l = (x * x + y * y + z * z).sqrt().max(1e-9);
    [x / l, y / l, z / l]
}

struct Pt {
    p: [f32; 3],
    /// Zero when the chunk has no tangent frames.
    n: [f32; 3],
}

struct Chunk {
    pts: Vec<Pt>,
    /// Vertices stored as all ones.
    unused: usize,
    /// Largest distance between a vertex and its position of the previous frame, for a chunk
    /// with the second stream.
    moved: Option<f32>,
}

fn decode(job: &Job, bytes: &[u8]) -> Result<Chunk, String> {
    if bytes.len() < job.size() {
        return Err("chunk is cut short".into());
    }
    if dw(bytes, 0) != job.n || dw(bytes, 1) != MARKER || (2..8).any(|i| dw(bytes, i) != 0) {
        return Err(format!("no chunk header for {} vertices at {:#x}", job.n, job.base()));
    }
    let (n, s, s2) = (job.n as usize, job.stride(), job.second());
    let mut c = Chunk { pts: Vec::with_capacity(n), unused: 0, moved: (s2 != 0).then_some(0.0) };
    for i in 0..n {
        let Some(p) = position(&bytes[32 + i * s..][..s]) else {
            c.unused += 1;
            continue;
        };
        let mut pt = Pt { p, n: [0.0; 3] };
        if s2 != 0 {
            let r = &bytes[32 + n * s + i * s2..][..s2];
            pt.n = normal(dw(r, 0));
            if let Some(q) = position(&r[4..]) {
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                c.moved = c.moved.map(|m| m.max(d));
            }
        }
        if p.iter().all(|v| v.is_finite()) {
            c.pts.push(pt);
        } else {
            c.unused += 1;
        }
    }
    Ok(c)
}

/// Differing dwords between two copies of a chunk: header, positions, tangent frames, previous
/// positions.
fn stream_diffs(job: &Job, a: &[u8], b: &[u8]) -> [usize; 4] {
    let (n, s, s2) = (job.n as usize, job.stride(), job.second());
    let mut d = [0; 4];
    for i in 0..job.size().min(a.len()).min(b.len()) / 4 {
        if dw(a, i) == dw(b, i) {
            continue;
        }
        let off = i * 4;
        let k = if off < 32 {
            0
        } else if off < 32 + n * s {
            1
        } else if (off - 32 - n * s) % s2.max(1) < 4 {
            2
        } else {
            3
        };
        d[k] += 1;
    }
    d
}

struct Cap {
    c: Capture,
    bin: String,
}

impl Cap {
    fn range(&self, after: bool, kind: &str, addr: u64, len: u64) -> Option<&Range> {
        self.c.ranges.iter().find(|r| r.after == after && r.kind == kind && r.status == "ok" && r.addr <= addr && addr + len <= r.addr + r.size)
    }
    /// Captured guest bytes of one phase.
    fn guest(&self, after: bool, kind: &str, addr: u64, len: usize) -> Option<Vec<u8>> {
        let r = self.range(after, kind, addr, len as u64)?;
        read_at(&self.bin, r.offset + (addr - r.addr), len)
    }
    /// The written range of an output buffer and its offset in the native output file, which
    /// holds the written ranges in manifest order.
    fn written(&self, id: u32) -> Option<(u64, &Range)> {
        let mut off = 0;
        for r in self.c.ranges.iter().filter(|r| r.after) {
            if r.kind == "buffer" && r.id == id {
                return Some((off, r));
            }
            off += r.size;
        }
        None
    }
}

/// Where two byte ranges differ: first and one past the last differing byte, differing dwords.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Extent {
    first: u64,
    end: u64,
    dwords: u64,
}

fn differing(a: &File, a_off: u64, b: &File, b_off: u64, len: u64) -> Result<Option<Extent>, String> {
    const BLOCK: usize = 4 << 20;
    let (mut x, mut y) = (vec![0u8; BLOCK], vec![0u8; BLOCK]);
    let mut e: Option<Extent> = None;
    let mut done = 0u64;
    while done < len {
        let n = BLOCK.min((len - done) as usize);
        a.read_exact_at(&mut x[..n], a_off + done).map_err(|e| e.to_string())?;
        b.read_exact_at(&mut y[..n], b_off + done).map_err(|e| e.to_string())?;
        if x[..n] != y[..n] {
            for (i, (p, q)) in x[..n].chunks(4).zip(y[..n].chunks(4)).enumerate() {
                if p != q {
                    let at = done + i as u64 * 4;
                    let e = e.get_or_insert(Extent { first: at, end: at, dwords: 0 });
                    e.end = at + p.len() as u64;
                    e.dwords += 1;
                }
            }
        }
        done += n as u64;
    }
    Ok(e)
}

/// Per written range of every replayed capture, where the native output differs from the bytes
/// the capture held before the dispatch. Comparing whole output buffers is slow, so the result
/// is kept in a file next to the pictures and reused while the native output is unchanged.
struct Extents {
    dir: String,
    known: BTreeMap<(String, u32), (u64, u64, Option<Extent>)>,
    changed: bool,
}

impl Extents {
    fn path() -> String {
        format!("{OUT_DIR}/extents.tsv")
    }
    fn load(dir: &str) -> Extents {
        let mut e = Extents { dir: dir.to_string(), known: BTreeMap::new(), changed: false };
        let text = std::fs::read_to_string(Self::path()).unwrap_or_default();
        let mut lines = text.lines();
        if lines.next() != Some(&format!("# {dir}")) {
            return e;
        }
        for l in lines {
            let f: Vec<&str> = l.split('\t').collect();
            let n: Vec<u64> = f.iter().skip(1).filter_map(|v| v.parse().ok()).collect();
            if f.len() == 7 && n.len() == 6 {
                let x = (n[5] != 0).then_some(Extent { first: n[3], end: n[4], dwords: n[5] });
                e.known.insert((f[0].to_string(), n[0] as u32), (n[1], n[2], x));
            }
        }
        e
    }
    fn get(&mut self, cap: &Cap, native: &str, id: u32) -> Result<Option<Extent>, String> {
        let meta = std::fs::metadata(native).map_err(|e| format!("{native}: {e}"))?;
        let stamp = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let key = (cap.c.stem.clone(), id);
        if let Some(&(len, time, x)) = self.known.get(&key) {
            if len == meta.len() && time == stamp {
                return Ok(x);
            }
        }
        let (off, r) = cap.written(id).ok_or("no written range")?;
        let before = cap.range(false, "buffer", r.addr, r.size).ok_or("the capture has no bytes from before the dispatch for a written buffer")?;
        let a = File::open(native).map_err(|e| e.to_string())?;
        let b = File::open(&cap.bin).map_err(|e| e.to_string())?;
        let x = differing(&a, off, &b, before.offset, r.size)?;
        self.known.insert(key, (meta.len(), stamp, x));
        self.changed = true;
        Ok(x)
    }
    fn save(&self) {
        if !self.changed {
            return;
        }
        let mut s = format!("# {}\n", self.dir);
        for ((stem, id), (len, time, x)) in &self.known {
            let x = x.unwrap_or(Extent { first: 0, end: 0, dwords: 0 });
            s += &format!("{stem}\t{id}\t{len}\t{time}\t{}\t{}\t{}\n", x.first, x.end, x.dwords);
        }
        let _ = std::fs::write(Self::path(), s);
    }
}

fn mem_read(pages: &BTreeMap<u64, Vec<u8>>, addr: u64, len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(len);
    let mut a = addr;
    while out.len() < len {
        let page = a & !4095;
        let o = (a - page) as usize;
        let n = (4096 - o).min(len - out.len());
        out.extend_from_slice(&pages.get(&page)?[o..o + n]);
        a += n as u64;
    }
    Some(out)
}

/// The model matrix of a job whose table 0 sits 0x80 below its job record and binds a 128-byte
/// constant block at + 0x40: sixteen floats, rows 0..2 the axes, row 3 the translation.
fn placement(pages: &BTreeMap<u64, Vec<u8>>, t1: u64) -> Option<[f32; 16]> {
    let t0 = t1.checked_sub(0x80)?;
    let link = mem_read(pages, t0 + 0x70, 8)?;
    if dw(&link, 0) as u64 | (dw(&link, 1) as u64) << 32 != t1 {
        return None;
    }
    let v = mem_read(pages, t0 + 0x40, 16)?;
    if dw(&v, 1) >> 16 != 1 || dw(&v, 2) != 0x80 || dw(&v, 3) != 0x3000_5004 {
        return None;
    }
    let block = mem_read(pages, dw(&v, 0) as u64 | ((dw(&v, 1) & 0xffff) as u64) << 32, 64)?;
    let m: [f32; 16] = std::array::from_fn(|i| f32::from_bits(dw(&block, i)));
    (m.iter().all(|v| v.is_finite()) && m[3] == 0.0 && m[7] == 0.0 && m[11] == 0.0 && m[15] == 1.0).then_some(m)
}

struct Part {
    stem: String,
    /// Index into `Scene::programs`; unused for a chunk the emulator wrote.
    program: usize,
    native: bool,
    character: usize,
    pts: Vec<Pt>,
    unused: usize,
    /// The replay's status for the dispatch and its number of differing dwords.
    verdict: Option<(String, u64)>,
}

#[derive(Default)]
struct Frame {
    number: u64,
    parts: Vec<Part>,
    /// Native parts whose replay verdict is known, and how many of those are bit-identical.
    judged: usize,
    identical: usize,
    differing_dwords: u64,
    /// Model matrix per character, where a job of the character in a captured page binds one.
    place: BTreeMap<usize, [f32; 16]>,
}

#[derive(Clone, Copy, Default)]
struct Fit {
    centre: [f32; 3],
    radius: f32,
    half_height: f32,
}

struct Character {
    label: String,
    /// Framing with and without the emulator's parts.
    fit: [Fit; 2],
}

pub struct Scene {
    dir: String,
    frames: Vec<Frame>,
    programs: Vec<String>,
    characters: Vec<Character>,
    /// Most characters with native parts in one frame.
    slots: usize,
    /// Largest |x| or |y| of a model matrix translation.
    map_reach: f32,
}

fn verdicts() -> BTreeMap<String, (String, u64)> {
    let text = std::fs::read_to_string(format!("{REPLAY_DIR}/summary.tsv")).unwrap_or_default();
    text.lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some((f.first()?.to_string(), (f.get(2)?.to_string(), f.get(4)?.parse().ok()?)))
        })
        .collect()
}

fn label(i: usize) -> String {
    let c = (b'A' + (i % 26) as u8) as char;
    if i < 26 { c.to_string() } else { format!("{c}{}", i / 26) }
}

fn num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i != 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn load(dir: &str) -> Result<Scene, String> {
    std::fs::create_dir_all(OUT_DIR).map_err(|e| e.to_string())?;
    let mut caps = Vec::new();
    for stem in replay::list(dir)? {
        let c = Capture::manifest(dir, &stem)?;
        caps.push(Cap { bin: format!("{dir}/{stem}.bin"), c });
    }
    caps.sort_by_key(|c| (c.c.frame, c.c.seq));
    let verdict = verdicts();
    let mut extents = Extents::load(dir);
    let mut programs: Vec<String> = Vec::new();
    let mut frames: Vec<Frame> = Vec::new();
    // Characters are followed by their palettes: this frame's palette of a job is the previous
    // frame's palette of the same character's jobs one frame later.
    let mut chain: BTreeMap<(u64, u32), u32> = BTreeMap::new();
    // (frame, palette) of every part, native first; resolved to characters at the end.
    let mut owner: Vec<Vec<u32>> = Vec::new();
    let mut matrices: Vec<BTreeMap<u32, [f32; 16]>> = Vec::new();
    let mut table = String::from("stem\tframe\tprogram\tpalette\tbuffer\tbase\tvertices\tposition_stride\tsecond_stride\tchunk_bytes\tdrawn\tunused\tmoved\tdwords_differing_from_before\tverdict\tchunk_dwords_differing_from_emulator(header,positions,frames,previous)\n");

    let numbers: BTreeSet<u64> = caps.iter().map(|c| c.c.frame).collect();
    for &number in &numbers {
        let of_frame: Vec<&Cap> = caps.iter().filter(|c| c.c.frame == number).collect();
        let mut frame = Frame { number, ..Default::default() };
        let mut palettes: Vec<u32> = Vec::new();
        // The frame's job pages: every table page of every capture of the frame, later captures
        // over earlier ones.
        let mut pages: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        for cap in &of_frame {
            for r in cap.c.ranges.iter().filter(|r| !r.after && r.kind == "table" && r.status == "ok" && r.addr % 4096 == 0) {
                if let Some(b) = read_at(&cap.bin, r.offset, r.size as usize) {
                    for (i, p) in b.chunks_exact(4096).enumerate() {
                        pages.insert(r.addr + i as u64 * 4096, p.to_vec());
                    }
                }
            }
        }
        let mut native_jobs: BTreeSet<u64> = BTreeSet::new();
        let mut usable: Vec<&Cap> = Vec::new();
        for cap in &of_frame {
            let c = &cap.c;
            let Some(&(_, second_sites)) = PROGRAMS.iter().find(|p| p.0 == c.hash) else {
                println!("{}: not drawn: {} is not a stream skinning program this decoder knows", c.stem, c.hash);
                continue;
            };
            if let Some(why) = c.unusable() {
                println!("{}: not drawn: {why}", c.stem);
                continue;
            }
            let native = format!("{REPLAY_DIR}/{}.native.bin", c.stem);
            let expect: u64 = c.ranges.iter().filter(|r| r.after).map(|r| r.size).sum();
            if std::fs::metadata(&native).map(|m| m.len()).ok() != Some(expect) {
                println!("{}: not drawn: no native output ({native}); run `amd-direct replay {dir} --while-playing` first", c.stem);
                continue;
            }
            let part = (|| -> Result<(Part, String), String> {
                let t1 = *c.tables.get(&1).ok_or("the manifest has no table 1")?;
                let job = Job::parse(&cap.guest(false, "table", t1, JOB_BYTES).ok_or("the job record is not in the capture")?);
                let (off, r) = cap.written(job.buffer()).ok_or("the output buffer is not a written range")?;
                if job.n == 0 || job.base() + job.extent(second_sites) as u64 > r.size {
                    return Err(format!("the job record names a chunk outside the output buffer ({} vertices at {:#x})", job.n, job.base()));
                }
                // Native output counts where it differs from what the capture held before the
                // dispatch; all of that has to lie inside the chunk the job record names.
                let mut changed = 0;
                for id in c.ranges.iter().filter(|r| r.after && r.kind == "buffer").map(|r| r.id) {
                    if let Some(e) = extents.get(cap, &native, id)? {
                        if id != job.buffer() || e.first < job.base() || e.end > job.base() + job.extent(second_sites) as u64 {
                            return Err(format!("the native output differs from the bytes before at {:#x}..{:#x} of buffer {id}, outside the decoded chunk", e.first, e.end));
                        }
                        changed = e.dwords;
                    }
                }
                if changed == 0 {
                    return Err("the native output equals the bytes before the dispatch, so nothing shows it was written".into());
                }
                let bytes = read_at(&native, off + job.base(), job.size()).ok_or("short native output")?;
                let chunk = decode(&job, &bytes)?;
                let emu = cap.guest(true, "buffer", r.addr + job.base(), job.size()).map(|e| stream_diffs(&job, &bytes, &e));
                let program = programs.iter().position(|p| *p == c.hash).unwrap_or_else(|| {
                    programs.push(c.hash.clone());
                    programs.len() - 1
                });
                let v = verdict.get(&c.stem);
                let line = format!(
                    "{}\t{number}\t{}\t{:#x}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{changed}\t{}\t{}\n",
                    c.stem, c.hash, job.palette, job.buffer(), job.base(), job.n, job.stride(), job.second(), job.size(), chunk.pts.len(), chunk.unused, chunk.moved.map_or("-".to_string(), |m| format!("{m:.4}")),
                    v.map_or("unknown".to_string(), |v| format!("{} ({} dwords)", v.0, v.1)),
                    emu.map_or("-".to_string(), |d| format!("{},{},{},{}", d[0], d[1], d[2], d[3])),
                );
                if let (Some(v), Some(d)) = (v, emu) {
                    if (v.0 == "identical") != (d.iter().sum::<usize>() == 0) {
                        println!("{}: replay verdict `{}` but the chunk differs from the emulator's in {} dwords", c.stem, v.0, d.iter().sum::<usize>());
                    }
                }
                chain.insert((number, job.palette), job.prev_palette);
                palettes.push(job.palette);
                native_jobs.insert(t1);
                Ok((Part { stem: c.stem.clone(), program, native: true, character: 0, pts: chunk.pts, unused: chunk.unused, verdict: v.cloned() }, line))
            })();
            match part {
                Ok((p, line)) => {
                    if let Some((status, dwords)) = &p.verdict {
                        frame.judged += 1;
                        frame.identical += (status == "identical") as usize;
                        frame.differing_dwords += dwords;
                    }
                    table += &line;
                    frame.parts.push(p);
                    usable.push(cap);
                }
                Err(e) => println!("{}: not drawn: {e}", c.stem),
            }
        }
        // Other jobs of the frame, found in the captured pages: a record counts when the chunk
        // it names has its header in the emulator's bytes after the frame's last drawn capture
        // and those bytes changed since the frame's first drawn capture, which makes it a chunk
        // the emulator's own dispatches wrote in this frame.
        let mut place: BTreeMap<u32, [f32; 16]> = BTreeMap::new();
        if let (Some(first), Some(last)) = (usable.first(), usable.last()) {
            let native_palettes: BTreeSet<u32> = palettes.iter().copied().collect();
            let addrs: Vec<u64> = pages.keys().copied().collect();
            for page in addrs {
                for t1 in (page..page + 4096).step_by(4) {
                    let Some(rec) = mem_read(&pages, t1, JOB_BYTES) else { continue };
                    let job = Job::parse(&rec);
                    if job.n == 0 || job.n > 4_000_000 || job.output >> 31 != 0 || (job.output >> 26) & 3 != 0 {
                        continue;
                    }
                    let Some((_, r)) = last.written(job.buffer()) else { continue };
                    if job.base() + job.size() as u64 > r.size {
                        continue;
                    }
                    let at = r.addr + job.base();
                    let head = last.guest(true, "buffer", at, 32);
                    if !head.is_some_and(|h| dw(&h, 0) == job.n && dw(&h, 1) == MARKER && (2..8).all(|i| dw(&h, i) == 0)) {
                        continue;
                    }
                    let (Some(after), Some(before)) = (last.guest(true, "buffer", at, job.size()), first.guest(false, "buffer", at, job.size())) else { continue };
                    if after == before {
                        continue;
                    }
                    chain.entry((number, job.palette)).or_insert(job.prev_palette);
                    if let Some(m) = placement(&pages, t1) {
                        place.entry(job.palette).or_insert(m);
                    }
                    if native_jobs.contains(&t1) || !native_palettes.contains(&job.palette) {
                        continue;
                    }
                    if let Ok(chunk) = decode(&job, &after) {
                        palettes.push(job.palette);
                        frame.parts.push(Part { stem: String::new(), program: 0, native: false, character: 0, pts: chunk.pts, unused: chunk.unused, verdict: None });
                    }
                }
            }
        }
        frames.push(frame);
        owner.push(palettes);
        matrices.push(place);
    }
    extents.save();
    let _ = std::fs::write(format!("{OUT_DIR}/parts.tsv"), table);

    // Characters: one per palette chain, lettered in the order their native parts appear.
    let mut ids: BTreeMap<(u64, u32), usize> = BTreeMap::new();
    let mut next = 0;
    for (&(number, palette), &prev) in &chain {
        let id = match number.checked_sub(1).and_then(|n| ids.get(&(n, prev))) {
            Some(&id) => id,
            None => {
                next += 1;
                next - 1
            }
        };
        ids.insert((number, palette), id);
    }
    let mut letters: BTreeMap<usize, usize> = BTreeMap::new();
    for (f, palettes) in frames.iter_mut().zip(&owner) {
        for (p, palette) in f.parts.iter_mut().zip(palettes) {
            let id = ids[&(f.number, *palette)];
            let n = letters.len();
            p.character = *letters.entry(id).or_insert(n);
        }
    }
    for (f, place) in frames.iter_mut().zip(&matrices) {
        for (palette, m) in place {
            if let Some(&c) = ids.get(&(f.number, *palette)).and_then(|id| letters.get(id)) {
                f.place.insert(c, *m);
            }
        }
    }
    let mut characters = Vec::new();
    for c in 0..letters.len() {
        let fit = [true, false].map(|context| {
            let pts = || frames.iter().flat_map(|f| &f.parts).filter(|p| p.character == c && (context || p.native)).flat_map(|p| &p.pts);
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for pt in pts() {
                for k in 0..3 {
                    lo[k] = lo[k].min(pt.p[k]);
                    hi[k] = hi[k].max(pt.p[k]);
                }
            }
            let centre = [0, 1, 2].map(|k| (lo[k] + hi[k]) / 2.0);
            let radius = pts().map(|pt| (pt.p[0] - centre[0]).hypot(pt.p[1] - centre[1])).fold(0.02f32, f32::max);
            Fit { centre, radius, half_height: ((hi[2] - lo[2]) / 2.0).max(0.02) }
        });
        characters.push(Character { label: label(c), fit });
    }
    let slots = frames.iter().map(|f| f.parts.iter().filter(|p| p.native).map(|p| p.character).collect::<BTreeSet<_>>().len()).max().unwrap_or(1).clamp(1, 6);
    let map_reach = frames.iter().flat_map(|f| f.place.values()).map(|m| m[12].abs().max(m[13].abs())).fold(1.0f32, f32::max);
    frames.retain(|f| f.parts.iter().any(|p| p.native));
    if frames.is_empty() {
        return Err(format!("{dir}: no natively written skinning chunk to draw"));
    }
    Ok(Scene { dir: dir.to_string(), frames, programs, characters, slots, map_reach })
}

#[derive(Clone, Copy, PartialEq)]
pub enum View {
    Frame(usize),
    Overview,
}

struct Canvas {
    fb: Vec<u32>,
    depth: Vec<f32>,
}

fn shade(rgb: u32, k: f32) -> u32 {
    let c = |s: u32| (((rgb >> s) & 0xff) as f32 * k).min(255.0) as u32;
    0xFF00_0000 | c(16) << 16 | c(8) << 8 | c(0)
}

impl Canvas {
    fn text(&mut self, x: usize, y: usize, scale: usize, colour: u32, s: &str) {
        font::draw(&mut self.fb, W, x, y, scale, colour, s);
    }
    fn rect(&mut self, x: usize, y: usize, w: usize, h: usize, colour: u32) {
        for yy in y..(y + h).min(H) {
            for xx in x..(x + w).min(W) {
                self.fb[yy * W + xx] = colour;
            }
        }
    }
    fn frame(&mut self, x: usize, y: usize, w: usize, h: usize, colour: u32) {
        self.rect(x, y, w, 1, colour);
        self.rect(x, y + h - 1, w, 1, colour);
        self.rect(x, y, 1, h, colour);
        self.rect(x + w - 1, y, 1, h, colour);
    }

    /// Draws the parts of one character into a box, seen from the front at yaw 0 (the camera on
    /// the character's +y side, z up), turned about the vertical axis and tilted down a little.
    fn character<'a>(&mut self, bx: (usize, usize, usize, usize), parts: impl Iterator<Item = &'a Part> + Clone, fit: &Fit, yaw: f32) -> f32 {
        const TILT: f32 = 0.14;
        let (x0, y0, w, h) = bx;
        let (st, ct) = TILT.sin_cos();
        let scale = (w as f32 * 0.5 / (fit.radius * 1.06)).min(h as f32 * 0.5 / ((fit.half_height * ct + fit.radius * st) * 1.06));
        let (sy, cy) = yaw.sin_cos();
        let (ox, oy) = (x0 as f32 + w as f32 / 2.0, y0 as f32 + h as f32 / 2.0);
        let view = |v: [f32; 3]| -> [f32; 3] {
            let (xr, yr) = (v[0] * cy - v[1] * sy, v[0] * sy + v[1] * cy);
            [-xr, v[2] * ct - yr * st, v[2] * st + yr * ct]
        };
        let light = [-0.36f32, 0.46, 0.81];
        // The emulator's parts first and without a depth test, so native points always show.
        for native in [false, true] {
            for part in parts.clone().filter(|p| p.native == native) {
                for pt in &part.pts {
                    let v = view([pt.p[0] - fit.centre[0], pt.p[1] - fit.centre[1], pt.p[2] - fit.centre[2]]);
                    let (px, py) = (ox + v[0] * scale, oy - v[1] * scale);
                    if px < x0 as f32 || py < y0 as f32 || px >= (x0 + w - 1) as f32 || py >= (y0 + h - 1) as f32 {
                        continue;
                    }
                    let (px, py) = (px as usize, py as usize);
                    // Nearer points brighter; points with a normal are lit from the upper left.
                    let near = 0.8 + 0.2 * (v[2] / fit.radius.max(1e-3)).clamp(-1.0, 1.0);
                    if !native {
                        let i = py * W + px;
                        if self.depth[i] == f32::MIN {
                            self.fb[i] = shade(CONTEXT, near);
                        }
                        continue;
                    }
                    let lit = if pt.n == [0.0; 3] {
                        0.85
                    } else {
                        let n = view(pt.n);
                        0.5 + 0.6 * (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).max(0.0)
                    };
                    let colour = shade(COLOURS[part.program % COLOURS.len()], near * lit);
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let i = (py + dy) * W + px + dx;
                        if v[2] > self.depth[i] {
                            self.depth[i] = v[2];
                            self.fb[i] = colour;
                        }
                    }
                }
            }
        }
        scale
    }

    /// A horizontal bar of a round length in the data's units.
    fn scale_bar(&mut self, x: usize, y: usize, scale: f32, room: usize) {
        let Some(len) = [50.0f32, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01].into_iter().find(|l| l * scale <= room as f32) else { return };
        let px = (len * scale) as usize;
        self.rect(x, y + 3, px, 1, FAINT);
        self.rect(x, y, 1, 7, FAINT);
        self.rect(x + px, y, 1, 7, FAINT);
        self.text(x + px + 6, y, 1, FAINT, &format!("{len}"));
    }
}

fn counts<'a>(parts: impl Iterator<Item = &'a Part>) -> (usize, usize, usize) {
    parts.fold((0, 0, 0), |a, p| (a.0 + 1, a.1 + p.pts.len(), a.2 + p.unused))
}

impl Scene {
    pub fn frames(&self) -> usize {
        self.frames.len()
    }

    fn legend(&self, cv: &mut Canvas, x: usize, mut y: usize, parts: &[&Part], context: bool) {
        cv.text(x, y, 1, DIM, "PROGRAM           PARTS  VERTICES DRAWN");
        y += 12;
        for (i, hash) in self.programs.iter().enumerate() {
            let (n, v, _) = counts(parts.iter().copied().filter(|p| p.native && p.program == i));
            cv.rect(x, y, 8, 8, 0xFF00_0000 | COLOURS[i % COLOURS.len()]);
            cv.text(x + 14, y, 1, if n != 0 { WHITE } else { FAINT }, &format!("{hash} {n:2}  {:>8}", num(v)));
            y += 12;
        }
        if context {
            let (n, v, _) = counts(parts.iter().copied().filter(|p| !p.native));
            cv.rect(x, y, 8, 8, 0xFF00_0000 | CONTEXT);
            cv.text(x + 14, y, 1, DIM, &format!("EMULATOR'S PARTS {n:3} {:>9}", num(v)));
            cv.text(x + 14, y + 12, 1, FAINT, "(NOT NATIVE OUTPUT)");
        }
    }

    /// The frame's replayed dispatches, one line each.
    fn dispatches(&self, cv: &mut Canvas, x: usize, mut y: usize, parts: &[&Part]) {
        cv.text(x, y, 1, DIM, "DISPATCH    CHAR. VERTICES  REPLAY VS EMULATOR");
        for p in parts.iter().filter(|p| p.native).take(10) {
            y += 11;
            let verdict = match &p.verdict {
                Some((status, 0)) => status.to_uppercase(),
                Some((status, n)) => format!("{} ({n} DWORDS)", status.to_uppercase()),
                None => "NO VERDICT".to_string(),
            };
            let stem: String = p.stem.chars().take(11).collect();
            cv.rect(x, y, 3, 7, 0xFF00_0000 | COLOURS[p.program % COLOURS.len()]);
            cv.text(x + 6, y, 1, WHITE, &format!("{stem} {:<2} {:>7}  {verdict}", self.characters[p.character].label, num(p.pts.len())));
        }
    }

    /// Where the characters stand, from above: the translation row of each model matrix.
    fn map(&self, cv: &mut Canvas, bx: (usize, usize, usize), frame: &Frame) {
        let (x0, y0, size) = bx;
        cv.frame(x0, y0, size, size, FAINT);
        let half = size as f32 / 2.0;
        let scale = (half - 14.0) / self.map_reach;
        let (ox, oy) = (x0 as f32 + half, y0 as f32 + half);
        cv.rect(ox as usize - 3, oy as usize, 7, 1, FAINT);
        cv.rect(ox as usize, oy as usize - 3, 1, 7, FAINT);
        cv.text(x0 + 6, y0 + 6, 1, DIM, "MAP FROM ABOVE: MODEL MATRIX TRANSLATIONS");
        cv.text(x0 + 6, y0 + 17, 1, FAINT, "+ IS THE MATRICES' ORIGIN, X RIGHT, Y UP");
        cv.scale_bar(x0 + 6, y0 + size - 14, scale, size / 3);
        let shown: BTreeSet<usize> = frame.parts.iter().filter(|p| p.native).map(|p| p.character).collect();
        for c in shown {
            match frame.place.get(&c) {
                Some(m) => {
                    let (px, py) = ((ox + m[12] * scale) as usize, (oy - m[13] * scale) as usize);
                    cv.rect(px - 1, py - 1, 3, 3, WHITE);
                    cv.text(px + 4, py - 3, 1, WHITE, &self.characters[c].label);
                }
                None => {}
            }
        }
    }

    fn notes(&self, cv: &mut Canvas, context: bool, unused: usize) {
        let mut y = H - 62;
        let mut line = |s: &str| {
            cv.text(8, y, 1, DIM, s);
            y += 11;
        };
        line("COLOURED POINTS: THE POSITION STREAM OF THE CHUNKS THE NATIVE REPLAY WROTE (OUT/REPLAY/<STEM>.NATIVE.BIN), ONE COLOUR PER PROGRAM. A CHUNK COUNTS AS NATIVE WHERE THOSE BYTES DIFFER FROM THE CAPTURE'S");
        line(&format!("BYTES BEFORE THE DISPATCH. LIT BY THE NORMAL OF THE CHUNK'S TANGENT FRAMES WHERE IT HAS THEM. {} VERTICES THE PROGRAMS STORED AS UNUSED (ALL BITS SET) ARE NOT DRAWN.", num(unused)));
        if context {
            line("GREY POINTS ARE NOT NATIVE OUTPUT: OTHER PARTS OF THE SAME CHARACTERS, WRITTEN BY THE EMULATOR'S OWN DISPATCHES BETWEEN THE FRAME'S FIRST AND LAST DRAWN CAPTURE (BYTES OF THE CAPTURE).");
        }
        line("THE PARTS OF A CHARACTER ARE DRAWN AS WRITTEN, IN THE CHARACTER'S OWN SKINNING SPACE (THEY SHARE ONE BONE PALETTE). EACH BOX HAS ITS OWN SCALE; THE BAR IS IN THE DATA'S UNITS. A CHARACTER KEEPS ITS");
        line("LETTER WHILE ITS PALETTE LINKS TO THE PREVIOUS FRAME'S; THE MAP USES THE MODEL MATRIX OF THE JOB'S CONSTANT BLOCK, WHICH THESE PROGRAMS DO NOT READ. CHARACTERS WITHOUT ONE IN THE CAPTURE ARE NOT ON IT.");
    }

    pub fn render(&self, view: View, yaw: f32, context: bool) -> Vec<u32> {
        let mut cv = Canvas { fb: vec![BACKGROUND; W * H], depth: vec![f32::MIN; W * H] };
        cv.text(8, 8, 2, WHITE, "GTA VI CHARACTER SKINNING: THE PS5'S COMPUTE CODE RUN NATIVELY ON THE AMD IGPU");
        let shown = |p: &&Part| context || p.native;
        let verdict = |judged: usize, identical: usize, dwords: u64, all: usize| {
            let mut s = format!("{identical} OF {judged} OF THESE DISPATCHES ARE BIT-IDENTICAL TO THE EMULATOR'S RESULT");
            if judged != identical {
                s += &format!("; THE REST ({}) DIFFER IN {dwords} DWORDS IN ALL", judged - identical);
            }
            if judged != all {
                s += &format!(" ({} WITHOUT A REPLAY VERDICT)", all - judged);
            }
            s
        };
        match view {
            View::Frame(i) => {
                let f = &self.frames[i];
                let parts: Vec<&Part> = f.parts.iter().filter(shown).collect();
                let (n, v, unused) = counts(parts.iter().copied().filter(|p| p.native));
                let chars: Vec<usize> = parts.iter().filter(|p| p.native).map(|p| p.character).collect::<BTreeSet<_>>().into_iter().collect();
                cv.text(8, 30, 2, WHITE, &format!(
                    "GAME FRAME {} ({} OF {}): {n} NATIVE PARTS OF {} CHARACTERS, {} VERTICES",
                    f.number, i + 1, self.frames.len(), chars.len(), num(v)
                ));
                cv.text(8, 52, 1, DIM, &format!("ONE PART = ONE REPLAYED DISPATCH. {}.", verdict(f.judged, f.identical, f.differing_dwords, n)));
                let slot = 960 / self.slots;
                for (k, &c) in chars.iter().take(self.slots).enumerate() {
                    let x0 = 8 + k * slot;
                    let mine = parts.iter().copied().filter(|p| p.character == c);
                    let (pn, pv, _) = counts(mine.clone().filter(|p| p.native));
                    let (en, _, _) = counts(mine.clone().filter(|p| !p.native));
                    cv.text(x0, 70, 2, WHITE, &format!("CHARACTER {}", self.characters[c].label));
                    cv.text(x0, 88, 1, DIM, &format!("{pn} NATIVE PARTS, {} VERTICES", num(pv)));
                    if context {
                        cv.text(x0, 99, 1, FAINT, &format!("+ {en} PARTS FROM THE EMULATOR (GREY)"));
                    }
                    let scale = cv.character((x0, 112, slot - 12, 520), mine, &self.characters[c].fit[!context as usize], yaw);
                    cv.scale_bar(x0, 636, scale, slot / 2);
                }
                if chars.len() > self.slots {
                    cv.text(8, 636, 1, DIM, &format!("{} MORE CHARACTERS NOT SHOWN", chars.len() - self.slots));
                }
                self.map(&mut cv, (980, 70, 292), f);
                self.legend(&mut cv, 980, 376, &parts, context);
                self.dispatches(&mut cv, 980, 520, &parts);
                self.notes(&mut cv, context, unused);
            }
            View::Overview => {
                // A character's native parts of every frame; the emulator's parts only of the
                // first frame it has a native part in.
                let first_seen = |c: usize| self.frames.iter().position(|f| f.parts.iter().any(|p| p.native && p.character == c));
                let parts: Vec<&Part> = self
                    .frames
                    .iter()
                    .enumerate()
                    .flat_map(|(i, f)| f.parts.iter().filter(move |p| p.native || (context && first_seen(p.character) == Some(i))))
                    .collect();
                let (n, v, unused) = counts(parts.iter().copied().filter(|p| p.native));
                let (first, last) = (self.frames[0].number, self.frames[self.frames.len() - 1].number);
                cv.text(8, 30, 2, WHITE, &format!(
                    "ALL {} CAPTURED FRAMES ({first}-{last}): {n} NATIVE PARTS OF {} CHARACTERS, {} VERTICES",
                    self.frames.len(), self.characters.len(), num(v)
                ));
                let judged: usize = self.frames.iter().map(|f| f.judged).sum();
                let identical: usize = self.frames.iter().map(|f| f.identical).sum();
                let dwords: u64 = self.frames.iter().map(|f| f.differing_dwords).sum();
                cv.text(8, 52, 1, DIM, &format!(
                    "EVERY NATIVELY WRITTEN PART, EACH IN THE POSE OF ITS OWN FRAME, GROUPED BY CHARACTER. {}.", verdict(judged, identical, dwords, n)
                ));
                let count = self.characters.len();
                let rows = if count <= 6 { 1 } else if count <= 16 { 2 } else { 3 };
                let cols = count.div_ceil(rows).max(1);
                let (cw, ch) = (1000 / cols, 560 / rows);
                for c in 0..count {
                    let (x0, y0) = (8 + (c % cols) * cw, 70 + (c / cols) * ch);
                    let mine = parts.iter().copied().filter(|p| p.character == c);
                    let (pn, pv, _) = counts(mine.clone().filter(|p| p.native));
                    let seen: Vec<u64> = self.frames.iter().filter(|f| f.parts.iter().any(|p| p.native && p.character == c)).map(|f| f.number).collect();
                    cv.text(x0, y0, 2, WHITE, &self.characters[c].label);
                    cv.text(x0 + 30, y0, 1, DIM, &format!("{pn} PARTS"));
                    cv.text(x0 + 30, y0 + 10, 1, DIM, &format!("{} VERT.", num(pv)));
                    let span = if seen.len() == 1 { format!("FRAME {}", seen[0]) } else { format!("{} FRAMES FROM {}", seen.len(), seen[0]) };
                    cv.text(x0, y0 + 22, 1, FAINT, &span);
                    let scale = cv.character((x0, y0 + 34, cw - 10, ch - 52), mine, &self.characters[c].fit[!context as usize], yaw);
                    cv.scale_bar(x0, y0 + ch - 14, scale, cw / 2);
                }
                self.legend(&mut cv, 1020, 76, &parts, context);
                let mut y = H - 66;
                for s in [
                    "COLOURED POINTS: THE POSITION STREAM OF THE CHUNKS THE NATIVE REPLAY WROTE (OUT/REPLAY/<STEM>.NATIVE.BIN), ONE COLOUR PER PROGRAM.",
                    if context {
                        "GREY POINTS ARE NOT NATIVE OUTPUT: THE PARTS THE EMULATOR'S OWN DISPATCHES WROTE FOR THE CHARACTER IN THE FIRST FRAME IT APPEARS IN HERE (BYTES OF THE CAPTURE)."
                    } else {
                        "NOTHING FROM THE EMULATOR IS DRAWN HERE."
                    },
                    &format!("{} VERTICES THE PROGRAMS STORED AS UNUSED (ALL BITS SET) ARE NOT DRAWN. EACH BOX HAS ITS OWN SCALE; THE BAR IS IN THE DATA'S UNITS (THE CHARACTER'S OWN SKINNING SPACE).", num(unused)),
                    "A CHARACTER KEEPS ITS LETTER WHILE ITS BONE PALETTE LINKS TO THE PREVIOUS FRAME'S; WHERE THE CAPTURE DOES NOT HOLD THAT LINK THE SAME PERSON GETS A NEW LETTER.",
                    "ONLY THE DISPATCHES THE CAPTURE HOLDS WERE REPLAYED (ONE PER PROGRAM AND FRAME), SO EVERY CHARACTER IS A SUBSET OF ITS PARTS.",
                ] {
                    cv.text(8, y, 1, DIM, s);
                    y += 11;
                }
            }
        }
        cv.fb
    }

    fn summary(&self) {
        let (n, v, unused) = counts(self.frames.iter().flat_map(|f| &f.parts).filter(|p| p.native));
        let (en, ev, _) = counts(self.frames.iter().flat_map(|f| &f.parts).filter(|p| !p.native));
        println!("{}: {n} native parts of {} characters in {} frames, {} vertices drawn, {} stored as unused", self.dir, self.characters.len(), self.frames.len(), num(v), num(unused));
        println!("emulator-written parts of the same characters (context): {en} with {} vertices", num(ev));
        for f in &self.frames {
            let (n, v, _) = counts(f.parts.iter().filter(|p| p.native));
            let chars: BTreeSet<&str> = f.parts.iter().filter(|p| p.native).map(|p| self.characters[p.character].label.as_str()).collect();
            let placed = f.parts.iter().filter(|p| p.native).map(|p| p.character).collect::<BTreeSet<_>>().iter().filter(|c| f.place.contains_key(c)).count();
            println!(
                "  frame {}: {n} native parts, {} vertices, characters {}; {} of {} bit-identical to the emulator; model matrix found for {placed} of {}",
                f.number, num(v), chars.iter().copied().collect::<Vec<_>>().join(" "), f.identical, f.judged, chars.len()
            );
            for p in f.parts.iter().filter(|p| p.native) {
                println!("    {} character {} {:6} vertices, {} unused", p.stem, self.characters[p.character].label, p.pts.len(), p.unused);
            }
        }
    }
}

fn write_ppm(path: &str, fb: &[u32]) -> Result<(), String> {
    let mut ppm = format!("P6 {W} {H} 255\n").into_bytes();
    for px in fb {
        ppm.extend_from_slice(&[(px >> 16) as u8, (px >> 8) as u8, *px as u8]);
    }
    std::fs::write(path, ppm).map_err(|e| format!("{path}: {e}"))
}

/// The still pictures and the frames of the animation, as PPM; tools/skin_view_png.py turns
/// them into PNG and GIF.
fn write_images(s: &Scene, context: bool) -> Result<(), String> {
    const STILL_YAW: f32 = 0.5;
    const STEPS: usize = 6;
    for (i, f) in s.frames.iter().enumerate() {
        write_ppm(&format!("{OUT_DIR}/frame_{}.ppm", f.number), &s.render(View::Frame(i), STILL_YAW, context))?;
    }
    write_ppm(&format!("{OUT_DIR}/all_frames.ppm"), &s.render(View::Overview, STILL_YAW, context))?;
    // One full turn of the camera over the game frames, then the overview for another quarter.
    let turn = s.frames.len() * STEPS;
    for g in 0..turn + 2 * STEPS {
        let view = if g < turn { View::Frame(g / STEPS) } else { View::Overview };
        let yaw = STILL_YAW + g as f32 * std::f32::consts::TAU / turn as f32;
        write_ppm(&format!("{OUT_DIR}/anim_{g:03}.ppm"), &s.render(view, yaw, context))?;
    }
    let script = ["tools/skin_view_png.py".to_string()]
        .into_iter()
        .chain(std::env::current_exe().ok().and_then(|e| Some(e.parent()?.parent()?.parent()?.join("tools/skin_view_png.py").to_str()?.to_string())))
        .find(|p| std::path::Path::new(p).exists())
        .ok_or("tools/skin_view_png.py not found; the pictures are left as PPM")?;
    let done = std::process::Command::new("python3").args([script.as_str(), OUT_DIR]).status().map_err(|e| e.to_string())?;
    if !done.success() {
        return Err(format!("python3 {script} {OUT_DIR} failed; the pictures are left as PPM"));
    }
    Ok(())
}

/// Plays the frames in a loop in a software-surface window, the camera turning.
fn window(s: &Scene, mut context: bool, max_seconds: u64) -> Result<(), String> {
    use demo::*;
    const HOLD: f32 = 0.75;
    let title = CString::new("amd-direct: natively skinned GTA VI characters (Esc quits, Space holds the frame, arrows step, C toggles the emulator's parts)").unwrap();
    let win = unsafe {
        // Software window surface: SDL draws nothing with a GPU itself.
        std::env::set_var("SDL_FRAMEBUFFER_ACCELERATION", "0");
        if SDL_Init(0x20) != 0 {
            return Err(format!("SDL_Init: {:?}", std::ffi::CStr::from_ptr(SDL_GetError())));
        }
        SDL_CreateWindow(title.as_ptr(), CENTERED, CENTERED, W as c_int, H as c_int, 0x4)
    };
    if win.is_null() {
        return Err("SDL_CreateWindow failed".into());
    }
    // The frames in turn, then the overview for four holds.
    let steps = s.frames() + 4;
    let start = Instant::now();
    let (mut step, mut held, mut since) = (0usize, false, Instant::now());
    let mut event = [0u8; 64];
    'main: loop {
        while unsafe { SDL_PollEvent(&mut event) } != 0 {
            let ty = u32::from_le_bytes(event[0..4].try_into().unwrap());
            let sym = i32::from_le_bytes(event[20..24].try_into().unwrap());
            if ty == 0x100 || (ty == 0x300 && (sym == 27 || sym == 'q' as i32)) {
                break 'main;
            }
            if ty == 0x300 {
                match sym {
                    32 => held = !held,
                    0x4000_004F => (step, held) = ((step + 1) % steps, true),
                    0x4000_0050 => (step, held) = ((step + steps - 1) % steps, true),
                    99 => context = !context,
                    _ => {}
                }
                since = Instant::now();
            }
        }
        if start.elapsed() > Duration::from_secs(max_seconds) {
            break;
        }
        if !held && since.elapsed().as_secs_f32() > HOLD {
            step = (step + 1) % steps;
            since = Instant::now();
        }
        let view = if step < s.frames() { View::Frame(step) } else { View::Overview };
        let img = s.render(view, 0.5 + start.elapsed().as_secs_f32() * 0.5, context);
        unsafe {
            let surface = SDL_GetWindowSurface(win);
            if surface.is_null() {
                break;
            }
            let (sw, sh, pitch) = ((*surface).w as usize, (*surface).h as usize, (*surface).pitch as usize);
            let dst = (*surface).pixels as *mut u8;
            for y in 0..H.min(sh) {
                std::ptr::copy_nonoverlapping(img[y * W..].as_ptr() as *const u8, dst.add(y * pitch), W.min(sw) * 4);
            }
            SDL_UpdateWindowSurface(win);
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    unsafe {
        SDL_DestroyWindow(win);
        SDL_Quit();
    }
    Ok(())
}

/// `skin-view <capture dir> [--window] [--seconds N] [--no-context]`
pub fn cmd(args: &[String]) -> Result<(), String> {
    let dir = args.get(2).filter(|a| !a.starts_with("--")).ok_or("usage: skin-view <capture dir> [--window] [--seconds N] [--no-context]")?;
    let flag = |f: &str| args.iter().any(|a| a == f);
    let context = !flag("--no-context");
    let scene = load(dir)?;
    scene.summary();
    if flag("--window") {
        let seconds = args.iter().position(|a| a == "--seconds").and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(600);
        return window(&scene, context, seconds);
    }
    write_images(&scene, context)?;
    println!("pictures in {OUT_DIR}: frame_<game frame>.png, all_frames.png, skin.gif; decoded chunks in {OUT_DIR}/parts.tsv");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(output: u32, n: u32) -> Job {
        Job { n, output, palette: 0, prev_palette: 0 }
    }

    /// Output words and vertex counts of dispatches in out/capture/skin1, with the extent of
    /// the bytes their native replay changed.
    #[test]
    fn job_record_names_the_chunk() {
        // 000003_1e78cde03ccbe58d: packed positions and the second stream, 0x871fe0..0x8731e4.
        let j = job(0x4108_71fe, 229);
        assert_eq!((j.buffer(), j.base(), j.stride(), j.second(), j.size()), (1, 0x871fe0, 8, 12, 0x1204));
        // 000001_330912b3cbbafa3f: float positions.
        let j = job(0x6107_b5b4, 4);
        assert_eq!((j.base(), j.stride(), j.second(), j.size()), (0x7b5b40, 12, 16, 144));
        // 000000_21b8328405933e17: positions only, 0x841890..0x843608.
        let j = job(0x0108_4189, 939);
        assert_eq!((j.second(), j.size(), j.extent(false), j.extent(true)), (0, 0x1d78, 0x1d78, 0x1d78 + 12));
        // 000048_37d22444fcd4979e writes the other buffer.
        assert_eq!(job(0x4001_75f0, 90).buffer(), 0);
    }

    #[test]
    fn positions_unpack_as_the_programs_pack_them() {
        for p in [[0.0f32, 0.0, 0.0], [0.306, -0.162, -0.971], [-2.99, 2.99, 1.5]] {
            let x = (p[0] * 2796202.5 + 8388607.5) as u32;
            let y = (p[1] * 2796202.5 + 8388607.5) as u32;
            let z = (p[2] * 10922.5 + 32767.5) as u32;
            let (a, b) = (x << 8 | (y & 0xff), (y >> 8) | z << 16);
            let rec: Vec<u8> = [a, b].iter().flat_map(|d| d.to_le_bytes()).collect();
            let q = position(&rec).unwrap();
            assert!((q[0] - p[0]).abs() < 1e-6 && (q[1] - p[1]).abs() < 1e-6 && (q[2] - p[2]).abs() < 1e-4, "{p:?} {q:?}");
            let c = |v: f32| ((v / 6.0 + 0.5) * 1023.0 + 0.5) as u32;
            let d = 0x8000_0000 | c(p[0]) | c(p[1]) << 10 | c(p[2]) << 20;
            let q = position(&d.to_le_bytes()).unwrap();
            assert!((0..3).all(|k| (q[k] - p[k]).abs() < 0.004), "{p:?} {q:?}");
        }
        assert!(position(&[0xff; 8]).is_none() && position(&[0xff; 4]).is_none() && position(&[0xff; 12]).is_none());
        let floats: Vec<u8> = [1.5f32, -2.0, 0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(position(&floats), Some([1.5, -2.0, 0.25]));
    }

    #[test]
    fn normals_unpack_as_the_programs_pack_them() {
        for n in [[0.0f32, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, 0.0, 0.8], [-0.48, 0.6, -0.64], [0.0, -1.0, 0.0]] {
            // Octahedral: scale to |x| + |y| + |z| = 1, fold the lower half outwards.
            let s = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs());
            let t = (-n[2] * s).clamp(0.0, 1.0);
            let fold = |v: f32| v * s + if v >= 0.0 { t } else { -t };
            let ten = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
            let eight = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
            let m = normal(0x8000_0000 | ten(fold(n[0])) | ten(fold(n[1])) << 10);
            assert!((0..3).all(|k| (m[k] - n[k]).abs() < 0.01), "{n:?} {m:?}");
            let m = normal(eight(fold(n[0])) | eight(fold(n[1])) << 8);
            assert!((0..3).all(|k| (m[k] - n[k]).abs() < 0.03), "{n:?} {m:?}");
        }
    }

    #[test]
    fn chunk_decodes() {
        // Three vertices, packed positions with the second stream; the middle one is unused.
        let j = job(0x4000_0000, 3);
        let mut b = vec![0u8; j.size()];
        b[..8].copy_from_slice(&[3, 0, 0, 0, 0xef, 0xbe, 0xad, 0xde]);
        let centre = [0x7fff_ffffu32, 0x7fff_7fff];
        for i in [0, 2] {
            b[32 + i * 8..][..8].copy_from_slice(&centre.map(|d| d.to_le_bytes()).concat());
            b[32 + 24 + i * 12..][..4].copy_from_slice(&0x8007_fdffu32.to_le_bytes());
            b[32 + 24 + i * 12 + 4..][..8].copy_from_slice(&centre.map(|d| d.to_le_bytes()).concat());
        }
        b[40..48].fill(0xff);
        let c = decode(&j, &b).unwrap();
        assert_eq!((c.pts.len(), c.unused, c.moved), (2, 1, Some(0.0)));
        assert!(c.pts[0].p.iter().all(|v| v.abs() < 1e-6) && (c.pts[0].n[2] - 1.0).abs() < 0.01, "{:?} {:?}", c.pts[0].p, c.pts[0].n);
        assert_eq!(stream_diffs(&j, &b, &b), [0; 4]);
        let mut other = b.clone();
        (other[0], other[32], other[56], other[60]) = (4, 1, 1, 1);
        assert_eq!(stream_diffs(&j, &b, &other), [1; 4]);
        b[4] = 0;
        assert!(decode(&j, &b).is_err());
    }
}
