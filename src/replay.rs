//! Replays compute dispatches captured from the emulator (docs/dispatch-capture.md) natively on
//! the iGPU: the captured guest memory is mapped at its own guest addresses, the PS5 program is
//! lowered for RDNA 2 and dispatched with the captured registers, and every buffer the program
//! wrote is compared with what the emulator's Vulkan path produced for the same dispatch.

use crate::amdgpu::{Buffer, Device, Sparse, Wait, DOMAIN_GTT};
use crate::pm4;
use std::collections::BTreeMap;
use std::time::Duration;

const PAGE: u64 = 4096;
/// The backend's own buffers (code, command stream) live here, above any guest address.
const OWN_VA: u64 = 0x7e00_0000_0000;
/// Guest GPU addresses live in this stretch, kept sparse so that a guest access to memory the
/// capture does not contain reads zero instead of hanging the queue.
pub const GUEST_START: u64 = 0x40_0000;
pub const GUEST_SIZE: u64 = (64 << 40) - GUEST_START;

#[derive(Clone, Debug)]
pub struct Range {
    pub after: bool,
    pub kind: String,
    pub id: u32,
    pub addr: u64,
    pub size: u64,
    pub status: String,
    pub offset: u64,
}

/// The manifest format this reader understands (`kdcap`), and the range kinds it can place in
/// guest memory. Every `before` range is copied to its guest address as it is, so a range whose
/// bytes are not what the GPU addresses there (an image in another layout) must not be loaded.
pub const KDCAP: u64 = 1;
const RANGE_KINDS: [&str; 3] = ["table", "buffer", "args"];

#[derive(Debug, Default)]
pub struct Capture {
    pub stem: String,
    pub version: u64,
    pub seq: u64,
    pub frame: u64,
    pub hash: String,
    pub indirect: bool,
    pub initiator: u32,
    pub dims: [u32; 3],
    pub num_thread: [u32; 3],
    pub wave_size: u32,
    pub user_sgprs: u32,
    pub user_data: Vec<u32>,
    pub tgid_en: [bool; 3],
    pub tg_size_en: bool,
    pub tidig_comp_cnt: u32,
    pub lds_size_dwords: u32,
    pub scratch_en: bool,
    pub float_mode: u32,
    pub vgprs: u32,
    /// COMPUTE_PGM_RSRC1 DX10_CLAMP and IEEE_MODE as the game set them, when the capture has them.
    pub dx10_clamp: Option<bool>,
    pub ieee_mode: Option<bool>,
    /// The four V# dwords per buffer id, when the capture has them.
    pub vsharp: BTreeMap<u32, [u32; 4]>,
    /// Buffers the emulator backs with a GPU image: its guest memory copy is not what its run
    /// read or wrote, so its bytes cannot be compared.
    pub image_backed: Vec<u32>,
    /// Per written buffer id: whether the emulator's renderer had marked it written by the GPU
    /// when its result was read (false: the "after" bytes are not this dispatch's output).
    pub kyty_wrote: BTreeMap<u32, bool>,
    pub ranges: Vec<Range>,
    pub blob: Vec<u8>,
    pub complete: bool,
}

fn num(s: &str) -> Result<u64, String> {
    let r = match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16),
        None => s.parse(),
    };
    r.map_err(|_| format!("bad number {s}"))
}

impl Capture {
    pub fn load(dir: &str, stem: &str) -> Result<Capture, String> {
        let text = std::fs::read_to_string(format!("{dir}/{stem}.txt")).map_err(|e| e.to_string())?;
        let mut c = Capture { stem: stem.to_string(), ..Default::default() };
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let Some((&key, v)) = f.split_first() else { continue };
            let n = |i: usize| -> Result<u64, String> { num(v.get(i).ok_or(format!("{key}: missing value"))?) };
            let three = || -> Result<[u32; 3], String> { Ok([n(0)? as u32, n(1)? as u32, n(2)? as u32]) };
            match key {
                "kdcap" => c.version = n(0)?,
                "seq" => c.seq = n(0)?,
                "frame" => c.frame = n(0)?,
                "hash" => c.hash = v.first().ok_or("hash")?.to_string(),
                "kind" => c.indirect = v.first() == Some(&"indirect"),
                "initiator" => c.initiator = n(0)? as u32,
                "dims" => c.dims = three()?,
                "num_thread" => c.num_thread = three()?,
                "wave_size" => c.wave_size = n(0)? as u32,
                "user_sgprs" => c.user_sgprs = n(0)? as u32,
                "user_data" => c.user_data = v.iter().map(|s| num(s).map(|x| x as u32)).collect::<Result<_, _>>()?,
                "tgid_en" => c.tgid_en = three()?.map(|x| x != 0),
                "tg_size_en" => c.tg_size_en = n(0)? != 0,
                "tidig_comp_cnt" => c.tidig_comp_cnt = n(0)? as u32,
                "lds_size_dwords" => c.lds_size_dwords = n(0)? as u32,
                "scratch_en" => c.scratch_en = n(0)? != 0,
                "float_mode" => c.float_mode = n(0)? as u32,
                "vgprs" => c.vgprs = n(0)? as u32,
                "dx10_clamp" => c.dx10_clamp = Some(n(0)? != 0),
                "ieee_mode" => c.ieee_mode = Some(n(0)? != 0),
                "range" => {
                    if v.len() < 7 {
                        return Err(format!("short range line: {line}"));
                    }
                    c.ranges.push(Range {
                        after: v[0] == "after",
                        kind: v[1].to_string(),
                        id: n(2)? as u32,
                        addr: n(3)?,
                        size: n(4)?,
                        status: v[5].to_string(),
                        offset: n(6)?,
                    });
                }
                "vsharp" => {
                    c.vsharp.insert(n(0)? as u32, [n(1)? as u32, n(2)? as u32, n(3)? as u32, n(4)? as u32]);
                }
                "kyty_image" => c.image_backed.push(n(0)? as u32),
                "kyty_wrote" => {
                    c.kyty_wrote.insert(n(0)? as u32, n(1)? != 0);
                }
                "end" => c.complete = true,
                _ => {} // extra keys are informational
            }
        }
        c.blob = std::fs::read(format!("{dir}/{stem}.bin")).unwrap_or_default();
        Ok(c)
    }

    fn bytes(&self, r: &Range) -> Result<&[u8], String> {
        self.blob.get(r.offset as usize..(r.offset + r.size) as usize).ok_or_else(|| format!("blob too short for range at {:#x}", r.addr))
    }

    /// Why this capture cannot be replayed, if so.
    pub fn unusable(&self) -> Option<String> {
        if !self.complete {
            return Some("manifest incomplete".into());
        }
        if self.version > KDCAP {
            return Some(format!("manifest format {} (this reader knows {KDCAP})", self.version));
        }
        if let Some(r) = self.ranges.iter().find(|r| !RANGE_KINDS.contains(&r.kind.as_str())) {
            return Some(format!("range kind {} is not known to this reader", r.kind));
        }
        if self.scratch_en {
            return Some("uses scratch memory".into());
        }
        if let Some(r) = self.ranges.iter().find(|r| r.status != "ok") {
            return Some(format!("{} {} {} is {}", if r.after { "after" } else { "before" }, r.kind, r.id, r.status));
        }
        if self.dims.iter().any(|&d| d == 0) {
            return Some("zero-sized dispatch".into());
        }
        None
    }
}

pub fn list(dir: &str) -> Result<Vec<String>, String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(|e| {
            let n = e.ok()?.file_name().into_string().ok()?;
            let stem = n.strip_suffix(".txt")?;
            (stem.len() > 7 && stem.as_bytes()[6] == b'_' && stem[..6].bytes().all(|b| b.is_ascii_digit())).then(|| stem.to_string())
        })
        .collect();
    v.sort();
    Ok(v)
}

/// Guest memory as captured: 4 KiB pages keyed by guest address.
fn pages(c: &Capture) -> Result<BTreeMap<u64, Vec<u8>>, String> {
    let mut pages: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    // Buffers first, tables last: a table page is the more exact copy where both cover a page.
    let mut order: Vec<&Range> = c.ranges.iter().filter(|r| !r.after).collect();
    order.sort_by_key(|r| r.kind == "table");
    for r in order {
        let data = c.bytes(r)?;
        let mut done = 0u64;
        while done < r.size {
            let a = r.addr + done;
            let page = a & !(PAGE - 1);
            let n = (PAGE - (a - page)).min(r.size - done);
            let p = pages.entry(page).or_insert_with(|| vec![0; PAGE as usize]);
            p[(a - page) as usize..(a - page + n) as usize].copy_from_slice(&data[done as usize..(done + n) as usize]);
            done += n;
        }
    }
    // Written buffers must exist even where nothing was read before.
    for r in c.ranges.iter().filter(|r| r.after) {
        let mut page = r.addr & !(PAGE - 1);
        while page < r.addr + r.size {
            pages.entry(page).or_insert_with(|| vec![0; PAGE as usize]);
            page += PAGE;
        }
    }
    Ok(pages)
}

pub struct Options {
    /// Fail (non-zero exit) unless every replayed dispatch is bit-identical.
    pub exact: bool,
    pub ieee: bool,
    pub dx10_clamp: bool,
    pub timeout: Duration,
}

pub struct Outcome {
    pub time: Duration,
    /// Per written range: (range, bytes the native run produced).
    pub native: Vec<(Range, Vec<u8>)>,
}

/// Runs one captured dispatch natively.
pub fn replay<'d>(dev: &'d Device, space: &Sparse<'d>, c: &Capture, o: &Options) -> Result<Outcome, String> {
    let ps5: Vec<u32> = std::fs::read(format!("out/cs/{}.bin", c.hash))
        .map_err(|e| format!("out/cs/{}.bin: {e}", c.hash))?
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let low = crate::isa::rdna2::lower(&ps5)?;

    // Guest memory at guest addresses: one buffer per run of consecutive pages.
    let pages = pages(c)?;
    let mut runs: Vec<(u64, u64)> = Vec::new(); // (start, length)
    for &p in pages.keys() {
        match runs.last_mut() {
            Some((s, l)) if *s + *l == p => *l += PAGE,
            _ => runs.push((p, PAGE)),
        }
    }
    let mut guest: Vec<Buffer> = Vec::with_capacity(runs.len());
    for &(start, len) in &runs {
        let mut b = space.alloc(start, len, DOMAIN_GTT).map_err(|e| format!("guest range {start:#x}+{len:#x}: {e}"))?;
        for (k, page) in (start..start + len).step_by(PAGE as usize).enumerate() {
            b.bytes()[k * PAGE as usize..(k + 1) * PAGE as usize].copy_from_slice(&pages[&page]);
        }
        guest.push(b);
    }

    let code_bytes: Vec<u8> = low.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut code = dev.alloc_at(code_bytes.len() as u64, DOMAIN_GTT, Some(OWN_VA))?;
    code.write(0, &code_bytes);

    let wave32 = c.wave_size == 32;
    let vgprs = low.vgprs.max(c.vgprs);
    let mut rsrc1 = pm4::rsrc1(vgprs, wave32) & !(0xFF << 12) & !(1 << 21) & !(1 << 23);
    rsrc1 |= (c.float_mode & 0xFF) << 12 | (c.dx10_clamp.unwrap_or(o.dx10_clamp) as u32) << 21 | (c.ieee_mode.unwrap_or(o.ieee) as u32) << 23;
    // LDS_SIZE is in units of 128 dwords, bits 23:15; TG_SIZE_EN is bit 10.
    let rsrc2 = pm4::rsrc2(c.user_sgprs, c.tgid_en, c.tidig_comp_cnt) | (c.tg_size_en as u32) << 10 | (c.lds_size_dwords.div_ceil(128) & 0x1FF) << 15;
    let mut s = pm4::Stream::default();
    s.set_sh(pm4::COMPUTE_START_X, &[0, 0, 0]);
    s.set_sh(pm4::COMPUTE_STATIC_THREAD_MGMT_SE0, &[0xFFFF_FFFF, 0xFFFF_FFFF]);
    s.set_sh(pm4::COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xFFFF_FFFF, 0xFFFF_FFFF]);
    s.set_sh(pm4::COMPUTE_RESOURCE_LIMITS, &[0]);
    s.set_sh(pm4::COMPUTE_TMPRING_SIZE, &[0]);
    s.set_sh(pm4::COMPUTE_PGM_LO, &[(code.va >> 8) as u32, (code.va >> 40) as u32]);
    s.set_sh(pm4::COMPUTE_PGM_RSRC1, &[rsrc1, rsrc2]);
    s.set_sh(pm4::COMPUTE_PGM_RSRC3, &[0]);
    s.set_sh(pm4::COMPUTE_NUM_THREAD_X, &c.num_thread);
    let mut ud = c.user_data.clone();
    ud.truncate(16);
    if !ud.is_empty() {
        s.set_sh(pm4::COMPUTE_USER_DATA_0, &ud);
    }
    // The packet's own initiator bits (thread-dimension mode, partial groups, ordering), with the
    // enables this path needs.
    let mut init = c.initiator & !pm4::INIT_CS_W32_EN | pm4::INIT_COMPUTE_SHADER_EN | pm4::INIT_FORCE_START_AT_000;
    if wave32 {
        init |= pm4::INIT_CS_W32_EN;
    }
    s.dispatch_direct(c.dims[0], c.dims[1], c.dims[2], init);
    s.pad();
    let mut ib = dev.alloc_at((s.dw.len() * 4) as u64, DOMAIN_GTT, Some(OWN_VA + (1 << 30)))?;
    ib.dwords()[..s.dw.len()].copy_from_slice(&s.dw);

    let ctx = dev.context()?;
    let mut bos: Vec<&Buffer> = guest.iter().collect();
    bos.push(&code);
    bos.push(&ib);
    let time = match ctx.submit_and_wait(&ib, s.dw.len(), &bos, o.timeout)? {
        Wait::Done(t) => t,
        Wait::TimedOut => return Err(format!("timed out after {:?}, reset flags {:#x}", o.timeout, ctx.reset_flags())),
    };
    drop(bos);

    let mut native = Vec::new();
    for r in c.ranges.iter().filter(|r| r.after) {
        let mut out = vec![0u8; r.size as usize];
        let mut done = 0u64;
        while done < r.size {
            let a = r.addr + done;
            let k = runs.partition_point(|&(s, _)| s <= a) - 1;
            let (start, len) = runs[k];
            let n = (start + len - a).min(r.size - done);
            out[done as usize..(done + n) as usize].copy_from_slice(&guest[k].bytes()[(a - start) as usize..(a - start + n) as usize]);
            done += n;
        }
        native.push((r.clone(), out));
    }
    Ok(Outcome { time, native })
}

fn is_nan(x: u32) -> bool {
    x & 0x7F80_0000 == 0x7F80_0000 && x & 0x007F_FFFF != 0
}

/// Dwords that differ only in which NaN they hold. A NaN's sign and payload depend on the
/// hardware that produced it (this iGPU generates 0xFFC00000).
fn nan_only(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(x, y)| {
            let (x, y) = (u32::from_le_bytes((*x).try_into().unwrap()), u32::from_le_bytes((*y).try_into().unwrap()));
            x != y && is_nan(x) && is_nan(y)
        })
        .count()
}

fn diff(a: &[u8], b: &[u8]) -> (usize, usize, u64) {
    // (differing dwords, dwords, largest integer distance between differing dwords)
    let (mut n, mut worst) = (0, 0u64);
    let total = a.len() / 4;
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        if x != y {
            n += 1;
            let (x, y) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
            worst = worst.max((x as i64 - y as i64).unsigned_abs());
        }
    }
    let tail = a.len() % 4;
    if tail != 0 && a[a.len() - tail..] != b[b.len() - tail..] {
        n += 1;
    }
    (n, total + (tail != 0) as usize, worst)
}

/// Whether the program hands out buffer slots from a shared counter: an atomic whose returned old
/// value can become a store index. Waves of different thread groups reach such an atomic in
/// whatever order they are scheduled, so the position of a record in the output is not defined
/// by the program; only the set of records is.
fn allocates_by_atomic(hash: &str) -> bool {
    let Ok(bytes) = std::fs::read(format!("out/cs/{hash}.bin")) else { return false };
    let code: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    crate::isa::decode(&code).0.iter().any(|(_, i)| {
        let n = i.name();
        n.starts_with("buffer_atomic_") || n.contains("_rtn_") || n == "ds_ordered_count"
    })
}

/// If the two byte strings hold the same records (of `stride` bytes) in a different order: how
/// many record positions differ.
fn permuted(a: &[u8], b: &[u8], stride: usize) -> Option<usize> {
    if stride == 0 || a.len() != b.len() || a.len() % stride != 0 {
        return None;
    }
    let (mut x, mut y): (Vec<&[u8]>, Vec<&[u8]>) = (a.chunks_exact(stride).collect(), b.chunks_exact(stride).collect());
    let moved = x.iter().zip(&y).filter(|(p, q)| p != q).count();
    x.sort_unstable();
    y.sort_unstable();
    (x == y).then_some(moved)
}

/// Whether every differing dword differs only by a few units in its 16-bit halves: the size of
/// difference a half-float rounding step makes.
fn halves_close(a: &[u8], b: &[u8]) -> bool {
    a.chunks_exact(2).zip(b.chunks_exact(2)).all(|(x, y)| {
        let (x, y) = (u16::from_le_bytes([x[0], x[1]]) as i32, u16::from_le_bytes([y[0], y[1]]) as i32);
        (x - y).abs() <= 8
    })
}

/// Whether the program chains half-float fused multiply-adds. The emulator computes those in
/// single precision and rounds to half afterwards (two roundings where the hardware does one),
/// and in a long accumulation the last-bit errors add up, so after cancellation a result can
/// differ by much more than one unit.
fn half_float_fma(c: &Capture) -> bool {
    let Ok(bytes) = std::fs::read(format!("out/cs/{}.bin", c.hash)) else { return false };
    let code: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    crate::isa::decode(&code).0.iter().any(|(_, i)| i.name().contains("fma_f16") || i.name().contains("fmac_f16"))
}

/// Whether the program computes in half floats, or a written buffer stores them through a
/// format conversion (V# formats 13, 29, 71: one, two and four 16-bit floats).
fn half_float_work(c: &Capture) -> bool {
    let Ok(bytes) = std::fs::read(format!("out/cs/{}.bin", c.hash)) else { return false };
    let code: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    crate::isa::decode(&code).0.iter().any(|(_, i)| i.name().contains("f16"))
        || c.ranges.iter().filter(|r| r.after).any(|r| c.vsharp.get(&r.id).is_some_and(|v| matches!((v[3] >> 12) & 0x7F, 13 | 29 | 71)))
}

/// `replay <capture dir> [stem...]`: replays every capture (or the named ones) and compares.
pub fn cmd(dev: &Device, dir: &str, only: &[String], o: &Options) -> Result<(), String> {
    std::fs::create_dir_all("out/replay").map_err(|e| e.to_string())?;
    let stems = list(dir)?;
    // As low as the driver allows: a null descriptor makes a program read near address zero.
    let space = [0x1000u64, 0x1_0000, 0x10_0000, 0x20_0000, GUEST_START]
        .into_iter()
        .find_map(|lo| dev.sparse(lo, GUEST_START + GUEST_SIZE - lo).ok())
        .ok_or("cannot reserve the guest address range")?;
    println!("guest address space {:#x}..{:#x} is sparse", space.start, space.start + space.size);
    let (mut ran, mut exact, mut skipped, mut failed) = (0, 0, 0, 0);
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_hash: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // (replayed, exact)
    let mut tsv = String::from("stem\thash\tstatus\twritten_dwords\tdiffering_dwords\tunchanged_by_kyty\ttime_us\n");
    // One line per written output, with where its reference bytes come from.
    let mut outputs = String::from("stem\thash\tbuffer\taddress\tbytes\treference\temulator_marked_written\tdwords_changed_by_emulator\tdiffering_dwords\tverdict\n");
    for stem in stems.iter().filter(|s| only.is_empty() || only.contains(s)) {
        let c = match Capture::load(dir, stem) {
            Ok(c) => c,
            Err(e) => {
                println!("{stem}: unreadable: {e}");
                failed += 1;
                continue;
            }
        };
        if let Some(why) = c.unusable() {
            println!("{stem}: skipped: {why}");
            tsv += &format!("{stem}\t{}\tskipped: {why}\t0\t0\t0\t0\n", c.hash);
            skipped += 1;
            continue;
        }
        match replay(dev, &space, &c, o) {
            Ok(out) => {
                ran += 1;
                let (mut bad, mut total, mut worst, mut kyty_changed) = (0, 0, 0u64, 0);
                let mut moved = 0;
                let (mut nans, mut half_ok) = (0, true);
                let by_atomic = allocates_by_atomic(&c.hash);
                let mut blob = Vec::new();
                let mut comparable = 0;
                for (r, native) in &out.native {
                    let kyty = c.bytes(r)?;
                    blob.extend_from_slice(native);
                    let wrote = c.kyty_wrote.get(&r.id).map(|w| if *w { "1" } else { "0" }).unwrap_or("-");
                    // An output the emulator keeps in a GPU image has no usable reference: its
                    // captured bytes are stale guest memory, equal or not.
                    if c.image_backed.contains(&r.id) {
                        outputs += &format!("{stem}\t{}\t{}\t{:#x}\t{}\timage\t{wrote}\t-\t-\tnot comparable\n", c.hash, r.id, r.addr, r.size);
                        continue;
                    }
                    comparable += 1;
                    let (mut n, t, mut w) = diff(native, kyty);
                    let raw_n = n;
                    if n != 0 && by_atomic && r.kind == "buffer" {
                        // V# word 1 bits 29:16 is the stride; a raw buffer has byte records.
                        let stride = c.vsharp.get(&r.id).map(|v| ((v[1] >> 16) & 0x3FFF).max(1) as usize);
                        if let Some(m) = stride.and_then(|s| permuted(native, kyty, s)) {
                            moved += m;
                            (n, w) = (0, 0);
                        }
                    }
                    if n != 0 {
                        nans += nan_only(native, kyty);
                        half_ok &= halves_close(native, kyty);
                    }
                    bad += n;
                    total += t;
                    worst = worst.max(w);
                    // How much the emulator's own run changed, so "identical" is not vacuous.
                    let mut changed = 0;
                    if let Some(b) = c.ranges.iter().find(|b| !b.after && b.kind == r.kind && b.id == r.id && b.size == r.size) {
                        changed = diff(c.bytes(b)?, kyty).0;
                        kyty_changed += changed;
                    }
                    let per = if raw_n == 0 { "identical" } else if n == 0 { "reordered" } else { "differs" };
                    outputs += &format!("{stem}\t{}\t{}\t{:#x}\t{}\tguest\t{wrote}\t{changed}\t{raw_n}\t{per}\n", c.hash, r.id, r.addr, r.size);
                }
                let _ = std::fs::write(format!("out/replay/{stem}.native.bin"), &blob);
                let e = by_hash.entry(c.hash.clone()).or_default();
                e.0 += 1;
                // Why a dispatch may differ without either side being wrong, most specific first.
                let (status, verdict) = if comparable == 0 {
                    ("image-backed", "not comparable: the emulator keeps every written buffer of this dispatch in a GPU image, so its captured bytes are not its result".to_string())
                } else if bad == 0 && moved == 0 {
                    exact += 1;
                    e.1 += 1;
                    ("identical", "identical".to_string())
                } else if bad == 0 {
                    ("reordered", format!("same records in another order ({moved} records placed differently; slots come from an atomic counter)"))
                } else if nans == bad {
                    ("nan", format!("{bad} of {total} dwords hold a different NaN bit pattern, nothing else differs"))
                } else if (half_ok && half_float_work(&c)) || half_float_fma(&c) {
                    ("half-float", format!("{bad} of {total} dwords differ in half-float results (the emulator rounds half floats differently from this hardware)"))
                } else if by_atomic && replay(dev, &space, &c, o).is_ok_and(|again| again.native.iter().zip(&out.native).any(|(a, b)| a.1 != b.1)) {
                    ("order", format!("{bad} of {total} dwords differ; two native runs differ from each other as well (the result depends on thread order)"))
                } else if by_atomic {
                    ("atomic", format!("{bad} of {total} dwords differ; the program stores values derived from atomic counters, so thread order is the likely cause (not confirmed for this dispatch)"))
                } else {
                    ("differs", format!("{bad} of {total} dwords differ (largest distance {worst})"))
                };
                *tally.entry(status).or_default() += 1;
                println!(
                    "{stem}: {} groups {:?} x threads {:?}, {} dwords written ({} changed by the emulator's run): {verdict}, {:?}",
                    if c.indirect { "indirect" } else { "direct" },
                    c.dims, c.num_thread, total, kyty_changed, out.time
                );
                tsv += &format!("{stem}\t{}\t{status}\t{total}\t{bad}\t{}\t{}\n", c.hash, total - kyty_changed.min(total), out.time.as_micros());
            }
            Err(e) => {
                println!("{stem}: FAILED: {e}");
                tsv += &format!("{stem}\t{}\tfailed: {e}\t0\t0\t0\t0\n", c.hash);
                failed += 1;
            }
        }
    }
    let _ = std::fs::write("out/replay/summary.tsv", tsv);
    let _ = std::fs::write("out/replay/outputs.tsv", outputs);
    let t = |k: &str| tally.get(k).copied().unwrap_or(0);
    println!("\n{ran} dispatches replayed natively; {skipped} skipped, {failed} failed");
    println!("  {exact:4} identical to the emulator's result");
    println!("  {:4} the same records in another order (slots handed out by atomic counters)", t("reordered"));
    println!("  {:4} dependent on thread order in another way (two native runs differ too)", t("order"));
    println!("  {:4} differing in half-float rounding (the emulator rounds differently from this hardware)", t("half-float"));
    println!("  {:4} differing only in NaN bit patterns", t("nan"));
    println!("  {:4} not comparable: the emulator keeps every written buffer in a GPU image", t("image-backed"));
    println!("  {:4} different with atomic counters in play (thread order likely, not confirmed)", t("atomic"));
    println!("  {:4} different for a reason not recognised", t("differs"));
    println!("{} programs replayed, {} of them identical in every replayed dispatch", by_hash.len(), by_hash.values().filter(|(r, e)| r == e).count());
    // The exit status: a failed replay or an unrecognised difference is an error; with
    // `--exact`, so is anything that is not bit-identical.
    if failed > 0 || t("differs") > 0 {
        return Err(format!("{failed} replays failed, {} dispatches differ for a reason not recognised", t("differs")));
    }
    if o.exact && exact != ran {
        return Err(format!("{} of {ran} replayed dispatches are not bit-identical", ran - exact));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(name: &str, manifest: &str) -> Capture {
        let dir = std::env::temp_dir().join(format!("amd-direct-replay-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{name}.txt")), manifest).unwrap();
        std::fs::write(dir.join(format!("{name}.bin")), vec![0u8; 8192]).unwrap();
        let c = Capture::load(dir.to_str().unwrap(), name).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        c
    }

    const HEAD: &str = "seq 1\nframe 2\nhash 5d22dde2e0bee300\nkind direct\ndims 80 45 1\nnum_thread 8 8 1\nwave_size 64\n";

    #[test]
    fn buffer_manifest_is_usable() {
        let c = load("000001_a", &format!("kdcap 1\n{HEAD}range before table 0 0x1000 4096 ok 0\nrange after buffer 1 0x2000 64 ok 4096\nend\n"));
        assert_eq!(c.unusable(), None);
    }

    #[test]
    fn image_manifest_is_refused() {
        // An image range parses like a buffer range (its layout word is an eighth field), so it
        // has to be refused by kind and by format number, not by a parse error.
        let image = "tsharp 1 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\nrange before image 1 0x1234500000 4096 ok 0 linear\n";
        let c = load("000002_b", &format!("kdcap 2\n{HEAD}{image}end\n"));
        assert_eq!(c.ranges.len(), 1);
        assert!(c.unusable().unwrap().contains("manifest format 2"));
        let c = load("000003_c", &format!("kdcap 1\n{HEAD}{image}end\n"));
        assert!(c.unusable().unwrap().contains("range kind image"));
    }
}
