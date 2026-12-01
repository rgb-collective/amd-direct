//! Replays compute dispatches captured from the emulator (docs/dispatch-capture.md) natively on
//! the iGPU: the captured guest memory is mapped at its own guest addresses, the PS5 program is
//! lowered for RDNA 2 and dispatched with the captured registers, and every buffer the program
//! wrote is compared with what the emulator's Vulkan path produced for the same dispatch.
//!
//! Images (manifest format 2) are placed by `image_replay`: texels the iGPU addresses like the
//! PS5 stay at the T#'s address as ordinary guest bytes, the others go to a shadow copy and the
//! T# the program loads is pointed at it. A written image is read back from wherever it was
//! placed and compared with the emulator's as plain texels, level by level and layer by layer.

use crate::amdgpu::{Buffer, Device, Sparse, Wait, DOMAIN_GTT};
use crate::image_replay::{self as img, ImageResult, ReadImage, Route};
use crate::pm4;
use amd_direct::tile;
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
    /// Image ranges: `guest` (the bytes as the PS5 addresses them in the T#'s tile mode) or
    /// `linear` (the same texture laid out as tile mode 0).
    pub layout: Option<String>,
}

/// An `image` line: what the hook decoded from the T#, restated.
#[derive(Clone, Debug, Default)]
pub struct Image {
    pub id: u32,
    /// r, w, rw, or q (only the size is asked for: no texels).
    pub access: String,
    /// The T# is all zero or has no base address; the image has no ranges.
    pub null: bool,
    pub ty: Option<u32>,
    pub format: Option<u32>,
    pub tile: Option<u32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// The view's first and last level, and the number of stored levels.
    pub levels: Option<(u32, u32, u32)>,
    /// The row length of level 0 in elements, in the layout of the image's ranges.
    pub pitch: Option<u32>,
    pub compressed: Option<bool>,
    /// The index of the emulator's image with the same T#, or -1 if its run bound none.
    pub kyty: Option<i64>,
}

/// The manifest format this reader understands (`kdcap`), and the range kinds it can place in
/// guest memory. Every `before` range is copied to its guest address as it is, so a range whose
/// bytes are not what the GPU addresses there (an image in another layout) must not be loaded.
pub const KDCAP: u64 = 2;
const RANGE_KINDS: [&str; 4] = ["table", "buffer", "args", "image"];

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
    /// The guest address of each table of the plan, when the capture has them.
    pub tables: BTreeMap<u32, u64>,
    /// Buffers the emulator backs with a GPU image: its guest memory copy is not what its run
    /// read or wrote, so its bytes cannot be compared.
    pub image_backed: Vec<u32>,
    /// The eight T# dwords per image id and the four S# dwords per sampler id, as the hook read
    /// them at the plan's place.
    pub tsharp: BTreeMap<u32, [u32; 8]>,
    pub ssharp: BTreeMap<u32, [u32; 4]>,
    pub images: Vec<Image>,
    /// `note` lines: what the hook could not capture.
    pub notes: Vec<String>,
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
        let mut c = Capture::manifest(dir, stem)?;
        c.blob = std::fs::read(format!("{dir}/{stem}.bin")).unwrap_or_default();
        Ok(c)
    }

    /// The manifest alone; the blob stays on disk.
    pub fn manifest(dir: &str, stem: &str) -> Result<Capture, String> {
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
                        layout: v.get(7).map(|s| s.to_string()),
                    });
                }
                "tsharp" => {
                    if v.len() < 9 {
                        return Err(format!("short tsharp line: {line}"));
                    }
                    let mut t = [0u32; 8];
                    for (i, w) in t.iter_mut().enumerate() {
                        *w = n(i + 1)? as u32;
                    }
                    c.tsharp.insert(n(0)? as u32, t);
                }
                "ssharp" => {
                    c.ssharp.insert(n(0)? as u32, [n(1)? as u32, n(2)? as u32, n(3)? as u32, n(4)? as u32]);
                }
                "image" => {
                    let mut i = Image { id: n(0)? as u32, access: v.get(1).ok_or("image: no access")?.to_string(), ..Default::default() };
                    if v.get(2) == Some(&"null") {
                        i.null = true;
                    }
                    // Key and value pairs; keys this reader does not use are informational.
                    for kv in v[2.min(v.len())..].chunks_exact(2) {
                        let dashed = |s: &str| -> Result<Vec<u32>, String> { s.split(['-', '/']).map(|x| num(x).map(|x| x as u32)).collect() };
                        match kv[0] {
                            "type" => i.ty = Some(num(kv[1])? as u32),
                            "format" => i.format = Some(num(kv[1])? as u32),
                            "tile" => i.tile = Some(num(kv[1])? as u32),
                            "width" => i.width = Some(num(kv[1])? as u32),
                            "height" => i.height = Some(num(kv[1])? as u32),
                            "levels" => {
                                let l = dashed(kv[1])?;
                                if l.len() != 3 {
                                    return Err(format!("image levels {}", kv[1]));
                                }
                                i.levels = Some((l[0], l[1], l[2]));
                            }
                            "pitch" => i.pitch = Some(num(kv[1])? as u32),
                            "compressed" => i.compressed = Some(num(kv[1])? != 0),
                            "kyty" => i.kyty = kv[1].parse().ok(),
                            _ => {}
                        }
                    }
                    c.images.push(i);
                }
                "table" => {
                    c.tables.insert(n(0)? as u32, n(1)?);
                }
                "note" => c.notes.push(v.join(" ")),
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
        if self.version < 2 && (self.ranges.iter().any(|r| r.kind == "image") || !self.images.is_empty()) {
            return Some("range kind image is not part of manifest format 1".into());
        }
        if let Some(r) = self.ranges.iter().find(|r| r.kind == "image" && !matches!(r.layout.as_deref(), Some("guest" | "linear"))) {
            return Some(format!("image {}: range layout {} is not known to this reader", r.id, r.layout.as_deref().unwrap_or("missing")));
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
        // A note says what the hook left out. The one defined so far makes the dispatch
        // impossible to replay; one this reader does not know is taken the same way.
        if let Some(n) = self.notes.first() {
            return Some(match n.strip_prefix("border_table") {
                Some(id) => format!("sampler{id} reads the border colour table, which is not captured"),
                None => format!("note {n} is not known to this reader"),
            });
        }
        // BORDER_COLOR_TYPE 3: the colour comes from the border colour table.
        if let Some((id, _)) = self.ssharp.iter().find(|(_, s)| s[3] >> 30 == 3) {
            return Some(format!("sampler {id} reads the border colour table, which is not captured"));
        }
        if let Some(i) = self.images.iter().find(|i| !matches!(i.access.as_str(), "r" | "w" | "rw" | "q")) {
            return Some(format!("image {}: access {} is not known to this reader", i.id, i.access));
        }
        // Every texture must have a layout this reader can place and ranges that hold it.
        if !self.images.is_empty() {
            if let Err(e) = img::place(self, tile::LINEAR) {
                return Some(e);
            }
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

/// Guest memory as captured: 4 KiB pages keyed by guest address. The texels of a texture that
/// gets a shadow copy are not guest bytes the iGPU can use at the T#'s address and stay out.
fn pages(c: &Capture, resources: &[img::Resource]) -> Result<BTreeMap<u64, Vec<u8>>, String> {
    let mut pages: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let shadowed = |r: &Range| r.kind == "image" && resources.iter().any(|x| x.address == r.addr && matches!(x.route, Route::Shadow { .. }));
    // Buffers first, tables last: a table page is the more exact copy where both cover a page.
    let mut order: Vec<&Range> = c.ranges.iter().filter(|r| !r.after && !shadowed(r)).collect();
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
    for r in c.ranges.iter().filter(|r| r.after && !shadowed(r)) {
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
    /// The plan file the capture was made with, if not the one beside it.
    pub plans: Option<String>,
    /// The tile mode of shadow copies.
    pub shadow_mode: u32,
}

pub struct Outcome {
    pub time: Duration,
    /// Per written buffer range: (range, bytes the native run produced).
    pub native: Vec<(Range, Vec<u8>)>,
    /// Per written texture: its levels after the native run and after the emulator's.
    pub images: Vec<ImageResult>,
    /// The textures the program could read, as they were before the dispatch.
    pub reads: Vec<ReadImage>,
    /// One line per texture: its ids, what it is and where the replay put it.
    pub placed: Vec<String>,
}

/// Bytes of guest memory after the run, from the buffers that back it.
fn read_runs(runs: &[(u64, u64)], guest: &mut [Buffer], addr: u64, size: u64) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; size as usize];
    let mut done = 0u64;
    while done < size {
        let a = addr + done;
        let k = runs.partition_point(|&(s, _)| s <= a).checked_sub(1).filter(|&k| a < runs[k].0 + runs[k].1).ok_or(format!("guest address {a:#x} is not mapped"))?;
        let (start, len) = runs[k];
        let n = (start + len - a).min(size - done);
        out[done as usize..(done + n) as usize].copy_from_slice(&guest[k].bytes()[(a - start) as usize..(a - start + n) as usize]);
        done += n;
    }
    Ok(out)
}

/// Runs one captured dispatch natively.
pub fn replay<'d>(dev: &'d Device, space: &Sparse<'d>, c: &Capture, o: &Options, plans: &img::Plans) -> Result<Outcome, String> {
    let ps5: Vec<u32> = std::fs::read(format!("out/cs/{}.bin", c.hash))
        .map_err(|e| format!("out/cs/{}.bin: {e}", c.hash))?
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let low = crate::isa::rdna2::lower(&ps5)?;

    // Textures: in place or as a shadow copy, with the T#s of shadow copies pointed at them.
    let resources = img::place(c, o.shadow_mode)?;
    let mut pages = pages(c, &resources)?;
    let mut ud = c.user_data.clone();
    img::patch_descriptors(c, &resources, plans, &mut pages, &mut ud)?;
    let mut shadows: Vec<Buffer> = Vec::new();
    for r in &resources {
        if let Route::Shadow { base, .. } = &r.route {
            let bytes = r.shadow_bytes(c.bytes(&r.before)?)?;
            let mut b = space.alloc(*base, bytes.len() as u64, DOMAIN_GTT).map_err(|e| format!("shadow copy at {base:#x}+{:#x}: {e}", bytes.len()))?;
            b.bytes()[..bytes.len()].copy_from_slice(&bytes);
            shadows.push(b);
        }
    }

    // Guest memory at guest addresses: one buffer per run of consecutive pages.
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
    let mut bos: Vec<&Buffer> = guest.iter().chain(&shadows).collect();
    bos.push(&code);
    bos.push(&ib);
    let time = match ctx.submit_and_wait(&ib, s.dw.len(), &bos, o.timeout)? {
        Wait::Done(t) => t,
        Wait::TimedOut => return Err(format!("timed out after {:?}, reset flags {:#x}", o.timeout, ctx.reset_flags())),
    };
    drop(bos);

    let mut native = Vec::new();
    for r in c.ranges.iter().filter(|r| r.after && r.kind != "image") {
        native.push((r.clone(), read_runs(&runs, &mut guest, r.addr, r.size)?));
    }
    let (mut images, mut reads, mut placed) = (Vec::new(), Vec::new(), Vec::new());
    let mut shadow = shadows.iter_mut();
    for r in &resources {
        for v in &r.views {
            let access = match (v.read, v.written) {
                (true, true) => "read and written",
                (false, true) => "written",
                _ => "read",
            };
            let shared = if r.views.len() > 1 { format!(" (one texture with image {})", r.ids.iter().filter(|i| **i != v.id).map(|i| i.to_string()).collect::<Vec<_>>().join(",")) } else { String::new() };
            placed.push(format!("image {} {access}: {}, {}{shared}", v.id, img::describe(&v.tsharp, v.format), r.route_text()));
        }
        // The replay's own copy of the texture after the run.
        let after_bytes = match &r.route {
            Route::InPlace => read_runs(&runs, &mut guest, r.address, r.before.size)?,
            Route::Shadow { .. } => shadow.next().unwrap().bytes().to_vec(),
        };
        let before = tile::detile(&r.before_surface, c.bytes(&r.before)?)?;
        for v in r.views.iter().filter(|v| v.read) {
            reads.push(ReadImage { tsharp: v.tsharp, format: v.format, levels: before.clone() });
        }
        if let (Some((range, surface)), Some(v)) = (&r.after, r.written_view()) {
            images.push(ImageResult {
                ids: r.ids.clone(),
                tsharp: v.tsharp,
                format: v.format,
                route: r.route_text(),
                native: tile::detile(r.replay_surface(), &after_bytes)?,
                kyty: tile::detile(surface, c.bytes(range)?)?,
                before,
            });
        }
    }
    Ok(Outcome { time, native, images, reads, placed })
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

/// The guest address range, sparse: as low as the driver allows, since a null descriptor makes
/// a program read near address zero.
pub fn guest_space(dev: &Device) -> Result<Sparse<'_>, String> {
    [0x1000u64, 0x1_0000, 0x10_0000, 0x20_0000, GUEST_START]
        .into_iter()
        .find_map(|lo| dev.sparse(lo, GUEST_START + GUEST_SIZE - lo).ok())
        .ok_or("cannot reserve the guest address range".into())
}

/// The class of a dispatch's written images together: the worst of them.
pub fn image_status(verdicts: &[img::Verdict]) -> Option<&'static str> {
    const ORDER: [&str; 5] = ["identical", "nan", "rounding", "filtering", "differs"];
    verdicts.iter().map(|v| ORDER.iter().position(|o| *o == v.status).unwrap()).max().map(|k| ORDER[k])
}

/// `replay <capture dir> [stem...]`: replays every capture (or the named ones) and compares.
pub fn cmd(dev: &Device, dir: &str, only: &[String], o: &Options) -> Result<(), String> {
    std::fs::create_dir_all("out/replay").map_err(|e| e.to_string())?;
    let stems = list(dir)?;
    let space = guest_space(dev)?;
    println!("guest address space {:#x}..{:#x} is sparse", space.start, space.start + space.size);
    let plans = img::Plans::load(dir, o.plans.as_deref());
    let (mut ran, mut exact, mut skipped, mut failed) = (0, 0, 0, 0);
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_hash: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // (replayed, exact)
    let mut tsv = String::from("stem\thash\tstatus\twritten_dwords\tdiffering_dwords\tunchanged_by_kyty\ttime_us\n");
    let mut image_tsv = String::from("stem\thash\timage\ttexture\troute\tstatus\ttexels\tdiffering\tover_one_unit\tworst_x\tworst_y\tworst_z\tworst_w\tmean_x\tmean_y\tmean_z\tmean_w\tunit\tfraction_of_tolerance\tchanged_by_kyty\n");
    let mut with_images = 0;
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
        match replay(dev, &space, &c, o, &plans) {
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
                // Why the buffers of a dispatch may differ without either side being wrong, most
                // specific first. A dispatch that writes images is judged by them where it has
                // no buffer that can be compared.
                let (mut status, mut verdict) = if comparable == 0 && out.images.is_empty() {
                    ("image-backed", "not comparable: the emulator keeps every written buffer of this dispatch in a GPU image, so its captured bytes are not its result".to_string())
                } else if bad == 0 && moved == 0 {
                    ("identical", "identical".to_string())
                } else if bad == 0 {
                    ("reordered", format!("same records in another order ({moved} records placed differently; slots come from an atomic counter)"))
                } else if nans == bad {
                    ("nan", format!("{bad} of {total} dwords hold a different NaN bit pattern, nothing else differs"))
                } else if (half_ok && half_float_work(&c)) || half_float_fma(&c) {
                    ("half-float", format!("{bad} of {total} dwords differ in half-float results (the emulator rounds half floats differently from this hardware)"))
                } else if by_atomic && replay(dev, &space, &c, o, &plans).is_ok_and(|again| again.native.iter().zip(&out.native).any(|(a, b)| a.1 != b.1)) {
                    ("order", format!("{bad} of {total} dwords differ; two native runs differ from each other as well (the result depends on thread order)"))
                } else if by_atomic {
                    ("atomic", format!("{bad} of {total} dwords differ; the program stores values derived from atomic counters, so thread order is the likely cause (not confirmed for this dispatch)"))
                } else {
                    ("differs", format!("{bad} of {total} dwords differ (largest distance {worst})"))
                };
                // Written images: each has its own verdict; the dispatch takes the worst, or the
                // buffers' where only they differ.
                let tr = img::traits(&c);
                let verdicts: Vec<img::Verdict> = out.images.iter().map(|i| img::judge(i, &out.reads, &tr)).collect();
                let mut images = String::new();
                if let Some(worst) = image_status(&verdicts) {
                    with_images += 1;
                    let key = match worst {
                        "identical" => "identical",
                        "nan" => "nan",
                        "rounding" => "image-rounding",
                        "filtering" => "image-filtering",
                        _ => "image-differs",
                    };
                    let text = match worst {
                        "identical" => "identical".to_string(),
                        "nan" => "images differ only in bits that do not change a value (NaN payloads, signs of zero)".into(),
                        "rounding" => "images within one unit of the stored format".into(),
                        "filtering" => "images within the filtering tolerance".into(),
                        _ => "an image is different".into(),
                    };
                    if status == "identical" {
                        (status, verdict) = (key, text);
                    } else if worst != "identical" {
                        verdict = format!("{verdict}; {text}");
                        if worst == "differs" {
                            status = key;
                        }
                    }
                    if comparable == 0 && !out.native.is_empty() {
                        verdict += "; its written buffers are not comparable (the emulator keeps them in GPU images)";
                    }
                    images = format!(", {} image{} written", verdicts.len(), if verdicts.len() == 1 { "" } else { "s" });
                }
                let e = by_hash.entry(c.hash.clone()).or_default();
                e.0 += 1;
                if status == "identical" {
                    exact += 1;
                    e.1 += 1;
                }
                *tally.entry(status).or_default() += 1;
                println!(
                    "{stem}: {} groups {:?} x threads {:?}, {} dwords written ({} changed by the emulator's run){images}: {verdict}, {:?}",
                    if c.indirect { "indirect" } else { "direct" },
                    c.dims, c.num_thread, total, kyty_changed, out.time
                );
                for line in &out.placed {
                    println!("    {line}");
                }
                for (i, v) in out.images.iter().zip(&verdicts) {
                    let ids = i.ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
                    let read_as = if v.format.number != i.format.number { format!(" (read as {}: the program packs it by hand)", v.format.name) } else { String::new() };
                    // A T# the emulator bound no image for was not written by its run: its
                    // "after" bytes are whatever guest memory held.
                    let unbound = v.status != "identical" && c.images.iter().filter(|x| i.ids.contains(&x.id) && x.access.contains('w')).all(|x| x.kyty == Some(-1));
                    let unbound = if unbound { " (the emulator bound no image for this T#, so its bytes are not its run's result)" } else { "" };
                    println!("    image {ids} compared{read_as}: {}{unbound}", v.text);
                    let d = &v.diff;
                    let cols = |f: &dyn Fn(&img::CompStat) -> f64| d.comps.iter().map(|c| format!("{}", f(c))).collect::<Vec<_>>().join("\t");
                    image_tsv += &format!(
                        "{stem}\t{}\t{ids}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                        c.hash,
                        img::describe(&i.tsharp, i.format),
                        i.route,
                        v.status,
                        d.texels,
                        d.differing,
                        d.over_one,
                        cols(&|c| c.worst),
                        cols(&|c| c.sum / d.texels.max(1) as f64),
                        img::unit_name(v.format),
                        d.worst_fraction,
                        d.changed_by_kyty
                    );
                }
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
    if with_images != 0 {
        let _ = std::fs::write("out/replay/images.tsv", image_tsv);
        println!("of the {with_images} dispatches that write images (plans: {})", plans.source);
        println!("  {:4} with images within one unit of the stored format (a store rounds differently)", t("image-rounding"));
        println!("  {:4} with images within the filtering tolerance (bilinear weights in steps of 1/256 here)", t("image-filtering"));
        println!("  {:4} with an image that is different", t("image-differs"));
    }
    println!("{} programs replayed, {} of them identical in every replayed dispatch", by_hash.len(), by_hash.values().filter(|(r, e)| r == e).count());
    // The exit status: a failed replay or an unrecognised difference is an error; with
    // `--exact`, so is anything that is not bit-identical.
    if failed > 0 || t("differs") > 0 || t("image-differs") > 0 {
        return Err(format!("{failed} replays failed, {} dispatches differ for a reason not recognised", t("differs") + t("image-differs")));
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
        let dir = std::env::temp_dir().join(format!("amd-direct-replay-test-{}-{name}", std::process::id()));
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
    fn manifests_a_reader_must_refuse() {
        // An image range parses like a buffer range (its layout word is an eighth field), so it
        // has to be refused by kind and by format number, not by a parse error.
        let image = "tsharp 1 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\nrange before image 1 0x1234500000 4096 ok 0 linear\n";
        let c = load("000002_b", &format!("kdcap 3\n{HEAD}{image}end\n"));
        assert_eq!(c.ranges.len(), 1);
        assert!(c.unusable().unwrap().contains("manifest format 3"));
        let c = load("000003_c", &format!("kdcap 1\n{HEAD}{image}end\n"));
        assert!(c.unusable().unwrap().contains("range kind image"));
        let c = load("000004_d", &format!("kdcap 2\n{HEAD}range before texels 1 0x1000 4096 ok 0\nend\n"));
        assert!(c.unusable().unwrap().contains("range kind texels"));
        let c = load("000005_e", &format!("kdcap 2\n{HEAD}range before image 1 0x1000 4096 ok 0 swizzled\nend\n"));
        assert!(c.unusable().unwrap().contains("layout swizzled"));
        let c = load("000006_f", &format!("kdcap 2\n{HEAD}range before image 1 0x1000 4096 ok 0\nend\n"));
        assert!(c.unusable().unwrap().contains("layout missing"));
        let c = load("000007_g", &format!("kdcap 2\n{HEAD}range before image 1 0x1000 4096 nodownload 0 guest\nend\n"));
        assert!(c.unusable().unwrap().contains("before image 1 is nodownload"));
        let c = load("000008_h", &format!("kdcap 2\n{HEAD}note border_table 8\nend\n"));
        assert!(c.unusable().unwrap().contains("border colour table"));
        let c = load("000009_i", &format!("kdcap 2\n{HEAD}ssharp 8 0x92 0xfff000 0x6500000 0xc0000000\nend\n"));
        assert!(c.unusable().unwrap().contains("border colour table"));
        let c = load("000010_j", &format!("kdcap 2\n{HEAD}range before table 0 0x1000 4096 ok 0\n"));
        assert!(c.unusable().unwrap().contains("incomplete"));
    }

    /// 640x360 8_8_8_8_UNORM at 0x1234500000 in the given tile mode.
    fn tsharp(mode: u32) -> String {
        let t = [0x1234_5000u32, 56 << 20 | (639 & 3) << 30, 639 >> 2 | 359 << 14, 0xfac | mode << 20 | 9 << 28, 0, 7 << 20, 0, 0];
        t.iter().map(|w| format!(" {w:#x}")).collect()
    }

    #[test]
    fn image_lines() {
        let m = format!(
            "kdcap 2\n{HEAD}tsharp 1{}\nimage 1 w type 9 format 56 tile 0x1b width 640 height 360 depth 1 levels 0-0/1 layers 0-0 pitch 640 compressed 0 current host kyty 2\n\
             image 2 w null\ntsharp 2 0x0 0x0 0x0 0x0 0x0 0x0 0x0 0x0\nssharp 8 0x92 0xfff000 0x6500000 0x0\n\
             range before image 1 0x1234500000 921600 ok 0 linear\nrange after image 1 0x1234500000 921600 ok 0 linear\nend\n",
            tsharp(0x1b)
        );
        let c = load("000011_k", &m);
        assert_eq!((c.images.len(), c.images[0].levels, c.images[0].tile, c.images[1].null), (2, Some((0, 0, 1)), Some(0x1b), true));
        assert_eq!(c.ranges[0].layout.as_deref(), Some("linear"));
        // The blob of the test is too short for the ranges, which is all that is wrong with it.
        let r = img::place(&c, tile::LINEAR).unwrap();
        assert_eq!((r.len(), r[0].ids.clone(), r[0].written, r[0].read), (1, vec![1], true, false));
        let Route::Shadow { base, surface, why } = &r[0].route else { panic!("a linear delivery is mapped as a shadow copy") };
        assert!(*base > 0x12_3450_0000 + 921600 && base % 65536 == 0 && surface.mode == tile::LINEAR && why.contains("linear"));
    }

    #[test]
    fn routes() {
        let one = |mode: u32, layout: &str, compressed: u32| {
            let m = format!(
                "kdcap 2\n{HEAD}tsharp 1{}\nimage 1 r type 9 format 56 tile {mode} width 640 height 360 depth 1 levels 0-0/1 layers 0-0 pitch 640 compressed {compressed}\n\
                 range before image 1 0x1234500000 1048576 ok 0 {layout}\nend\n",
                tsharp(mode)
            );
            img::place(&load("000012_l", &m), tile::LINEAR).map(|r| matches!(r[0].route, Route::InPlace))
        };
        for mode in [0, 1, 5, 9] {
            assert_eq!(one(mode, "guest", 0), Ok(true));
            assert_eq!(one(mode, "linear", 0), Ok(false));
            assert_eq!(one(mode, "guest", 1), Ok(false));
        }
        for mode in [0x11, 0x18, 0x1b] {
            assert_eq!(one(mode, "guest", 0), Ok(false));
        }
        // A range too short for its layout, and an image line that contradicts the T#.
        let m = format!("kdcap 2\n{HEAD}tsharp 1{}\nimage 1 r type 9 format 56\nrange before image 1 0x1234500000 4096 ok 0 guest\nend\n", tsharp(9));
        assert!(load("000013_m", &m).unusable().unwrap().contains("its layout needs"));
        let m = format!("kdcap 2\n{HEAD}tsharp 1{}\nimage 1 r type 9 format 71\nrange before image 1 0x1234500000 1048576 ok 0 guest\nend\n", tsharp(9));
        assert!(load("000014_n", &m).unusable().unwrap().contains("format"));
        // Linear rows are padded to 256 bytes: 640 four-byte texels need no padding, so a line
        // that gives another row length describes bytes this reader would misplace.
        let m = format!("kdcap 2\n{HEAD}tsharp 1{}\nimage 1 r pitch 704\nrange before image 1 0x1234500000 1048576 ok 0 linear\nend\n", tsharp(0x1b));
        assert!(load("000015_o", &m).unusable().unwrap().contains("rows of 704"));
    }
}
